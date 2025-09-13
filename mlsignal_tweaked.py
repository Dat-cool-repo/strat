#!/usr/bin/env python3
"""
SMALL + MODEL STRATEGY — CLEAN, WITH AUTO-CALIBRATION

What changed vs the previous version
------------------------------------
1) **Auto sign calibration** for the ML component using *past* 60 trading days of
   cross‑sectional IC (Spearman) between ML scores and next‑day returns.
   If recent IC < 0 → flip ML sign for today.
2) **Auto downweighting** when recent ML IC is tiny: if |IC| < 0.005, we set the
   ML weight for that date to 0 (fall back to simple signal only).

Everything else stays identical to the simple baseline plumbing:
- Weekly rebalance, top/bottom 20%, **±2% per name**
- Flat **0.001** cost on rebalance days
- No HMM / HRP / Kelly / drawdown scaling

Outputs
- CSV:  small_model_results.csv
- PNG:  small_model_performance.png

Usage
python fix_and_model.py \
  --data alpha_output/features_enhanced.parquet \
  --start 2015-01-01 --end 2024-12-31 \
  --ml_weight 0.6
"""

import pandas as pd
import numpy as np
import logging
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================
# Lightweight feature engineering
# =============================

def simple_mom_rev(df: pd.DataFrame) -> pd.Series:
    """Simple momentum + reversal component using only ret_1d.
    Returns a Series aligned to df.index.
    """
    df = df.sort_values(['ticker', 'date']).copy()
    mom5 = df.groupby('ticker')['ret_1d'].transform(lambda x: x.rolling(5, min_periods=3).mean())
    rev1 = -df['ret_1d']
    comp = 0.7 * mom5.fillna(0.0) + 0.3 * rev1.fillna(0.0)
    return (-df['ret_1d']).fillna(0.0)

# =============================
# ML loaders (optional)
# =============================

def try_load_precomputed_signals(signals_path: Path) -> Optional[pd.DataFrame]:
    """Return DataFrame with ['date','ticker','prediction'] if exists, else None."""
    try:
        if signals_path.exists():
            sig = pd.read_parquet(signals_path)
            need = {'date', 'ticker', 'prediction'}
            if not need.issubset(sig.columns):
                return None
            sig['date'] = pd.to_datetime(sig['date'])
            sig = sig[['date', 'ticker', 'prediction']]
            return sig
    except Exception as e:
        logger.warning(f"Failed loading precomputed signals: {e}")
    return None

@dataclass
class ModelBundle:
    xgb: Optional[object] = None
    lgb: Optional[object] = None
    scaler: Optional[object] = None
    feature_cols: Optional[list] = None


def try_load_model_bundle(model_dir: Path) -> Optional[ModelBundle]:
    """Load models/scaler/feature_cols if present. Returns None if not usable."""
    try:
        if not model_dir.exists():
            return None
        import joblib
        xgb = lgb = scaler = None
        feats = None
        p = model_dir
        if (p / 'xgboost_model_0.pkl').exists():
            xgb = joblib.load(p / 'xgboost_model_0.pkl')
        if (p / 'lightgbm_model_0.pkl').exists():
            lgb = joblib.load(p / 'lightgbm_model_0.pkl')
        if (p / 'scaler_0.pkl').exists():
            scaler = joblib.load(p / 'scaler_0.pkl')
        if (p / 'feature_importance.csv').exists():
            feats = pd.read_csv(p / 'feature_importance.csv')['feature'].tolist()
        if xgb is None and lgb is None:
            return None
        return ModelBundle(xgb=xgb, lgb=lgb, scaler=scaler, feature_cols=feats)
    except Exception as e:
        logger.warning(f"Model load failed: {e}")
        return None


def score_ml(df: pd.DataFrame, bundle: ModelBundle) -> pd.Series:
    """Score ML predictions on the provided frame. Uses bundle.feature_cols if present,
    otherwise all numeric columns except obvious labels.
    Returns Series aligned with df.index. If anything fails, returns zeros.
    """
    try:
        use_cols = None
        if bundle.feature_cols:
            use_cols = [c for c in bundle.feature_cols if c in df.columns]
        if not use_cols:
            exclude = {'date', 'ticker', 'sector', 'fwdret_5d', 'fwdret_10d', 'fwdret_21d'}
            use_cols = [c for c in df.columns if df[c].dtype.kind in 'if' and c not in exclude]
        X = df[use_cols].fillna(0.0).values
        if bundle.scaler is not None:
            try:
                X = bundle.scaler.transform(X)
            except Exception as e:
                logger.warning(f"Scaler mismatch; using unscaled: {e}")
        preds = []
        if bundle.xgb is not None:
            preds.append(bundle.xgb.predict(X))
        if bundle.lgb is not None:
            preds.append(bundle.lgb.predict(X))
        if not preds:
            return pd.Series(0.0, index=df.index)
        return pd.Series(np.mean(preds, axis=0), index=df.index)
    except Exception as e:
        logger.warning(f"Scoring failed: {e}")
        return pd.Series(0.0, index=df.index)

# =============================
# Strategy
# =============================

class SmallPlusModelStrategy:
    def __init__(self,
                 ml_weight: float = 0.6,
                 position_size: float = 0.02,
                 rebalance_every_n_days: int = 5,
                 transaction_cost_on_rebalance: float = 0.001,
                 signals_path: Path = Path('alpha_output/signals_21d.parquet'),
                 model_dir: Path = Path('gbm_alpha_output')):
        self.base_ml_weight = float(np.clip(ml_weight, 0.0, 1.0))
        self.pos_size = position_size
        self.n_rebalance = rebalance_every_n_days
        self.rebalance_cost = transaction_cost_on_rebalance
        self.signals_path = signals_path
        self.model_dir = model_dir
        self.positions = {}
        self.results = []
        self.bundle = try_load_model_bundle(self.model_dir)
        self.precomputed = try_load_precomputed_signals(self.signals_path)

    @staticmethod
    def _zscore_by_date(s: pd.Series, dates: pd.Series) -> pd.Series:
        df = pd.DataFrame({'s': s, 'date': dates})
        z = df.groupby('date')['s'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
        return z.fillna(0.0)

    def _compute_daily_ic(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Compute daily Spearman IC between `col` (signal for date t) and next-day returns.
        Returns a frame with columns ['date', f'ic_{col}'] using ONLY same-day signal vs next-day ret.
        """
        # next-day returns aligned to date t rows
        df = df.copy()
        df['next_ret'] = df.groupby('ticker')['ret_1d'].shift(-1)
        out = []
        for d, g in df.groupby('date'):
            x = g[col]
            y = g['next_ret']
            m = x.notna() & y.notna()
            if m.sum() >= 50:
                # Spearman via ranks to be robust
                xr = x[m].rank()
                yr = y[m].rank()
                ic = xr.corr(yr)
                out.append((d, ic))
            else:
                out.append((d, np.nan))
        return pd.DataFrame(out, columns=['date', f'ic_{col}']).sort_values('date')

    def prepare_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Attach ML predictions if available
        if self.precomputed is not None:
            df = df.merge(self.precomputed, on=['date', 'ticker'], how='left')
            df['ml_pred'] = df['prediction']
            df.drop(columns=['prediction'], inplace=True)
        elif self.bundle is not None:
            df['ml_pred'] = score_ml(df, self.bundle)
        else:
            df['ml_pred'] = 0.0
        
        # Simple component
        df['simple_comp'] = simple_mom_rev(df)
        
        # Cross-sectional zscores by date
        df['ml_z'] = self._zscore_by_date(df['ml_pred'], df['date'])
        df['simple_z'] = self._zscore_by_date(df['simple_comp'], df['date'])
        
        # --- Auto-calibration: use past IC to flip/weight ML ---
        ic_ml = self._compute_daily_ic(df, 'ml_z')
        ic_sp = self._compute_daily_ic(df, 'simple_z')
        # 60-day rolling mean of IC, shifted by 1 day to avoid same-day lookahead
        ic_ml['ml_ic_roll'] = ic_ml['ic_ml_z'].rolling(60, min_periods=20).mean().shift(1)
        ic_sp['sp_ic_roll'] = ic_sp['ic_simple_z'].rolling(60, min_periods=20).mean().shift(1)
        ic_df = ic_ml.merge(ic_sp, on='date', how='outer').sort_values('date')
        
        # Map per-date parameters back to rows
        df = df.merge(ic_df[['date', 'ml_ic_roll', 'sp_ic_roll']], on='date', how='left')
        
        # Sign flip if recent ML IC negative, else +1. If NaN → +1.
        df['ml_sign'] = np.where(df['ml_ic_roll'] < 0, -1.0, 1.0)
        df['ml_sign'] = df['ml_sign'].fillna(1.0)
        
        # Downweight ML entirely when recent IC magnitude is tiny (< 0.005)
        df['use_ml'] = np.where(df['ml_ic_roll'].abs() < 0.005, 0.0, 1.0)
        
        # Per-date dynamic weight
        # If ML looks good, weight = base_ml_weight, else 0
        # (Keeps plumbing identical; only the blend changes per date.)
        w_base = self.base_ml_weight
        df['dyn_w'] = df['use_ml'] * w_base
        
        # Final blended signal
        df['signal'] = df['dyn_w'] * (df['ml_sign'] * df['ml_z']) + (1.0 - df['dyn_w']) * df['simple_z']
        
        # Log quick diagnostics
        try:
            ml_ic_mean = ic_ml['ic_ml_z'].mean()
            sp_ic_mean = ic_sp['ic_simple_z'].mean()
            neg_frac = (ic_ml['ic_ml_z'] < 0).mean()
            logger.info(f"ML IC mean: {ml_ic_mean:.4f} | Simple IC mean: {sp_ic_mean:.4f} | ML negative days: {neg_frac:.1%}")
        except Exception:
            pass
        
        return df

    def run(self, data_path: Path, start_date: str, end_date: str) -> pd.DataFrame:
        logger.info("Running SMALL + MODEL backtest (weekly L/S, +/-2%, flat 10bp cost on rebalance)...")
        df = pd.read_parquet(data_path)
        df['date'] = pd.to_datetime(df['date'])
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)].copy()
        df = df.sort_values(['date', 'ticker'])
        
        for col in ['date', 'ticker', 'ret_1d']:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Build signals (with auto-calibration)
        df = self.prepare_signals(df)
        
        # Iterate days
        unique_dates = sorted(df['date'].unique())
        portfolio_value = 1_000_000.0
        
        for i in range(len(unique_dates) - 1):
            d0 = unique_dates[i]
            d1 = unique_dates[i + 1]
            daily = df[df['date'] == d0]
            if len(daily) < 30:
                continue
            
            # Rebalance weekly
            if i % self.n_rebalance == 0:
                self.positions = {}
                ranks = daily['signal'].rank(pct=True)
                longs = daily.loc[ranks > 0.8, 'ticker']
                shorts = daily.loc[ranks < 0.2, 'ticker']
                for t in longs:
                    self.positions[t] = self.pos_size
                for t in shorts:
                    self.positions[t] = -self.pos_size
                cost = self.rebalance_cost
            else:
                cost = 0.0
            
            # P&L from next day
            if self.positions:
                nxt = df[df['date'] == d1].set_index('ticker')['ret_1d']
                gross = 0.0
                for t, w in self.positions.items():
                    gross += w * float(nxt.get(t, 0.0))
                net = gross - cost
                portfolio_value *= (1.0 + net)
                self.results.append({
                    'date': d1,
                    'pnl': net,
                    'gross_pnl': gross,
                    'transaction_cost': cost,
                    'portfolio_value': portfolio_value,
                    'n_long': sum(1 for v in self.positions.values() if v > 0),
                    'n_short': sum(1 for v in self.positions.values() if v < 0)
                })
        
        if not self.results:
            logger.warning("No trades generated.")
            return pd.DataFrame()
        
        res = pd.DataFrame(self.results)
        res['cumulative_return'] = (1 + res['pnl']).cumprod() - 1
        ann_ret = res['pnl'].mean() * 252
        vol = res['pnl'].std(ddof=0) * np.sqrt(252)
        sharpe = ann_ret / vol if vol > 0 else 0.0
        cum = (1 + res['pnl']).cumprod()
        mmax = cum.cummax()
        mdd = ((cum - mmax) / mmax).min()
        
        logger.info("\n" + "="*60)
        logger.info("SMALL + MODEL RESULTS")
        logger.info("="*60)
        logger.info(f"Total Return: {(cum.iloc[-1]-1)*100:.2f}%")
        logger.info(f"Annual Return: {ann_ret*100:.2f}%")
        logger.info(f"Volatility: {vol*100:.2f}%")
        logger.info(f"Sharpe Ratio: {sharpe:.2f}")
        logger.info(f"Max Drawdown: {mdd*100:.2f}%")
        logger.info(f"Avg Long Positions: {res['n_long'].mean():.0f}")
        logger.info(f"Avg Short Positions: {res['n_short'].mean():.0f}")
        logger.info(f"Total Trading Days: {len(res)}")
        
        out_csv = Path('small_model_results.csv')
        res.to_csv(out_csv, index=False)
        logger.info(f"Results saved to {out_csv}")
        
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            axes[0].plot(res['date'], res['cumulative_return'] * 100)
            axes[0].set_title('Cumulative Returns')
            axes[0].set_ylabel('Return (%)')
            axes[0].grid(True, alpha=0.3)
            axes[1].plot(res['date'], res['portfolio_value'] / 1_000_000)
            axes[1].set_title('Portfolio Value')
            axes[1].set_xlabel('Date')
            axes[1].set_ylabel('Value ($M)')
            axes[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig('small_model_performance.png', dpi=100)
            plt.close()
            logger.info("Performance plot saved to small_model_performance.png")
        except Exception as e:
            logger.warning(f"Plot skipped: {e}")
        
        return res


# =============================
# CLI
# =============================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Small + Model weekly L/S strategy (auto-calibrated)')
    parser.add_argument('--data', type=str, required=True, help='Path to features parquet (needs date,ticker,ret_1d)')
    parser.add_argument('--start', type=str, default='2015-01-01')
    parser.add_argument('--end', type=str, default='2024-12-31')
    parser.add_argument('--ml_weight', type=float, default=0.6)
    parser.add_argument('--pos', type=float, default=0.02, help='Per-name absolute position size')
    parser.add_argument('--rebalance_n', type=int, default=5)
    parser.add_argument('--cost', type=float, default=0.001, help='Flat cost applied on rebalance days')
    parser.add_argument('--signals', type=str, default='alpha_output/signals_21d.parquet')
    parser.add_argument('--models', type=str, default='gbm_alpha_output')
    args = parser.parse_args()

    strat = SmallPlusModelStrategy(
        ml_weight=args.ml_weight,
        position_size=args.pos,
        rebalance_every_n_days=args.rebalance_n,
        transaction_cost_on_rebalance=args.cost,
        signals_path=Path(args.signals),
        model_dir=Path(args.models)
    )

    _ = strat.run(Path(args.data), args.start, args.end)
