#!/usr/bin/env python3
"""
SMALL + MODEL STRATEGY — CLEAN, APPLES-TO-APPLES

Goal
-----
Keep the simple long/short plumbing (weekly, top/bottom 20%, +/-2% per name,
flat 10bp cost per rebalance) but rank by a blend of ML predictions and
simple momentum/reversal. This is intentionally minimal and fast.

Highlights
----------
- Weekly rebalance (i % 5 == 0), top/bottom 20% selection
- Position = +0.02 / -0.02 each (like your simple baseline)
- Transaction cost = 0.001 on rebalance days (same as baseline)
- ML signal sources, in priority order:
    1) Precomputed predictions from 'alpha_output/signals_21d.parquet'
       (columns: date, ticker, prediction)
    2) On-the-fly model scoring if 'gbm_alpha_output' contains
       xgboost_model_0.pkl / lightgbm_model_0.pkl (+ optional scaler_0.pkl
       and feature_importance.csv). Feature engineering is a light version
       consistent with returns-only strategies.
    3) Fallback to simple momentum/reversal only (still trades)
- No HMM, no HRP, no Kelly, no drawdown scaling —
  apples-to-apples vs the simple baseline with a better signal.

Outputs
-------
- CSV:  small_model_results.csv
- PNG:  small_model_performance.png

Usage
-----
python small_model_strategy.py \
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
    return comp.fillna(0.0)

# =============================
# ML loaders (optional)
# =============================

def try_load_precomputed_signals(signals_path: Path) -> Optional[pd.DataFrame]:
    """Return DataFrame with ['date','ticker','prediction'] if exists, else None."""
    try:
        if signals_path.exists():
            sig = pd.read_parquet(signals_path)
            # Normalize columns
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
        self.ml_weight = float(np.clip(ml_weight, 0.0, 1.0))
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
        
        # Blend
        w = self.ml_weight
        df['signal'] = w * df['ml_z'] + (1 - w) * df['simple_z']
        return df

    def run(self, data_path: Path, start_date: str, end_date: str) -> pd.DataFrame:
        logger.info("Running SMALL + MODEL backtest (weekly L/S, +/-2%, flat 10bp cost on rebalance)...")
        df = pd.read_parquet(data_path)
        df['date'] = pd.to_datetime(df['date'])
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)].copy()
        df = df.sort_values(['date', 'ticker'])
        
        # Sanity
        for col in ['date', 'ticker', 'ret_1d']:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Build signals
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
        # Metrics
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
        
        # Save
        out_csv = Path('small_model_results.csv')
        res.to_csv(out_csv, index=False)
        logger.info(f"Results saved to {out_csv}")
        
        # Plot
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
    parser = argparse.ArgumentParser(description='Small + Model weekly L/S strategy')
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
