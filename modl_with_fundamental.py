#!/usr/bin/env python3
"""
Optimized Alpha Pipeline - XGBoost & LightGBM Only
Focus on what works with enhanced fundamental features
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import logging
from datetime import datetime
from typing import Dict, List, Tuple
import json
import joblib

# ML Libraries
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import RobustScaler
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

# Setup
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedFeatureEngineer:
    """Create alpha features combining technicals and fundamentals."""
    
    def __init__(self):
        self.feature_cols = []
        
    def create_features(self, df):
        """Create interaction features between fundamentals and technicals."""
        df = df.copy()
        
        # Value-Momentum Interaction
        if 'returns_21d' in df.columns and 'value_score' in df.columns:
            df['value_momentum'] = df['value_score'] * df['returns_21d']
            df['value_momentum_rank'] = df.groupby('date')['value_momentum'].rank(pct=True)
        
        # Quality-Volatility Score
        if 'quality_score' in df.columns and 'volatility_21d' in df.columns:
            df['quality_stability'] = df['quality_score'] / (df['volatility_21d'] + 0.01)
        
        # Short Squeeze Signal
        if 'short_squeeze_potential' in df.columns and 'returns_5d' in df.columns:
            high_momentum = df['returns_5d'] > df.groupby('date')['returns_5d'].transform('quantile', 0.8)
            df['squeeze_signal'] = df['short_squeeze_potential'] * high_momentum.astype(int)
        
        # Cross-sectional Z-scores for key features
        zscore_features = ['returns_5d', 'returns_21d', 'volume_ratio', 'volatility_21d', 
                          'value_score', 'quality_score', 'rsi', 'bb_position']
        
        for col in zscore_features:
            if col in df.columns:
                df[f'{col}_zscore'] = df.groupby('date')[col].transform(
                    lambda x: (x - x.mean()) / (x.std() + 1e-6)
                )
        
        # Sector-relative features
        if 'sector' in df.columns:
            for col in ['returns_21d', 'value_score', 'quality_score']:
                if col in df.columns:
                    df[f'{col}_sector_rel'] = df[col] - df.groupby(['date', 'sector'])[col].transform('mean')
        
        # Technical-Fundamental Composite
        if all(col in df.columns for col in ['rsi', 'bb_position', 'value_score']):
            df['deep_value_signal'] = ((df['rsi'] < 30).astype(int) * 
                                       (df['bb_position'] < -1).astype(int) * 
                                       df['value_score'])
        
        # Store feature names
        self.feature_cols = [col for col in df.columns 
                            if col not in ['date', 'ticker', 'sector'] 
                            and not col.startswith('fwdret')]
        
        logger.info(f"Created {len(self.feature_cols)} features")
        return df

class OptimizedGBMPipeline:
    """Main pipeline for XGBoost and LightGBM models."""
    
    def __init__(self, features_path, output_dir='gbm_alpha_output'):
        self.features_path = features_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.feature_engineer = EnhancedFeatureEngineer()
        self.xgb_models = []
        self.lgb_models = []
        self.scalers = []
        self.results = {}
        
    def load_data(self):
        """Load enhanced features with fundamentals."""
        logger.info(f"Loading data from {self.features_path}")
        df = pd.read_parquet(self.features_path)
        df['date'] = pd.to_datetime(df['date'])
        
        # Use 10-day forward returns as target
        self.target_col = 'fwdret_10d' if 'fwdret_10d' in df.columns else 'fwdret_5d'
        
        # Remove rows with missing target
        df = df[df[self.target_col].notna()].copy()
        
        # Create enhanced features
        df = self.feature_engineer.create_features(df)
        
        logger.info(f"Data shape: {df.shape}")
        logger.info(f"Using target: {self.target_col}")
        
        return df
    
    def prepare_data(self, df, train_dates, val_dates, test_dates):
        """Prepare train, validation, and test sets."""
        train_df = df[df['date'].isin(train_dates)].copy()
        val_df = df[df['date'].isin(val_dates)].copy()
        test_df = df[df['date'].isin(test_dates)].copy()
        
        feature_cols = self.feature_engineer.feature_cols
        
        # Scale features
        scaler = RobustScaler()
        
        X_train = scaler.fit_transform(train_df[feature_cols].fillna(0))
        y_train = train_df[self.target_col].values
        
        X_val = scaler.transform(val_df[feature_cols].fillna(0))
        y_val = val_df[self.target_col].values
        
        X_test = scaler.transform(test_df[feature_cols].fillna(0))
        y_test = test_df[self.target_col].values
        
        self.scalers.append(scaler)
        
        return (X_train, y_train, X_val, y_val, X_test, y_test, 
                train_df, val_df, test_df, feature_cols)
    
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model with good default parameters."""
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 5,
            'learning_rate': 0.02,
            'n_estimators': 300,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'min_child_weight': 50,
            'gamma': 0.1,
            'reg_alpha': 0.5,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'tree_method': 'hist',
            'early_stopping_rounds': 50
        }
        
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        self.xgb_models.append(model)
        
        # Validate
        val_pred = model.predict(X_val)
        val_ic, _ = spearmanr(y_val, val_pred)
        
        logger.info(f"XGBoost validation IC: {val_ic:.4f}")
        return model
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model with good default parameters."""
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'num_leaves': 50,
            'learning_rate': 0.02,
            'n_estimators': 300,
            'feature_fraction': 0.7,
            'bagging_fraction': 0.7,
            'bagging_freq': 5,
            'min_child_samples': 50,
            'lambda_l1': 0.5,
            'lambda_l2': 1.0,
            'verbose': -1,
            'random_state': 42,
            'early_stopping_rounds': 50
        }
        
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse',
            callbacks=[lgb.log_evaluation(0)]
        )
        
        self.lgb_models.append(model)
        
        # Validate
        val_pred = model.predict(X_val)
        val_ic, _ = spearmanr(y_val, val_pred)
        
        logger.info(f"LightGBM validation IC: {val_ic:.4f}")
        return model
    
    def walk_forward_training(self, df):
        """Walk-forward training with expanding window."""
        dates = sorted(df['date'].unique())
        
        # Use 60% for initial training, 20% for validation, 20% for test
        train_end_idx = int(len(dates) * 0.6)
        val_end_idx = int(len(dates) * 0.8)
        
        train_dates = dates[:train_end_idx]
        val_dates = dates[train_end_idx:val_end_idx]
        test_dates = dates[val_end_idx:]
        
        logger.info(f"\nData Split:")
        logger.info(f"Train: {train_dates[0].date()} to {train_dates[-1].date()} ({len(train_dates)} days)")
        logger.info(f"Val: {val_dates[0].date()} to {val_dates[-1].date()} ({len(val_dates)} days)")
        logger.info(f"Test: {test_dates[0].date()} to {test_dates[-1].date()} ({len(test_dates)} days)")
        
        # Prepare data
        data = self.prepare_data(df, train_dates, val_dates, test_dates)
        X_train, y_train, X_val, y_val, X_test, y_test = data[:6]
        train_df, val_df, test_df, feature_cols = data[6:]
        
        # Train models
        logger.info("\nTraining models...")
        xgb_model = self.train_xgboost(X_train, y_train, X_val, y_val)
        lgb_model = self.train_lightgbm(X_train, y_train, X_val, y_val)
        
        # Test predictions
        xgb_pred = xgb_model.predict(X_test)
        lgb_pred = lgb_model.predict(X_test)
        ensemble_pred = (xgb_pred + lgb_pred) / 2
        
        # Calculate test metrics
        xgb_ic, _ = spearmanr(y_test, xgb_pred)
        lgb_ic, _ = spearmanr(y_test, lgb_pred)
        ensemble_ic, _ = spearmanr(y_test, ensemble_pred)
        
        logger.info(f"\nTest Results:")
        logger.info(f"XGBoost IC: {xgb_ic:.4f}")
        logger.info(f"LightGBM IC: {lgb_ic:.4f}")
        logger.info(f"Ensemble IC: {ensemble_ic:.4f}")
        
        # Store predictions
        test_df['pred_xgboost'] = xgb_pred
        test_df['pred_lightgbm'] = lgb_pred
        test_df['pred_ensemble'] = ensemble_pred
        
        # Calculate daily IC
        daily_ic = []
        for date in test_df['date'].unique():
            daily_data = test_df[test_df['date'] == date]
            if len(daily_data) > 10:
                ic, _ = spearmanr(daily_data[self.target_col], daily_data['pred_ensemble'])
                if not np.isnan(ic):
                    daily_ic.append(ic)
        
        ic_sharpe = np.mean(daily_ic) / np.std(daily_ic) if daily_ic else 0
        
        # Store results
        self.results = {
            'xgb_ic': xgb_ic,
            'lgb_ic': lgb_ic,
            'ensemble_ic': ensemble_ic,
            'ic_sharpe': ic_sharpe,
            'mean_daily_ic': np.mean(daily_ic) if daily_ic else 0,
            'test_predictions': test_df,
            'feature_names': feature_cols,
            'xgb_importance': xgb_model.feature_importances_,
            'lgb_importance': lgb_model.feature_importances_
        }
        
        return test_df
    
    def create_trading_signals(self, df):
        """Create trading signals from predictions."""
        # Rank predictions
        df['rank'] = df.groupby('date')['pred_ensemble'].rank(ascending=False)
        df['percentile'] = df.groupby('date')['pred_ensemble'].rank(pct=True)
        
        # Long top 10%, short bottom 10%
        df['signal'] = 0
        df.loc[df['percentile'] >= 0.9, 'signal'] = 1
        df.loc[df['percentile'] <= 0.1, 'signal'] = -1
        
        # Calculate signal performance
        df['signal_return'] = df['signal'] * df[self.target_col]
        
        return df
    
    def analyze_feature_importance(self):
        """Analyze top features."""
        if not self.results:
            return
        
        feature_names = self.results['feature_names']
        xgb_imp = self.results['xgb_importance']
        lgb_imp = self.results['lgb_importance']
        
        # Average importance
        avg_importance = (xgb_imp + lgb_imp) / 2
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'xgb_importance': xgb_imp,
            'lgb_importance': lgb_imp,
            'avg_importance': avg_importance
        }).sort_values('avg_importance', ascending=False)
        
        # Save to CSV
        importance_df.to_csv(self.output_dir / 'feature_importance.csv', index=False)
        
        logger.info("\nTop 15 Most Important Features:")
        for idx, row in importance_df.head(15).iterrows():
            logger.info(f"  {row['feature']}: {row['avg_importance']:.4f}")
        
        return importance_df
    
    def plot_results(self):
        """Create result visualizations."""
        if not self.results:
            return
        
        test_df = self.results['test_predictions']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Model comparison
        models = ['XGBoost', 'LightGBM', 'Ensemble']
        ics = [self.results['xgb_ic'], self.results['lgb_ic'], self.results['ensemble_ic']]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        axes[0, 0].bar(models, ics, color=colors)
        axes[0, 0].set_title('Model IC Comparison', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylabel('Information Coefficient')
        axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        for i, v in enumerate(ics):
            axes[0, 0].text(i, v, f'{v:.4f}', ha='center', va='bottom')
        
        # 2. Cumulative IC over time
        daily_ic = test_df.groupby('date').apply(
            lambda x: spearmanr(x[self.target_col], x['pred_ensemble'])[0] if len(x) > 10 else 0
        )
        
        axes[0, 1].plot(daily_ic.index, daily_ic.cumsum(), color='#2ca02c', linewidth=2)
        axes[0, 1].set_title('Cumulative IC Over Time', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Cumulative IC')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Prediction distribution
        axes[1, 0].hist(test_df['pred_ensemble'], bins=50, alpha=0.7, color='#9467bd', edgecolor='black')
        axes[1, 0].set_title('Ensemble Prediction Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Predicted Return')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(x=0, color='red', linestyle='--', alpha=0.5)
        
        # 4. Actual returns by prediction decile
        try:
            # Try to create 10 deciles, but handle duplicates
            test_df['pred_decile'] = pd.qcut(test_df['pred_ensemble'], q=10, labels=False, duplicates='drop')
            decile_returns = test_df.groupby('pred_decile')[self.target_col].mean()
            
            # Plot available deciles
            decile_labels = sorted(test_df['pred_decile'].dropna().unique())
            axes[1, 1].bar(range(len(decile_labels)), decile_returns.values, color='#17becf')
            axes[1, 1].set_title('Actual Returns by Prediction Decile', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Prediction Decile')
            axes[1, 1].set_ylabel('Mean Actual Return')
            axes[1, 1].set_xticks(range(len(decile_labels)))
            axes[1, 1].set_xticklabels([str(int(d)+1) for d in decile_labels])
            axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        except Exception as e:
            # If qcut fails completely, use simple rank-based deciles
            logger.warning(f"Could not create prediction deciles: {e}")
            test_df['pred_rank'] = test_df['pred_ensemble'].rank(pct=True)
            test_df['pred_decile'] = (test_df['pred_rank'] * 10).clip(upper=9).astype(int)
            decile_returns = test_df.groupby('pred_decile')[self.target_col].mean()
            
            axes[1, 1].bar(range(10), decile_returns.values, color='#17becf')
            axes[1, 1].set_title('Actual Returns by Prediction Decile (Rank-based)', fontsize=12, fontweight='bold')
            axes[1, 1].set_xlabel('Prediction Decile')
            axes[1, 1].set_ylabel('Mean Actual Return')
            axes[1, 1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        
        plt.suptitle(f'Alpha Model Performance - IC Sharpe: {self.results["ic_sharpe"]:.2f}', 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        plot_path = self.output_dir / 'model_performance.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved performance plots to {plot_path}")
    
    def save_results(self):
        """Save all results and models."""
        # Save predictions
        if 'test_predictions' in self.results:
            pred_path = self.output_dir / 'predictions.parquet'
            self.results['test_predictions'].to_parquet(pred_path, index=False)
            logger.info(f"Saved predictions to {pred_path}")

        # Save metrics
        metrics = {
            'xgboost_ic': float(self.results['xgb_ic']),
            'lightgbm_ic': float(self.results['lgb_ic']),
            'ensemble_ic': float(self.results['ensemble_ic']),
            'ic_sharpe': float(self.results['ic_sharpe']),
            'mean_daily_ic': float(self.results['mean_daily_ic'])
        }
        metrics_path = self.output_dir / 'metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")

        # Save models
        for i, (xgb_model, lgb_model) in enumerate(zip(self.xgb_models, self.lgb_models)):
            joblib.dump(xgb_model, self.output_dir / f'xgboost_model_{i}.pkl')
            joblib.dump(lgb_model, self.output_dir / f'lightgbm_model_{i}.pkl')

        # Save scalers
        for i, scaler in enumerate(self.scalers):
            joblib.dump(scaler, self.output_dir / f'scaler_{i}.pkl')

        # NEW: Save the exact, ordered feature list used to fit the scaler/models
        try:
            feat_path = self.output_dir / 'feature_columns.json'
            with open(feat_path, 'w') as f:
                json.dump(self.results['feature_names'], f)  # ordered list
            logger.info(f"Saved exact training feature list to {feat_path}")
        except Exception as e:
            logger.warning(f"Could not save feature_columns.json: {e}")

        logger.info(f"Saved models to {self.output_dir}")

    
    def run_complete_pipeline(self):
        """Execute the complete pipeline."""
        logger.info("="*60)
        logger.info("Starting Optimized GBM Alpha Pipeline")
        logger.info("="*60)
        
        # Load data
        df = self.load_data()
        
        # Walk-forward training and testing
        test_predictions = self.walk_forward_training(df)
        
        # Create trading signals
        signals_df = self.create_trading_signals(test_predictions)
        
        # Analyze feature importance
        self.analyze_feature_importance()
        
        # Create visualizations
        self.plot_results()
        
        # Save everything
        self.save_results()
        
        logger.info("\n" + "="*60)
        logger.info("Pipeline Complete!")
        logger.info("="*60)
        
        # Print summary
        self.print_summary()
        
        return signals_df
    
    def print_summary(self):
        """Print final summary."""
        logger.info("\n" + "="*60)
        logger.info("FINAL PERFORMANCE SUMMARY")
        logger.info("="*60)
        
        logger.info(f"\nModel Performance:")
        logger.info(f"  XGBoost IC:  {self.results['xgb_ic']:.4f}")
        logger.info(f"  LightGBM IC: {self.results['lgb_ic']:.4f}")
        logger.info(f"  Ensemble IC: {self.results['ensemble_ic']:.4f}")
        
        logger.info(f"\nRisk-Adjusted Performance:")
        logger.info(f"  IC Sharpe Ratio: {self.results['ic_sharpe']:.2f}")
        logger.info(f"  Mean Daily IC:   {self.results['mean_daily_ic']:.4f}")
        
        # Determine strategy viability
        ensemble_ic = self.results['ensemble_ic']
        ic_sharpe = self.results['ic_sharpe']
        
        logger.info(f"\nStrategy Assessment:")
        if ensemble_ic > 0.02 and ic_sharpe > 1.0:
            logger.info("✅ STRONG SIGNAL - Strategy shows excellent predictive power")
        elif ensemble_ic > 0.01 and ic_sharpe > 0.5:
            logger.info("✅ VIABLE SIGNAL - Strategy shows promise for production")
        elif ensemble_ic > 0:
            logger.info("⚠️  WEAK SIGNAL - Needs improvement but has potential")
        else:
            logger.info("❌ NO EDGE - Strategy doesn't show predictive power")
        
        logger.info("\n" + "="*60)

def main():
    """Main execution function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Optimized GBM Alpha Pipeline')
    parser.add_argument(
        '--features-path', 
        type=str,
        default='sp500_features_enhanced/features_with_fundamentals.parquet',
        help='Path to enhanced features with fundamentals'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='gbm_alpha_output',
        help='Output directory for results'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = OptimizedGBMPipeline(
        features_path=args.features_path,
        output_dir=args.output_dir
    )
    
    # Run complete pipeline
    signals = pipeline.run_complete_pipeline()
    
    logger.info(f"\nAll outputs saved to {args.output_dir}/")
    
    return signals

if __name__ == '__main__':
    main()