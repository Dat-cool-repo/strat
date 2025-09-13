#!/usr/bin/env python3
"""
Cross-Sectional XGBoost Model for S&P 500 Alpha
================================================
Implements proper walk-forward validation with purging and embargo.
Optimized for ranking stocks cross-sectionally at each time point.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json
import pickle
import joblib
from dataclasses import dataclass

import xgboost as xgb
from sklearn.preprocessing import RobustScaler
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import seaborn as sns

# Setup
warnings.filterwarnings('ignore')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    train_months: int = 24  # 2 years training
    val_months: int = 6     # 6 months validation
    step_months: int = 3    # Step forward 3 months
    embargo_days: int = 21  # Embargo period to prevent leakage
    min_train_samples: int = 10000  # Minimum samples needed to train


class CrossSectionalXGBoost:
    """
    XGBoost model for cross-sectional stock ranking.
    Implements walk-forward validation with proper purging.
    """
    
    def __init__(self, 
                 features_path: Path,
                 output_dir: Path,
                 target_col: str = 'fwdret_5d',
                 config: WalkForwardConfig = None):
        """
        Initialize the model.
        
        Args:
            features_path: Path to features.parquet
            output_dir: Directory for outputs
            target_col: Target variable
            config: Walk-forward configuration
        """
        self.features_path = Path(features_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.target_col = target_col
        self.config = config or WalkForwardConfig()
        
        # Model storage
        self.models = []
        self.scalers = []
        self.feature_importance = []
        self.validation_scores = []
        
    def load_features(self) -> pd.DataFrame:
        """Load feature data from parquet."""
        logger.info(f"Loading features from {self.features_path}")
        
        df = pd.read_parquet(self.features_path)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values(['date', 'ticker']).reset_index(drop=True)
        
        # Basic info
        logger.info(f"Loaded {len(df):,} rows")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
        logger.info(f"Tickers: {df['ticker'].nunique()}")
        
        # Get feature columns
        self.feature_cols = [col for col in df.columns 
                            if col not in ['date', 'ticker'] 
                            and not col.startswith('fwdret')]
        logger.info(f"Features: {len(self.feature_cols)}")
        
        return df
    
    def create_walk_forward_splits(self, df: pd.DataFrame, use_expanding_window: bool = True) -> List[Tuple]:
        """
        Create walk-forward train/validation splits with embargo.
        
        Args:
            df: DataFrame with date column
            use_expanding_window: If True, use all available history. If False, use fixed window.
        
        Returns:
            List of (train_dates, val_dates) tuples
        """
        dates = df['date'].unique()
        dates = np.sort(dates)
        
        splits = []
        
        # More accurate: use actual trading days per year
        days_per_month = 21  # approximate
        days_per_year = 252  # more accurate
        
        if use_expanding_window:
            # EXPANDING WINDOW: Use ALL available history
            # Start with minimum 2 years of data
            min_train_days = self.config.train_months * days_per_month
            train_start_idx = 0  # Always start from beginning
            
            # Initial training period end
            initial_train_end = min_train_days
            
            # Start validation after initial training
            current_val_start = initial_train_end + self.config.embargo_days
            
            while True:
                # Validation window
                val_end_idx = current_val_start + self.config.val_months * days_per_month
                
                if val_end_idx >= len(dates):
                    break
                
                # Use ALL data from start to current point
                train_end_idx = current_val_start - self.config.embargo_days
                train_dates = dates[train_start_idx:train_end_idx]
                val_dates = dates[current_val_start:val_end_idx]
                
                logger.info(f"Split {len(splits)+1}: Train {len(train_dates)} days "
                        f"({len(train_dates)/days_per_year:.1f} years), "
                        f"Val {len(val_dates)} days")
                
                splits.append((train_dates, val_dates))
                
                # Step forward for next validation period
                current_val_start += self.config.step_months * days_per_month
                
        else:
            # FIXED WINDOW: Original approach (limited data usage)
            train_start_idx = 0
            
            while True:
                train_end_idx = train_start_idx + self.config.train_months * days_per_month
                val_start_idx = train_end_idx + self.config.embargo_days
                val_end_idx = val_start_idx + self.config.val_months * days_per_month
                
                if val_end_idx >= len(dates):
                    break
                
                train_dates = dates[train_start_idx:train_end_idx]
                val_dates = dates[val_start_idx:val_end_idx]
                
                splits.append((train_dates, val_dates))
                train_start_idx += self.config.step_months * days_per_month
        
        logger.info(f"Created {len(splits)} walk-forward splits")
        logger.info(f"Last split uses {len(splits[-1][0])/days_per_year:.1f} years of training data")
        
        return splits
    
    def apply_purging_embargo(self, 
                             df: pd.DataFrame,
                             train_dates: np.ndarray,
                             val_dates: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply purging and embargo to prevent leakage.
        
        Purging: Remove training samples with labels that overlap validation period.
        Embargo: Add gap between train and validation to prevent leakage.
        """
        # Get train and validation data
        train_df = df[df['date'].isin(train_dates)].copy()
        val_df = df[df['date'].isin(val_dates)].copy()
        
        # Additional purging: remove last embargo_days from training
        # (their labels might leak into validation period)
        train_cutoff = train_dates[-self.config.embargo_days] if len(train_dates) > self.config.embargo_days else train_dates[0]
        train_df = train_df[train_df['date'] <= train_cutoff]
        
        return train_df, val_df
    
    def compute_information_coefficient(self, 
                                       y_true: np.ndarray, 
                                       y_pred: np.ndarray,
                                       dates: np.ndarray) -> Dict:
        """
        Compute Information Coefficient (rank correlation) by date.
        
        Returns:
            Dictionary with IC statistics
        """
        # Create DataFrame for easier grouping
        df = pd.DataFrame({
            'date': dates,
            'y_true': y_true,
            'y_pred': y_pred
        })
        
        # Compute daily IC
        daily_ic = []
        for date, group in df.groupby('date'):
            if len(group) > 1:
                ic, _ = spearmanr(group['y_true'], group['y_pred'])
                if not np.isnan(ic):
                    daily_ic.append(ic)
        
        daily_ic = np.array(daily_ic)
        
        return {
            'mean_ic': np.mean(daily_ic),
            'std_ic': np.std(daily_ic),
            'ic_sharpe': np.mean(daily_ic) / np.std(daily_ic) if np.std(daily_ic) > 0 else 0,
            'daily_ic': daily_ic
        }
    
        
    def train_single_model(self, 
                        train_df: pd.DataFrame,
                        val_df: pd.DataFrame,
                        split_idx: int) -> Dict:
        """
        Train a single XGBoost model on one split.
        Modified to handle larger datasets efficiently.
        """
        logger.info(f"Training model for split {split_idx + 1}")
        logger.info(f"  Training samples: {len(train_df):,} ({len(train_df)/252:.1f} stock-years)")
        logger.info(f"  Validation samples: {len(val_df):,}")
        
        # Prepare data
        X_train = train_df[self.feature_cols].values
        y_train = train_df[self.target_col].values
        X_val = val_df[self.feature_cols].values
        y_val = val_df[self.target_col].values
        val_dates = val_df['date'].values
        
        # Handle missing values
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_val = np.nan_to_num(X_val, nan=0.0)
        
        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # XGBoost parameters - adjusted for larger datasets
        xgb_params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,  # Slightly deeper for more data
            'learning_rate': 0.03,
            'n_estimators': 1000,  # More trees
            'subsample': 0.7,  # More aggressive subsampling for large data
            'colsample_bytree': 0.7,
            'min_child_weight': 100,  # Higher for more samples
            'gamma': 0.1,
            'reg_alpha': 0.01,
            'reg_lambda': 1.0,
            'random_state': 42 + split_idx,
            'n_jobs': -1,
            'tree_method': 'hist',  # Efficient for large datasets
            'eval_metric': 'rmse',
            'early_stopping_rounds': 50
        }
        
        # For very large datasets, consider adding sampling
        if len(train_df) > 500000:
            logger.info(f"  Large dataset detected, using additional subsampling")
            xgb_params['subsample'] = 0.5
            xgb_params['colsample_bytree'] = 0.6
        
        # Train model
        model = xgb.XGBRegressor(**xgb_params)
        
        model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )
        
        # Get predictions
        y_pred = model.predict(X_val_scaled)
        
        # Compute metrics
        ic_metrics = self.compute_information_coefficient(y_val, y_pred, val_dates)
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info(f"  Validation IC: {ic_metrics['mean_ic']:.4f} "
                f"(Sharpe: {ic_metrics['ic_sharpe']:.2f})")
        logger.info(f"  Best iteration: {model.best_iteration}")
        
        return {
            'model': model,
            'scaler': scaler,
            'importance': importance,
            'metrics': ic_metrics,
            'train_period': f"{train_df['date'].min()} to {train_df['date'].max()}",
            'val_period': f"{val_df['date'].min()} to {val_df['date'].max()}",
            'train_samples': len(train_df)
        }
    def walk_forward_train(self, df: pd.DataFrame) -> None:
        """
        Train models using walk-forward validation.
        """
        logger.info("="*60)
        logger.info("Starting Walk-Forward Training")
        logger.info("="*60)
        
        # Create splits
        splits = self.create_walk_forward_splits(df)
        
        # Train model for each split
        for i, (train_dates, val_dates) in enumerate(splits):
            logger.info(f"\nSplit {i+1}/{len(splits)}")
            
            # Apply purging and embargo
            train_df, val_df = self.apply_purging_embargo(df, train_dates, val_dates)
            
            # Check minimum samples
            if len(train_df) < self.config.min_train_samples:
                logger.warning(f"Skipping split {i+1}: insufficient training data")
                continue
            
            # Train model
            result = self.train_single_model(train_df, val_df, i)
            
            # Store results
            self.models.append(result['model'])
            self.scalers.append(result['scaler'])
            self.feature_importance.append(result['importance'])
            self.validation_scores.append(result['metrics'])
        
        logger.info("\n" + "="*60)
        logger.info("Walk-Forward Training Complete")
        logger.info("="*60)
        
        # Summary statistics
        all_ic = [s['mean_ic'] for s in self.validation_scores]
        all_sharpe = [s['ic_sharpe'] for s in self.validation_scores]
        
        logger.info(f"\nValidation Summary:")
        logger.info(f"  Mean IC: {np.mean(all_ic):.4f} ± {np.std(all_ic):.4f}")
        logger.info(f"  Mean IC Sharpe: {np.mean(all_sharpe):.2f} ± {np.std(all_sharpe):.2f}")
    
    def test_final_model(self, df: pd.DataFrame, test_start: str = '2024-01-01') -> pd.DataFrame:
        """
        Test the ensemble of models on out-of-sample data.
        """
        logger.info("\n" + "="*60)
        logger.info("Testing on Out-of-Sample Data")
        logger.info("="*60)
        
        # Get test data
        test_df = df[df['date'] >= pd.to_datetime(test_start)].copy()
        logger.info(f"Test period: {test_df['date'].min()} to {test_df['date'].max()}")
        logger.info(f"Test samples: {len(test_df):,}")
        
        # Prepare features
        X_test = test_df[self.feature_cols].values
        X_test = np.nan_to_num(X_test, nan=0.0)
        
        # Get predictions from all models (ensemble)
        all_predictions = []
        
        for model, scaler in zip(self.models, self.scalers):
            X_test_scaled = scaler.transform(X_test)
            pred = model.predict(X_test_scaled)
            all_predictions.append(pred)
        
        # Ensemble prediction (simple average)
        y_pred = np.mean(all_predictions, axis=0)
        
        # Add predictions to dataframe
        test_df['prediction'] = y_pred
        
        # Compute test metrics
        if self.target_col in test_df.columns:
            y_true = test_df[self.target_col].values
            test_dates = test_df['date'].values
            
            ic_metrics = self.compute_information_coefficient(y_true, y_pred, test_dates)
            
            logger.info(f"\nTest Set Performance:")
            logger.info(f"  Mean IC: {ic_metrics['mean_ic']:.4f}")
            logger.info(f"  IC Sharpe: {ic_metrics['ic_sharpe']:.2f}")
            
            # Save test metrics
            test_df['ic_metrics'] = json.dumps(ic_metrics, default=str)
        
        return test_df
    
    def compute_feature_importance_summary(self) -> pd.DataFrame:
        """
        Aggregate feature importance across all models.
        """
        # Combine all importance dataframes
        all_importance = pd.concat(self.feature_importance)
        
        # Average importance by feature
        importance_summary = all_importance.groupby('feature')['importance'].agg([
            'mean', 'std', 'count'
        ]).sort_values('mean', ascending=False)
        
        importance_summary['rank'] = range(1, len(importance_summary) + 1)
        
        return importance_summary
    
    def create_trading_signals(self, predictions_df: pd.DataFrame, 
                              n_long: int = 50, n_short: int = 50) -> pd.DataFrame:
        """
        Convert predictions to trading signals.
        """
        df = predictions_df.copy()
        
        # Rank predictions within each date
        df['pred_rank'] = df.groupby('date')['prediction'].rank(ascending=False)
        df['n_stocks'] = df.groupby('date')['prediction'].transform('count')
        
        # Create signals
        df['signal'] = 0
        df.loc[df['pred_rank'] <= n_long, 'signal'] = 1  # Long
        df.loc[df['pred_rank'] > df['n_stocks'] - n_short, 'signal'] = -1  # Short
        
        # Add quintile labels
        df['quintile'] = pd.qcut(
            df.groupby('date')['prediction'].rank(pct=True),
            q=5,
            labels=['Q1_worst', 'Q2', 'Q3', 'Q4', 'Q5_best']
        )
        
        return df
    
    def plot_validation_ic(self):
        """Plot Information Coefficient over validation periods."""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # IC over time
        all_ic = [s['mean_ic'] for s in self.validation_scores]
        axes[0].plot(range(len(all_ic)), all_ic, 'o-')
        axes[0].axhline(y=np.mean(all_ic), color='r', linestyle='--', 
                       label=f'Mean: {np.mean(all_ic):.4f}')
        axes[0].set_xlabel('Validation Split')
        axes[0].set_ylabel('Information Coefficient')
        axes[0].set_title('Validation IC Across Walk-Forward Splits')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # IC distribution
        all_daily_ic = np.concatenate([s['daily_ic'] for s in self.validation_scores])
        axes[1].hist(all_daily_ic, bins=50, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=np.mean(all_daily_ic), color='r', linestyle='--',
                       label=f'Mean: {np.mean(all_daily_ic):.4f}')
        axes[1].set_xlabel('Daily IC')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Daily Information Coefficients')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.output_dir / 'validation_ic.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved IC plot to {plot_path}")
    
    def save_models(self):
        """Save all models and metadata."""
        # Save models
        models_path = self.output_dir / 'xgb_models.pkl'
        joblib.dump({
            'models': self.models,
            'scalers': self.scalers,
            'feature_cols': self.feature_cols,
            'config': self.config
        }, models_path)
        logger.info(f"Saved models to {models_path}")
        
        # Save feature importance
        importance_summary = self.compute_feature_importance_summary()
        importance_path = self.output_dir / 'feature_importance.csv'
        importance_summary.to_csv(importance_path)
        logger.info(f"Saved feature importance to {importance_path}")
        
        # Save validation scores
        scores_path = self.output_dir / 'validation_scores.json'
        with open(scores_path, 'w') as f:
            json.dump(self.validation_scores, f, indent=2, default=str)
        logger.info(f"Saved validation scores to {scores_path}")
    
    def run_full_pipeline(self, test_start: str = '2024-01-01'):
        """Execute the complete modeling pipeline."""
        # Load data
        df = self.load_features()
        
        # Remove rows with missing target
        df = df[df[self.target_col].notna()].copy()
        logger.info(f"Data after removing missing targets: {len(df):,} rows")
        
        # Walk-forward training
        self.walk_forward_train(df)
        
        # Test on out-of-sample data
        test_predictions = self.test_final_model(df, test_start)
        
        # Create trading signals
        signals_df = self.create_trading_signals(test_predictions)
        
        # Save outputs
        self.save_models()
        
        # Save predictions
        predictions_path = self.output_dir / 'predictions.parquet'
        signals_df.to_parquet(predictions_path, index=False)
        logger.info(f"Saved predictions to {predictions_path}")
        
        # Plot validation metrics
        self.plot_validation_ic()
        
        # Feature importance plot
        self.plot_feature_importance()
        
        return signals_df
    
    def plot_feature_importance(self, top_n: int = 20):
        """Plot top feature importances."""
        importance = self.compute_feature_importance_summary()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = importance.head(top_n)
        y_pos = np.arange(len(top_features))
        
        ax.barh(y_pos, top_features['mean'], xerr=top_features['std'], 
                align='center', alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top_features.index)
        ax.invert_yaxis()
        ax.set_xlabel('Average Importance')
        ax.set_title(f'Top {top_n} Features Across All Models')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.output_dir / 'feature_importance.png'
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved feature importance plot to {plot_path}")


def main():
    """Main execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Cross-Sectional XGBoost with Walk-Forward Validation')
    parser.add_argument('--features-path', type=str, default='sp500_features/features.parquet',
                       help='Path to features.parquet')
    parser.add_argument('--output-dir', type=str, default='sp500_xgboost',
                       help='Output directory')
    parser.add_argument('--target', type=str, default='fwdret_21d',
                       help='Target variable')
    parser.add_argument('--test-start', type=str, default='2024-01-01',
                       help='Start date for test set')
    parser.add_argument('--train-months', type=int, default=24,
                       help='Training window in months')
    parser.add_argument('--val-months', type=int, default=6,
                       help='Validation window in months')
    parser.add_argument('--step-months', type=int, default=3,
                       help='Step size in months')
    
    args = parser.parse_args()
    
    # Configure walk-forward
    config = WalkForwardConfig(
        train_months=args.train_months,
        val_months=args.val_months,
        step_months=args.step_months,
        embargo_days=21
    )
    
    # Initialize model
    model = CrossSectionalXGBoost(
        features_path=Path(args.features_path),
        output_dir=Path(args.output_dir),
        target_col=args.target,
        config=config
    )
    
    # Run pipeline
    predictions = model.run_full_pipeline(test_start=args.test_start)
    
    logger.info("\n" + "="*60)
    logger.info("Pipeline Complete!")
    logger.info(f"Outputs saved to {args.output_dir}")
    logger.info("="*60)


if __name__ == '__main__':
    main()