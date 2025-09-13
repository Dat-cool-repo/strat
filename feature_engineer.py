#!/usr/bin/env python3
"""
Feature Engineering Pipeline for S&P 500 Alpha Signals (Optimized)
====================================================================
Vectorized implementation using NumPy and efficient pandas operations.
Avoids slow groupby.transform(lambda) patterns in favor of vectorized computations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime
from numba import jit, prange
import bottleneck as bn  # Faster rolling operations if available

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

# Try to import bottleneck for faster operations
try:
    import bottleneck as bn
    HAS_BOTTLENECK = True
    logger.info("Using bottleneck for accelerated computations")
except ImportError:
    HAS_BOTTLENECK = False
    logger.info("Bottleneck not available, using numpy/pandas")


@jit(nopython=True)
def fast_rolling_zscore(values: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated rolling z-score computation."""
    n = len(values)
    result = np.full(n, np.nan)
    
    for i in range(window-1, n):
        window_data = values[i-window+1:i+1]
        if not np.all(np.isnan(window_data)):
            mean = np.nanmean(window_data)
            std = np.nanstd(window_data)
            if std > 0:
                result[i] = (values[i] - mean) / std
    
    return result


@jit(nopython=True)
def fast_rolling_skew(values: np.ndarray, window: int) -> np.ndarray:
    """Numba-accelerated rolling skewness."""
    n = len(values)
    result = np.full(n, np.nan)
    
    for i in range(window-1, n):
        window_data = values[i-window+1:i+1]
        valid_data = window_data[~np.isnan(window_data)]
        
        if len(valid_data) >= 3:
            mean = np.mean(valid_data)
            std = np.std(valid_data)
            if std > 0:
                skew = np.mean(((valid_data - mean) / std) ** 3)
                result[i] = skew
    
    return result


class VectorizedFeatureEngineer:
    """
    Optimized feature engineering using vectorized operations.
    """
    
    def __init__(self, input_dir: Path, output_dir: Path):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Feature configuration
        self.momentum_windows = np.array([5, 10, 21, 63, 126, 252])
        self.volatility_windows = np.array([5, 10, 21, 63, 126])
        self.liquidity_windows = np.array([5, 10, 21])
        
    def load_panel(self) -> pd.DataFrame:
        """Load and prepare panel data with optimized dtypes."""
        panel_path = self.input_dir / 'panel.parquet'
        logger.info(f"Loading panel data from {panel_path}")
        
        df = pd.read_parquet(panel_path)
        
        # Optimize dtypes for memory efficiency
        df['date'] = pd.to_datetime(df['date'])
        df['ticker'] = df['ticker'].astype('category')  # Categorical for memory efficiency
        
        # Sort once and create index for faster operations
        df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
        
        # Pre-compute ticker groups for vectorized operations
        self.ticker_groups = df.groupby('ticker').groups
        self.tickers = df['ticker'].cat.categories.tolist()
        
        logger.info(f"Loaded {len(df):,} rows for {len(self.tickers)} tickers")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        return df
    
    def compute_momentum_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized momentum computations."""
        logger.info("Computing momentum features (vectorized)...")
        
        # Pre-allocate arrays for features
        n_rows = len(df)
        
        # Sort by ticker, date for efficient rolling
        df = df.sort_values(['ticker', 'date'])
        
        # Get returns as numpy array for faster computation
        returns = df['ret_1d'].values
        
        # Create ticker boundaries for vectorized operations
        ticker_codes = df['ticker'].cat.codes.values
        ticker_changes = np.concatenate([[True], ticker_codes[1:] != ticker_codes[:-1]])
        
        for window in self.momentum_windows:
            # Vectorized rolling sum using pandas (optimized C implementation)
            mom_values = np.full(n_rows, np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_returns = returns[mask]
                
                if len(ticker_returns) >= window:
                    # Use numpy's convolution for rolling sum (very fast)
                    kernel = np.ones(window)
                    rolled_sum = np.convolve(ticker_returns, kernel, mode='valid')
                    mom_values[mask][window-1:] = rolled_sum
            
            df[f'mom_{window}'] = mom_values
            
            # Vectorized z-score computation
            if window <= 126:  # Only for smaller windows to save memory
                zscore_window = window * 2
                mom_zscore = np.full(n_rows, np.nan)
                
                for ticker in self.tickers:
                    mask = df['ticker'] == ticker
                    ticker_mom = mom_values[mask]
                    
                    if len(ticker_mom) >= zscore_window:
                        if HAS_BOTTLENECK:
                            rolling_mean = bn.move_mean(ticker_mom, zscore_window, min_count=window)
                            rolling_std = bn.move_std(ticker_mom, zscore_window, min_count=window)
                        else:
                            rolling_mean = pd.Series(ticker_mom).rolling(zscore_window, min_periods=window).mean().values
                            rolling_std = pd.Series(ticker_mom).rolling(zscore_window, min_periods=window).std().values
                        
                        mom_zscore[mask] = (ticker_mom - rolling_mean) / (rolling_std + 1e-8)
                
                df[f'mom_{window}_zscore'] = mom_zscore
        
        # Vectorized MACD computation
        macd_pairs = [(12, 26), (5, 21), (21, 63)]
        for fast, slow in macd_pairs:
            if f'mom_{fast}' in df.columns and f'mom_{slow}' in df.columns:
                df[f'macd_{fast}_{slow}'] = df[f'mom_{fast}'].values - df[f'mom_{slow}'].values
        
        # Vectorized momentum consistency
        for window in [21, 63]:
            consistency = np.full(n_rows, np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_returns = returns[mask]
                
                if len(ticker_returns) >= window:
                    # Vectorized rolling mean of boolean array
                    positive_returns = (ticker_returns > 0).astype(float)
                    if HAS_BOTTLENECK:
                        rolled_mean = bn.move_mean(positive_returns, window, min_count=window//2)
                    else:
                        kernel = np.ones(window) / window
                        rolled_mean = np.convolve(positive_returns, kernel, mode='same')
                    
                    consistency[mask] = rolled_mean
            
            df[f'mom_consistency_{window}'] = consistency
        
        return df
    
    def compute_volatility_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized volatility computations."""
        logger.info("Computing volatility features (vectorized)...")
        
        returns = df['ret_1d'].values
        n_rows = len(df)
        sqrt_252 = np.sqrt(252)
        
        for window in self.volatility_windows:
            vol = np.full(n_rows, np.nan)
            dvol = np.full(n_rows, np.nan)
            uvol = np.full(n_rows, np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_returns = returns[mask]
                
                if len(ticker_returns) >= window:
                    # Standard volatility - vectorized
                    if HAS_BOTTLENECK:
                        vol_values = bn.move_std(ticker_returns, window, min_count=window//2) * sqrt_252
                    else:
                        vol_values = pd.Series(ticker_returns).rolling(window, min_periods=window//2).std().values * sqrt_252
                    
                    vol[mask] = vol_values
                    
                    # Downside volatility - vectorized
                    neg_returns = np.minimum(ticker_returns, 0)
                    dvol_sq = pd.Series(neg_returns**2).rolling(window, min_periods=window//2).mean().values
                    dvol[mask] = np.sqrt(dvol_sq) * sqrt_252
                    
                    # Upside volatility - vectorized
                    pos_returns = np.maximum(ticker_returns, 0)
                    uvol_sq = pd.Series(pos_returns**2).rolling(window, min_periods=window//2).mean().values
                    uvol[mask] = np.sqrt(uvol_sq) * sqrt_252
            
            df[f'vol_{window}'] = vol
            df[f'dvol_{window}'] = dvol
            df[f'uvol_{window}'] = uvol
        
        # Vectorized Parkinson volatility
        if all(col in df.columns for col in ['high', 'low']):
            # Ensure high >= low (data quality check)
            high_values = df['high'].values
            low_values = df['low'].values
            
            # Fix any cases where high < low (data errors)
            mask_invalid = high_values < low_values
            if mask_invalid.any():
                logger.warning(f"Found {mask_invalid.sum()} rows where high < low, fixing...")
                temp = high_values[mask_invalid].copy()
                high_values[mask_invalid] = low_values[mask_invalid]
                low_values[mask_invalid] = temp
            
            # Add small epsilon to avoid division by zero
            hl_ratio = np.log(np.maximum(high_values / (low_values + 1e-10), 1.0001))
            parkinson_const = 1 / (4 * np.log(2))
            
            for window in [5, 21]:
                park_vol = np.full(n_rows, np.nan)
                
                for ticker in self.tickers:
                    mask = df['ticker'] == ticker
                    ticker_hl = hl_ratio[mask]
                    
                    if len(ticker_hl) >= window:
                        hl_sq = ticker_hl ** 2
                        if HAS_BOTTLENECK:
                            # Ensure we don't take sqrt of negative values
                            mean_values = bn.move_mean(hl_sq, window, min_count=window//2)
                            park_values = np.sqrt(np.maximum(mean_values * parkinson_const, 0)) * sqrt_252
                        else:
                            mean_values = pd.Series(hl_sq).rolling(window, min_periods=window//2).mean().values
                            park_values = np.sqrt(np.maximum(mean_values * parkinson_const, 0)) * sqrt_252
                        
                        park_vol[mask] = park_values
                
                df[f'parkinson_vol_{window}'] = park_vol
        
        # Vectorized ATR
        if all(col in df.columns for col in ['high', 'low', 'close']):
            high = df['high'].values
            low = df['low'].values
            close = df['close'].values
            
            # Vectorized previous close
            prev_close = np.roll(close, 1)
            prev_close[df['ticker'] != df['ticker'].shift(1)] = np.nan
            
            # Vectorized true range
            tr1 = high - low
            tr2 = np.abs(high - prev_close)
            tr3 = np.abs(low - prev_close)
            true_range = np.maximum(tr1, np.maximum(tr2, tr3))
            
            for window in [14, 21]:
                atr = np.full(n_rows, np.nan)
                
                for ticker in self.tickers:
                    mask = df['ticker'] == ticker
                    ticker_tr = true_range[mask]
                    
                    if len(ticker_tr) >= window:
                        if HAS_BOTTLENECK:
                            atr_values = bn.move_mean(ticker_tr, window, min_count=window//2)
                        else:
                            atr_values = pd.Series(ticker_tr).rolling(window, min_periods=window//2).mean().values
                        
                        atr[mask] = atr_values
                
                df[f'atr_{window}'] = atr
                df[f'atr_{window}_norm'] = atr / (close + 1e-10)
        
        return df
    
    def compute_liquidity_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized liquidity computations."""
        logger.info("Computing liquidity features (vectorized)...")
        
        # Ensure dollar_vol exists
        if 'dollar_vol' not in df.columns:
            df['dollar_vol'] = df['close'].values * df['volume'].values
        
        dollar_vol = df['dollar_vol'].values
        volume = df['volume'].values
        returns = df['ret_1d'].values
        n_rows = len(df)
        
        for window in self.liquidity_windows:
            dvol_mean = np.full(n_rows, np.nan)
            dvol_std = np.full(n_rows, np.nan)
            vol_zscore = np.full(n_rows, np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_dvol = dollar_vol[mask]
                ticker_vol = volume[mask]
                
                if len(ticker_dvol) >= window:
                    # Dollar volume stats - vectorized
                    if HAS_BOTTLENECK:
                        dvol_mean[mask] = bn.move_mean(ticker_dvol, window, min_count=window//2)
                        dvol_std[mask] = bn.move_std(ticker_dvol, window, min_count=window//2)
                        
                        # Volume z-score
                        vol_mean = bn.move_mean(ticker_vol, window*4, min_count=window)
                        vol_std = bn.move_std(ticker_vol, window*4, min_count=window)
                    else:
                        dvol_mean[mask] = pd.Series(ticker_dvol).rolling(window, min_periods=window//2).mean().values
                        dvol_std[mask] = pd.Series(ticker_dvol).rolling(window, min_periods=window//2).std().values
                        
                        vol_mean = pd.Series(ticker_vol).rolling(window*4, min_periods=window).mean().values
                        vol_std = pd.Series(ticker_vol).rolling(window*4, min_periods=window).std().values
                    
                    vol_zscore[mask] = (ticker_vol - vol_mean) / (vol_std + 1e-8)
            
            df[f'dvol_{window}_mean'] = dvol_mean
            df[f'dvol_{window}_std'] = dvol_std
            df[f'volume_zscore_{window}'] = vol_zscore
        
        # Vectorized Amihud illiquidity
        amihud_daily = np.abs(returns) / (dollar_vol + 1e-8)
        
        for window in [5, 21]:
            amihud = np.full(n_rows, np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_amihud = amihud_daily[mask]
                
                if len(ticker_amihud) >= window:
                    if HAS_BOTTLENECK:
                        amihud[mask] = bn.move_mean(ticker_amihud, window, min_count=window//2)
                    else:
                        amihud[mask] = pd.Series(ticker_amihud).rolling(window, min_periods=window//2).mean().values
            
            df[f'amihud_{window}'] = amihud
        
        return df
    
    def compute_microstructure_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized microstructure computations."""
        logger.info("Computing microstructure features (vectorized)...")
        
        # Pre-compute arrays
        open_prices = df['open'].values
        close_prices = df['close'].values
        high_prices = df['high'].values if 'high' in df.columns else close_prices
        low_prices = df['low'].values if 'low' in df.columns else close_prices
        
        # Vectorized previous close
        prev_close = np.roll(close_prices, 1)
        # Set to NaN where ticker changes
        ticker_changes = df['ticker'] != df['ticker'].shift(1)
        prev_close[ticker_changes] = np.nan
        
        # Vectorized overnight and intraday returns
        df['overnight_ret'] = (open_prices - prev_close) / (prev_close + 1e-10)
        df['intraday_ret'] = (close_prices - open_prices) / (open_prices + 1e-10)
        
        # Vectorized high-low spread and close position
        df['hl_spread'] = (high_prices - low_prices) / (close_prices + 1e-10)
        df['close_position'] = (close_prices - low_prices) / (high_prices - low_prices + 1e-10)
        
        # Vectorized gap indicators
        df['gap_up'] = (open_prices > prev_close).astype(np.int8)
        df['gap_down'] = (open_prices < prev_close).astype(np.int8)
        
        # Rolling averages of microstructure features
        for feat in ['overnight_ret', 'intraday_ret', 'hl_spread']:
            feat_values = df[feat].values
            ma21 = np.full(len(df), np.nan)
            
            for ticker in self.tickers:
                mask = df['ticker'] == ticker
                ticker_feat = feat_values[mask]
                
                if len(ticker_feat) >= 21:
                    if HAS_BOTTLENECK:
                        ma21[mask] = bn.move_mean(ticker_feat, 21, min_count=10)
                    else:
                        ma21[mask] = pd.Series(ticker_feat).rolling(21, min_periods=10).mean().values
            
            df[f'{feat}_ma21'] = ma21
        
        return df
    
    def compute_cross_sectional_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized cross-sectional transformations."""
        logger.info("Computing cross-sectional features (vectorized)...")
        
        # Select features for cross-sectional transformation
        cs_features = [col for col in df.columns if any(
            col.startswith(prefix) for prefix in ['mom_', 'vol_', 'dvol_', 'amihud_']
        ) and '_cs_' not in col and '_sect_' not in col][:30]  # Limit to top 30
        
        # Get unique dates for vectorized operations
        dates = df['date'].unique()
        
        for feat in cs_features:
            if df[feat].notna().sum() > len(df) * 0.1:
                feat_values = df[feat].values
                zscore_values = np.full(len(df), np.nan)
                rank_values = np.full(len(df), np.nan)
                
                # Vectorized cross-sectional operations by date
                for date in dates:
                    date_mask = df['date'] == date
                    date_values = feat_values[date_mask]
                    
                    # Remove NaN for calculations
                    valid_mask = ~np.isnan(date_values)
                    if valid_mask.sum() > 1:
                        valid_values = date_values[valid_mask]
                        
                        # Z-score
                        mean = np.mean(valid_values)
                        std = np.std(valid_values)
                        if std > 1e-8:
                            zscore_date = np.full(len(date_values), np.nan)
                            zscore_date[valid_mask] = (valid_values - mean) / std
                            zscore_values[date_mask] = zscore_date
                        
                        # Rank (percentile)
                        rank_date = np.full(len(date_values), np.nan)
                        ranks = np.argsort(np.argsort(valid_values)) / (len(valid_values) - 1)
                        rank_date[valid_mask] = ranks
                        rank_values[date_mask] = rank_date
                
                df[f'{feat}_cs_zscore'] = zscore_values
                df[f'{feat}_cs_rank'] = rank_values
        
        # Sector neutralization (if available) - vectorized
        if 'sector' in df.columns:
            logger.info("Applying sector neutralization (vectorized)...")
            
            # Convert sector to codes for faster operations
            df['sector_code'] = df['sector'].astype('category').cat.codes
            
            neutralize_features = [col for col in cs_features 
                                  if ('mom_' in col or 'vol_' in col)][:10]
            
            for feat in neutralize_features:
                if df[feat].notna().sum() > len(df) * 0.1:
                    feat_values = df[feat].values
                    neutral_values = np.full(len(df), np.nan)
                    
                    # Vectorized sector neutralization by date
                    for date in dates:
                        date_mask = df['date'] == date
                        date_features = feat_values[date_mask]
                        date_sectors = df.loc[date_mask, 'sector_code'].values
                        
                        # Demean within each sector
                        for sector in np.unique(date_sectors[~np.isnan(date_features)]):
                            sector_mask = date_sectors == sector
                            sector_values = date_features[sector_mask]
                            valid_mask = ~np.isnan(sector_values)
                            
                            if valid_mask.sum() > 0:
                                sector_mean = np.nanmean(sector_values)
                                neutral_sector = np.full(len(sector_values), np.nan)
                                neutral_sector[valid_mask] = sector_values[valid_mask] - sector_mean
                                
                                # Map back to original positions
                                date_indices = np.where(date_mask)[0]
                                sector_indices = date_indices[sector_mask]
                                neutral_values[sector_indices] = neutral_sector
                    
                    df[f'{feat}_sect_neutral'] = neutral_values
            
            # Drop temporary column
            df = df.drop(columns=['sector_code'])
        
        return df
    
    def compute_calendar_features_vectorized(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized calendar features."""
        logger.info("Computing calendar features (vectorized)...")
        
        # Vectorized date operations
        dates = pd.to_datetime(df['date'])
        
        df['month'] = dates.dt.month.astype(np.int8)
        df['weekday'] = dates.dt.dayofweek.astype(np.int8)
        df['quarter'] = dates.dt.quarter.astype(np.int8)
        df['month_end'] = (dates.dt.day > 25).astype(np.int8)
        df['month_start'] = (dates.dt.day <= 5).astype(np.int8)
        
        # Options expiration (3rd Friday) - vectorized
        week_of_month = ((dates.dt.day - 1) // 7 + 1).astype(np.int8)
        df['options_week'] = ((week_of_month == 3) & (dates.dt.dayofweek == 4)).astype(np.int8)
        
        return df
    
    def select_and_clean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select final features and clean data."""
        logger.info("Selecting and cleaning features...")
        
        # Core columns
        id_cols = ['date', 'ticker']
        label_cols = [col for col in df.columns if col.startswith('fwdret_')]
        
        # Feature selection
        exclude_patterns = ['open', 'high', 'low', 'close', 'adj_close', 'volume',
                          'dividend', 'split_ratio', 'sector', 'sub_industry']
        
        feature_cols = []
        for col in df.columns:
            if col not in id_cols and col not in label_cols:
                if not any(pattern in col for pattern in exclude_patterns):
                    # Check data type first
                    if df[col].dtype in [np.float64, np.float32, np.int64, np.int32, np.int16, np.int8]:
                        # Check data quality
                        non_null_pct = df[col].notna().sum() / len(df)
                        if non_null_pct > 0.1:  # At least 10% non-null
                            # Check for infinite values (only for numeric types)
                            try:
                                if np.isinf(df[col].values).any():
                                    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                                    logger.warning(f"Replaced infinite values in {col}")
                            except:
                                pass  # Skip if any issue
                            feature_cols.append(col)
                    else:
                        # Skip non-numeric columns
                        logger.debug(f"Skipping non-numeric column: {col} (dtype: {df[col].dtype})")
        
        # Limit features if too many
        if len(feature_cols) > 200:
            # Prioritize certain patterns
            priority_patterns = ['_cs_zscore', '_cs_rank', 'mom_', 'vol_', 'amihud_']
            priority_features = []
            other_features = []
            
            for col in feature_cols:
                if any(p in col for p in priority_patterns):
                    priority_features.append(col)
                else:
                    other_features.append(col)
            
            feature_cols = priority_features[:150] + other_features[:50]
        
        logger.info(f"Selected {len(feature_cols)} features")
        
        # Create final dataframe
        final_cols = id_cols + label_cols + sorted(feature_cols)
        df_final = df[final_cols].copy()
        
        # Final cleaning - clip extreme values (only for numeric columns)
        for col in feature_cols:
            try:
                if df_final[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                    # Clip at 5 standard deviations
                    col_mean = df_final[col].mean()
                    col_std = df_final[col].std()
                    if col_std > 0 and not np.isnan(col_std):
                        lower = col_mean - 5 * col_std
                        upper = col_mean + 5 * col_std
                        df_final[col] = df_final[col].clip(lower, upper)
            except Exception as e:
                logger.debug(f"Could not clip {col}: {e}")
        
        return df_final
    
    def save_output(self, df: pd.DataFrame) -> None:
        """Save features and metadata."""
        output_path = self.output_dir / 'features.parquet'
        logger.info(f"Saving {len(df):,} rows to {output_path}")
        
        # Convert categorical back to string for saving
        if df['ticker'].dtype.name == 'category':
            df['ticker'] = df['ticker'].astype(str)
        
        df.to_parquet(output_path, index=False, compression='snappy')
        
        # Save metadata
        feature_cols = [col for col in df.columns 
                       if col not in ['date', 'ticker'] and not col.startswith('fwdret_')]
        
        metadata = {
            'generated_at': datetime.now().isoformat(),
            'n_rows': len(df),
            'n_tickers': df['ticker'].nunique(),
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'n_features': len(feature_cols),
            'features': feature_cols,
            'labels': [col for col in df.columns if col.startswith('fwdret_')]
        }
        
        import json
        metadata_path = self.output_dir / 'feature_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Features saved successfully!")
    
    def run(self) -> None:
        """Execute the optimized pipeline."""
        logger.info("="*60)
        logger.info("Starting Vectorized Feature Engineering Pipeline")
        logger.info("="*60)
        
        # Load data
        df = self.load_panel()
        
        # Generate features using vectorized operations
        df = self.compute_momentum_features_vectorized(df)
        df = self.compute_volatility_features_vectorized(df)
        df = self.compute_liquidity_features_vectorized(df)
        df = self.compute_microstructure_features_vectorized(df)
        df = self.compute_calendar_features_vectorized(df)
        df = self.compute_cross_sectional_features_vectorized(df)
        
        # Select and clean
        df = self.select_and_clean_features(df)
        
        # Save
        self.save_output(df)
        
        logger.info("="*60)
        logger.info("Feature Engineering Complete!")
        logger.info("="*60)


def main():
    """Main execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Vectorized Feature Engineering for S&P 500')
    parser.add_argument('--input-dir', type=str, default='sp500_curated',
                       help='Directory containing panel.parquet')
    parser.add_argument('--output-dir', type=str, default='sp500_features',
                       help='Output directory for features')
    
    args = parser.parse_args()
    
    # Check for optional dependencies
    try:
        import bottleneck
        logger.info("Bottleneck available for acceleration")
    except ImportError:
        logger.info("Install bottleneck for faster computations: pip install bottleneck")
    
    try:
        import numba
        logger.info("Numba available for JIT compilation")
    except ImportError:
        logger.info("Install numba for faster computations: pip install numba")
    
    # Run pipeline
    engineer = VectorizedFeatureEngineer(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir)
    )
    engineer.run()


if __name__ == '__main__':
    main()