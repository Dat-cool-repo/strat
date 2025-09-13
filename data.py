#!/usr/bin/env python3
"""
SP500 Data Curation Pipeline
Transforms raw OHLCV data into modeling-ready cross-sectional panel
Optimized with vectorized operations for performance
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load all input datasets"""
    print("Loading input data...")
    
    # Define data directory
    data_dir = Path('sp500_data')
    
    # Load main OHLCV data
    ohlcv = pd.read_csv(data_dir / 'ohlcv.csv')
    
    # Load corporate actions
    div_splits = pd.read_csv(data_dir / 'dividends_splits.csv')
    if 'date' in div_splits.columns:
        div_splits['date'] = pd.to_datetime(div_splits['date'])
    
    # Load constituents for sector info (optional)
    constituents_path = data_dir / 'sp500_constituents.csv'
    if constituents_path.exists():
        constituents = pd.read_csv(constituents_path)
    else:
        print("Warning: sp500_constituents.csv not found - no sector info will be added")
        constituents = pd.DataFrame(columns=['ticker'])
    
    # Load trading calendar
    calendar = pd.read_csv(data_dir / 'trading_calendar_xnys.csv')
    if 'date' in calendar.columns:
        calendar['date'] = pd.to_datetime(calendar['date'])
    
    print(f"OHLCV shape: {ohlcv.shape}")
    print(f"Div/Splits shape: {div_splits.shape}")
    print(f"Constituents shape: {constituents.shape}")
    
    return ohlcv, div_splits, constituents, calendar

def basic_qc(df):
    """Basic quality control - vectorized"""
    print("Applying basic quality control...")
    
    initial_rows = len(df)
    
    # Filter non-positive prices (vectorized)
    price_cols = ['open', 'high', 'low', 'close', 'adj_close']
    valid_prices = (df[price_cols] > 0).all(axis=1)
    df = df[valid_prices].copy()
    
    # Remove duplicate date-ticker combinations
    df = df.drop_duplicates(subset=['date', 'ticker'], keep='last')
    
    # Sort for proper time series operations
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
    
    print(f"QC: {initial_rows} → {len(df)} rows")
    return df

def compute_returns(df):
    """Compute log returns and forward returns - vectorized"""
    print("Computing returns...")
    
    # Sort to ensure proper groupby operations
    df = df.sort_values(['ticker', 'date']).copy()
    
    # Compute 1-day log returns (vectorized within groups)
    df['ret_1d'] = df.groupby('ticker')['adj_close'].transform(
        lambda x: np.log(x / x.shift(1))
    )
    
    # Compute forward returns (labels) - vectorized
    for horizon in [1, 5, 21]:
        df[f'fwdret_{horizon}d'] = df.groupby('ticker')['adj_close'].transform(
            lambda x: np.log(x.shift(-horizon) / x)
        )
    
    # Clip pathological returns (vectorized)
    return_cols = ['ret_1d'] + [f'fwdret_{h}d' for h in [1, 5, 21]]
    for col in return_cols:
        df[col] = np.clip(df[col], -0.5, 0.5)  # Clip at ±50%
    
    return df

def compute_volatility(df):
    """Compute rolling volatility - vectorized"""
    print("Computing volatility...")
    
    # 21-day rolling volatility (annualized) - vectorized
    df['vol_21d'] = df.groupby('ticker')['ret_1d'].transform(
        lambda x: x.rolling(window=21, min_periods=10).std() * np.sqrt(252)
    )
    
    return df

def compute_liquidity(df):
    """Compute liquidity metrics - vectorized"""
    print("Computing liquidity metrics...")
    
    # Dollar volume (vectorized)
    df['dollar_vol'] = df['close'] * df['volume']
    
    # 21-day median dollar volume (vectorized)
    df['dvol_21d_med'] = df.groupby('ticker')['dollar_vol'].transform(
        lambda x: x.rolling(window=21, min_periods=10).median()
    )
    
    return df

def add_corporate_actions(df, div_splits):
    """Add corporate actions data"""
    print("Adding corporate actions...")
    
    # Initialize corporate action columns
    df['dividend'] = 0.0
    df['split_ratio'] = 1.0
    df['div_yield_ex'] = 0.0
    df['div_ex_flag'] = False
    df['split_flag'] = False
    
    if len(div_splits) == 0:
        return df
    
    # Merge with corporate actions (left join to preserve all data)
    merge_cols = ['date', 'ticker']
    if not all(col in div_splits.columns for col in merge_cols):
        print("Warning: Cannot merge corporate actions - missing columns")
        return df
    
    # Prepare div_splits data
    actions = div_splits.copy()
    
    # Map dividend info
    if 'dividend' in actions.columns:
        div_data = actions[actions['dividend'].notna() & (actions['dividend'] > 0)]
        if len(div_data) > 0:
            df = df.merge(
                div_data[['date', 'ticker', 'dividend']].rename(columns={'dividend': 'dividend_amt'}),
                on=['date', 'ticker'], how='left'
            )
            df['dividend'] = df['dividend_amt'].fillna(0.0)
            df['div_ex_flag'] = df['dividend'] > 0
            df = df.drop('dividend_amt', axis=1)
    
    # Map split info
    if 'split_ratio' in actions.columns:
        split_data = actions[actions['split_ratio'].notna() & (actions['split_ratio'] != 1.0)]
        if len(split_data) > 0:
            df = df.merge(
                split_data[['date', 'ticker', 'split_ratio']].rename(columns={'split_ratio': 'split_amt'}),
                on=['date', 'ticker'], how='left'
            )
            df['split_ratio'] = df['split_amt'].fillna(1.0)
            df['split_flag'] = df['split_ratio'] != 1.0
            df = df.drop('split_amt', axis=1)
    
    # Compute dividend yield on ex-date (vectorized)
    df['div_yield_ex'] = np.where(
        df['div_ex_flag'] & (df['close'] > 0),
        df['dividend'] / df['close'],
        0.0
    )
    
    return df

def add_sector_info(df, constituents):
    """Add sector/industry information"""
    print("Adding sector information...")
    
    if len(constituents) == 0:
        print("No constituents data available")
        return df
    
    # Check what sector columns are available (with exact column names from your file)
    sector_cols = []
    column_mapping = {
        'GICS Sector': 'gics_sector',
        'GICS Sub-Industry': 'gics_sub_industry',
        'Security': 'security_name',
        'Headquarters Location': 'headquarters',
        'Founded': 'founded'
    }
    
    # Map columns and rename them
    available_cols = ['ticker']  # ticker column (lowercase in merge)
    for orig_col, new_col in column_mapping.items():
        if orig_col in constituents.columns:
            sector_cols.append(orig_col)
            available_cols.append(orig_col)
    
    if not sector_cols:
        print("No sector information found in constituents")
        return df
    
    # Prepare sector data with proper column names
    sector_data = constituents[available_cols].copy()
    
    # Rename columns to standard names
    rename_dict = {col: column_mapping[col] for col in sector_cols if col in column_mapping}
    sector_data = sector_data.rename(columns=rename_dict)
    
    # Merge sector info
    df = df.merge(sector_data, on='ticker', how='left')
    
    print(f"Added sector columns: {list(rename_dict.values())}")
    return df

def create_universe_summary(df):
    """Create universe coverage and liquidity summary"""
    print("Creating universe summary...")
    
    universe = df.groupby('ticker').agg({
        'date': ['count', 'min', 'max'],
        'dvol_21d_med': 'median',
        'close': 'last'
    }).round(2)
    
    # Flatten column names
    universe.columns = ['_'.join(col).strip() for col in universe.columns.values]
    universe = universe.rename(columns={
        'date_count': 'obs_count',
        'date_min': 'first_date', 
        'date_max': 'last_date',
        'dvol_21d_med_median': 'median_liquidity',
        'close_last': 'last_price'
    })
    
    universe = universe.reset_index()
    universe = universe.sort_values('median_liquidity', ascending=False)
    
    return universe

def main():
    """Main curation pipeline"""
    print("=" * 50)
    print("SP500 DATA CURATION PIPELINE")
    print("=" * 50)
    
    # Create output directory
    output_dir = Path('sp500_curated')
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    ohlcv, div_splits, constituents, calendar = load_data()
    
    # Ensure date columns are datetime
    ohlcv['date'] = pd.to_datetime(ohlcv['date'])
    
    # Start with basic QC
    df = basic_qc(ohlcv)
    
    # Compute returns (log returns + forward returns)
    df = compute_returns(df)
    
    # Compute volatility 
    df = compute_volatility(df)
    
    # Compute liquidity metrics
    df = compute_liquidity(df)
    
    # Add corporate actions
    df = add_corporate_actions(df, div_splits)
    
    # Add sector information
    df = add_sector_info(df, constituents)
    
    # Final cleanup - remove rows with missing critical data
    critical_cols = ['ret_1d', 'vol_21d', 'dvol_21d_med']
    df = df.dropna(subset=critical_cols)
    
    # Sort final output
    df = df.sort_values(['date', 'ticker']).reset_index(drop=True)
    
    print(f"\nFinal panel shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Tickers: {df['ticker'].nunique()}")
    
    # Save main panel
    panel_path = output_dir / 'panel.parquet'
    df.to_parquet(panel_path, index=False)
    print(f"Saved: {panel_path}")
    
    # Create and save universe summary
    universe = create_universe_summary(df)
    universe_path = output_dir / 'universe.csv'
    universe.to_csv(universe_path, index=False)
    print(f"Saved: {universe_path}")
    
    # Print sample of final data
    print("\nSample of curated data:")
    display_cols = ['date', 'ticker', 'close', 'ret_1d', 'fwdret_1d', 
                   'vol_21d', 'dvol_21d_med', 'div_ex_flag', 'split_flag']
    available_cols = [col for col in display_cols if col in df.columns]
    print(df[available_cols].head(10).to_string())
    
    print("\n" + "=" * 50)
    print("CURATION COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    main()