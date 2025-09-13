#!/usr/bin/env python3
"""
Fixed version of the strategy that properly handles signal generation
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleWorkingStrategy:
    """Simplified strategy that actually works"""
    
    def __init__(self):
        self.positions = {}
        self.results = []
        
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """Generate simple but effective signals"""
        df = df.copy()
        
        # Simple momentum (5-day return)
        momentum = df.groupby('ticker')['ret_1d'].transform(
            lambda x: x.rolling(5, min_periods=3).mean()
        ).fillna(0)
        
        # Simple reversal (1-day return inverted)
        reversal = -df['ret_1d'].fillna(0)
        
        # Combine signals
        combined = 0.7 * momentum + 0.3 * reversal
        
        # Normalize
        if combined.std() > 0:
            combined = (combined - combined.mean()) / combined.std()
        
        return combined
    
    def run_backtest(self, data_path: str, start_date: str = '2015-01-01', end_date: str = '2024-12-31'):
        """Run backtest with fixed logic"""
        
        logger.info("Loading data...")
        df = pd.read_parquet(data_path)
        
        # Convert dates
        df['date'] = pd.to_datetime(df['date'])
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        # Filter data
        df = df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        df = df.sort_values(['date', 'ticker'])
        
        logger.info(f"Data shape: {df.shape}")
        logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
        
        unique_dates = sorted(df['date'].unique())
        portfolio_value = 1000000
        
        for i in range(len(unique_dates) - 1):
            current_date = unique_dates[i]
            next_date = unique_dates[i + 1]
            
            daily_data = df[df['date'] == current_date].copy()
            
            if len(daily_data) < 30:
                continue
            
            # Generate signals
            signals = self.generate_signals(daily_data)
            
            # Rebalance weekly
            if i % 5 == 0:
                # Rank signals
                signal_ranks = signals.rank(pct=True)
                
                # Create positions (convert to float first to avoid dtype warning)
                self.positions = {}
                for idx, (ticker, rank) in enumerate(zip(daily_data['ticker'], signal_ranks)):
                    if rank > 0.8:  # Top 20%
                        self.positions[ticker] = 0.02  # 2% position
                    elif rank < 0.2:  # Bottom 20%
                        self.positions[ticker] = -0.02  # -2% position
                
                n_long = sum(1 for v in self.positions.values() if v > 0)
                n_short = sum(1 for v in self.positions.values() if v < 0)
                
                if i % 20 == 0:  # Log periodically
                    logger.info(f"Date {current_date}: {n_long} long, {n_short} short positions")
            
            # Calculate P&L
            if self.positions:
                next_day_data = df[df['date'] == next_date]
                
                gross_pnl = 0
                for ticker, position in self.positions.items():
                    ticker_return = next_day_data[next_day_data['ticker'] == ticker]['ret_1d'].values
                    if len(ticker_return) > 0:
                        gross_pnl += position * ticker_return[0]
                
                # Transaction costs on rebalance days
                transaction_cost = 0.001 if i % 5 == 0 else 0
                net_pnl = gross_pnl - transaction_cost
                
                portfolio_value *= (1 + net_pnl)
                
                self.results.append({
                    'date': next_date,
                    'pnl': net_pnl,
                    'gross_pnl': gross_pnl,
                    'portfolio_value': portfolio_value,
                    'n_long': sum(1 for v in self.positions.values() if v > 0),
                    'n_short': sum(1 for v in self.positions.values() if v < 0)
                })
        
        # Convert to DataFrame
        results_df = pd.DataFrame(self.results)
        
        if len(results_df) > 0:
            # Calculate metrics
            results_df['cumulative_return'] = (1 + results_df['pnl']).cumprod() - 1
            
            total_return = results_df['cumulative_return'].iloc[-1]
            annual_return = results_df['pnl'].mean() * 252
            volatility = results_df['pnl'].std() * np.sqrt(252)
            sharpe = annual_return / volatility if volatility > 0 else 0
            
            # Calculate max drawdown
            cum_returns = (1 + results_df['pnl']).cumprod()
            running_max = cum_returns.expanding().max()
            drawdown = (cum_returns - running_max) / running_max
            max_drawdown = drawdown.min()
            
            logger.info("\n" + "="*60)
            logger.info("BACKTEST RESULTS")
            logger.info("="*60)
            logger.info(f"Total Return: {total_return*100:.2f}%")
            logger.info(f"Annual Return: {annual_return*100:.2f}%")
            logger.info(f"Volatility: {volatility*100:.2f}%")
            logger.info(f"Sharpe Ratio: {sharpe:.2f}")
            logger.info(f"Max Drawdown: {max_drawdown*100:.2f}%")
            logger.info(f"Avg Long Positions: {results_df['n_long'].mean():.0f}")
            logger.info(f"Avg Short Positions: {results_df['n_short'].mean():.0f}")
            logger.info(f"Total Trading Days: {len(results_df)}")
            
            # Save results
            results_df.to_csv('fixed_strategy_results.csv', index=False)
            logger.info("\nResults saved to fixed_strategy_results.csv")
            
            # Plot performance
            self.plot_performance(results_df)
        
        return results_df
    
    def plot_performance(self, results_df: pd.DataFrame):
        """Create a simple performance plot"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # Cumulative returns
            axes[0].plot(results_df['date'], results_df['cumulative_return'] * 100)
            axes[0].set_title('Cumulative Returns')
            axes[0].set_ylabel('Return (%)')
            axes[0].grid(True, alpha=0.3)
            
            # Portfolio value
            axes[1].plot(results_df['date'], results_df['portfolio_value'] / 1000000)
            axes[1].set_title('Portfolio Value')
            axes[1].set_xlabel('Date')
            axes[1].set_ylabel('Value ($M)')
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('fixed_strategy_performance.png', dpi=100)
            logger.info("Performance plot saved to fixed_strategy_performance.png")
            plt.close()
            
        except ImportError:
            logger.warning("Matplotlib not available, skipping plot")

def main():
    """Run the fixed strategy"""
    strategy = SimpleWorkingStrategy()
    
    # Use actual date range from your data
    results = strategy.run_backtest(
        'alpha_output/features_enhanced.parquet',
        start_date='2015-01-01',  # Start from where your data begins
        end_date='2024-12-31'
    )
    
    if len(results) > 0 and results['pnl'].sum() != 0:
        logger.info("\n✅ SUCCESS: Strategy is now generating trades and P&L!")
    else:
        logger.error("\n❌ Still not working - check data file")

if __name__ == '__main__':
    main()