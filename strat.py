#!/usr/bin/env python3
"""
Adaptive Alpha Trading System
Complete implementation of weak-signal trading strategy with regime detection,
portfolio optimization, and execution management.
"""
import time

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import json

# Scientific computing
from scipy.stats import spearmanr, norm
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

# Machine learning
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import RobustScaler
from sklearn.covariance import LedoitWolf
from hmmlearn import hmm

# Utilities
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ============================================================================
# CONFIGURATION AND DATA STRUCTURES
# ============================================================================

@dataclass
class TradingConfig:
    """System configuration parameters"""
    # Signal parameters
    momentum_window: int = 252
    reversal_window: int = 5
    value_metric: str = 'pb_ratio'
    
    # Risk parameters
    target_volatility: float = 0.10  # 10% annual
    max_position_size: float = 0.02  # 2% max per position
    stop_loss: float = -0.05  # -5% stop loss
    max_leverage: float = 1.5
    transaction_cost_per_weight: float = 0.0005  # try 5 bps per 100% weight turnover

    # Execution parameters
    max_participation_rate: float = 0.15  # 15% of volume
    min_participation_rate: float = 0.03
    impact_coefficient: float = 0.001
    
    # Regime detection
    n_regimes: int = 3
    regime_lookback: int = 252
    
    # Portfolio constraints
    max_gross_exposure: float = 2.0  # 200%
    max_net_exposure: float = 0.5  # ±50%
    sector_limit: float = 0.2  # ±20% vs benchmark


@dataclass
class SignalMetrics:
    """Metrics for each signal"""
    ic: float
    ic_sharpe: float
    decay_days: int
    capacity: str  # 'low', 'medium', 'high'


# ============================================================================
# SIGNAL GENERATION
# ============================================================================

class SignalGenerator:
    """Generate base trading signals"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.signal_metrics = {
            'momentum': SignalMetrics(0.040, 0.43, 21, 'high'),
            'reversal': SignalMetrics(0.020, 0.25, 3, 'medium'),
            'value': SignalMetrics(0.030, 0.35, 60, 'high'),
            'low_vol': SignalMetrics(0.025, 0.40, 30, 'medium')
        }
    
    def generate_momentum_signal(self, df):
        df = df.sort_values(['ticker','date']).copy()

        # pick a price column
        if 'close' not in df.columns:
            if 'adj_close' in df.columns:
                df['close'] = df['adj_close']
            else:
                raise KeyError("Missing 'close' (or 'adj_close') for momentum.")

        # 12–1-ish momentum (you can swap for your exact spec)
        ret1 = df.groupby('ticker')['close'].pct_change()
        roll_252 = (1 + ret1).groupby(df['ticker']).rolling(252, min_periods=200)\
            .apply(np.prod, raw=True).reset_index(level=0, drop=True) - 1
        roll_21  = (1 + ret1).groupby(df['ticker']).rolling(21,  min_periods=21)\
            .apply(np.prod, raw=True).reset_index(level=0, drop=True) - 1
        df['momentum'] = roll_252 - roll_21  # <-- assign to a named column

        # cross-sectional z-score per day
        momentum_z = df.groupby('date')['momentum'].transform(  # <-- reference by name
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9)
        )
        return momentum_z

    
    def generate_reversal_signal(self, df: pd.DataFrame) -> pd.Series:
        df = df.sort_values(['ticker','date']).copy()
        df['reversal'] = -df.groupby('ticker')['ret_1d'].transform(
            lambda x: x.rolling(5, min_periods=3).sum()
        )

        reversal_z = df.groupby('date')['reversal'].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9)
        ).clip(-3, 3)

        return reversal_z

    
    def generate_value_signal(self, df: pd.DataFrame) -> pd.Series:
        """Value signal from fundamentals"""
        if self.config.value_metric not in df.columns:
            return pd.Series(0, index=df.index)

        val_raw = 1 / (
            df[self.config.value_metric].fillna(df[self.config.value_metric].median()) + 1
        )
        df = df.copy()
        df['value_raw'] = val_raw

        value_sector = df.groupby(['date','sector'])['value_raw'].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9) if len(s) > 1 else 0.0
        ).clip(-3, 3)

        return value_sector

    
    def generate_low_vol_signal(self, df: pd.DataFrame) -> pd.Series:
        """Low volatility anomaly"""
        df = df.sort_values(['ticker','date']).copy()
        df['vol_21_calc'] = df.groupby('ticker')['ret_1d'].transform(
            lambda x: x.rolling(21, min_periods=15).std()
        )

        low_vol = df.groupby('date')['vol_21_calc'].transform(
            lambda s: -((s - s.mean()) / (s.std(ddof=0) + 1e-9))
        ).clip(-3, 3)

        return low_vol

    
    def generate_all_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate all signals"""
        signals = pd.DataFrame(index=df.index)
        
        signals['momentum'] = self.generate_momentum_signal(df)
        signals['reversal'] = self.generate_reversal_signal(df)
        signals['value'] = self.generate_value_signal(df)
        signals['low_vol'] = self.generate_low_vol_signal(df)
        
        # Add interaction features
        signals['value_momentum'] = signals['value'] * signals['momentum']
        
        return signals


# ============================================================================
# REGIME DETECTION
# ============================================================================

class RegimeDetector:
    """Hidden Markov Model for market regime detection"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.model = None
        self.regime_weights = {
            0: {'momentum': 0.6, 'reversal': 0.1, 'value': 0.3, 'low_vol': 0.0},  # Trending
            1: {'momentum': 0.2, 'reversal': 0.6, 'value': 0.2, 'low_vol': 0.0},  # Mean-reverting
            2: {'momentum': 0.1, 'reversal': 0.3, 'value': 0.4, 'low_vol': 0.2}   # Crisis
        }
    
    def fit(self, returns: pd.Series, volumes: pd.Series):
        """Fit HMM to market data"""
        # Prepare features for regime detection
        features = pd.DataFrame()
        features['returns'] = returns
        features['volatility'] = returns.rolling(21).std()
        features['volume'] = volumes / volumes.rolling(21).mean()
        features['autocorr'] = returns.rolling(21).apply(lambda x: x.autocorr(lag=1))
        
        # Remove NaN
        features = features.dropna()
        
        # Fit HMM
        self.model = hmm.GaussianHMM(
            n_components=self.config.n_regimes,
            covariance_type="full",
            n_iter=100,
            random_state=42
        )
        
        self.model.fit(features.values)
        
        return self
    
    def predict_regime(self, returns: pd.Series, volumes: pd.Series) -> int:
        """Predict current market regime"""
        if self.model is None:
            return 0  # Default to trending
        
        # Prepare features
        features = pd.DataFrame()
        features['returns'] = returns.tail(21).mean()
        features['volatility'] = returns.tail(21).std()
        features['volume'] = volumes.tail(21).mean() / volumes.tail(63).mean()
        features['autocorr'] = returns.tail(21).autocorr(lag=1)
        
        # Predict
        regime = self.model.predict(features.values.reshape(1, -1))[0]
        
        return regime
    
    def get_regime_weights(self, regime: int) -> Dict[str, float]:
        """Get signal weights for given regime"""
        return self.regime_weights[regime]


# ============================================================================
# PORTFOLIO OPTIMIZATION
# ============================================================================

class PortfolioOptimizer:
    """Hierarchical Risk Parity with Bayesian position sizing"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.prior_mean = 0.0
        self.prior_precision = 1.0
        
    def hierarchical_risk_parity(self, returns: pd.DataFrame) -> pd.Series:
        """Implement HRP allocation"""
        # Calculate correlation matrix
        corr_matrix = returns.corr()
        
        # Convert correlation to distance
        dist_matrix = np.sqrt(0.5 * (1 - corr_matrix))
        
        # Hierarchical clustering
        dist_condensed = squareform(dist_matrix)
        link = linkage(dist_condensed, method='single')
        
        # Form clusters
        clusters = fcluster(link, 4, criterion='maxclust')
        
        # Allocate risk equally across clusters
        n_clusters = len(np.unique(clusters))
        weights = pd.Series(index=returns.columns, dtype=float)
        
        for cluster_id in np.unique(clusters):
            cluster_assets = returns.columns[clusters == cluster_id]
            cluster_weight = 1.0 / n_clusters
            
            # Within cluster, use inverse volatility
            cluster_returns = returns[cluster_assets]
            inv_vol = 1 / cluster_returns.std()
            normalized_inv_vol = inv_vol / inv_vol.sum()
            
            for asset in cluster_assets:
                weights[asset] = cluster_weight * normalized_inv_vol[asset]
        
        return weights
    
    def bayesian_position_sizing(self, signal_returns: pd.Series) -> Tuple[float, float]:
        """Bayesian update of signal strength"""
        if len(signal_returns) < 20:
            return self.prior_mean, 1.0 / self.prior_precision
        
        # Calculate sample statistics
        n = len(signal_returns)
        sample_mean = signal_returns.mean()
        sample_var = signal_returns.var()
        sample_precision = n / sample_var if sample_var > 0 else 1.0
        
        # Bayesian update
        post_precision = self.prior_precision + sample_precision
        post_mean = (self.prior_precision * self.prior_mean + 
                    sample_precision * sample_mean) / post_precision
        
        # Update priors for next iteration
        self.prior_mean = post_mean
        self.prior_precision = post_precision
        
        return post_mean, 1.0 / post_precision
    
    def kelly_criterion(self, expected_return: float, variance: float, 
                       confidence: float = 1.0) -> float:
        """Modified Kelly criterion with safety factor"""
        if variance <= 0:
            return 0.0
        
        # Standard Kelly
        kelly = expected_return / variance
        
        # Adjust for confidence
        kelly *= confidence
        
        # Safety factor (quarter Kelly)
        kelly *= 0.25
        
        # Cap at max position size
        return min(kelly, self.config.max_position_size)
    
    def optimize_portfolio(self, signals: pd.DataFrame, 
                          expected_returns: pd.Series,
                          covariance: pd.DataFrame) -> pd.Series:
        """Full portfolio optimization"""
        # Get HRP weights as baseline
        hrp_weights = self.hierarchical_risk_parity(signals)
        
        # Adjust for signal strength using Bayesian sizing
        adjusted_weights = pd.Series(index=signals.columns, dtype=float)
        
        for signal in signals.columns:
            # Get Bayesian estimates
            exp_ret, variance = self.bayesian_position_sizing(signals[signal])
            
            # Calculate Kelly fraction
            kelly_weight = self.kelly_criterion(exp_ret, variance)
            
            # Combine with HRP weight
            adjusted_weights[signal] = hrp_weights[signal] * kelly_weight
        
        # Normalize to target volatility
        portfolio_vol = np.sqrt(adjusted_weights @ covariance @ adjusted_weights)
        if portfolio_vol > 0:
            vol_scalar = self.config.target_volatility / portfolio_vol
            adjusted_weights *= vol_scalar
        
        # Apply position limits
        adjusted_weights = adjusted_weights.clip(
            -self.config.max_position_size, 
            self.config.max_position_size
        )
        
        return adjusted_weights


# ============================================================================
# EXECUTION OPTIMIZATION
# ============================================================================

class ExecutionOptimizer:
    """Smart order routing and execution algorithms"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.volume_predictor = self._initialize_kalman()
    
    def _initialize_kalman(self):
        """Initialize Kalman filter for volume prediction"""
        return {
            'state': np.array([0.0, 0.0]),  # [volume_rate, trend]
            'covariance': np.eye(2) * 0.1,
            'process_noise': np.eye(2) * 0.01,
            'observation_noise': 0.1
        }
    
    def almgren_chriss_trajectory(self, total_shares: float, 
                                  time_horizon: int,
                                  volatility: float,
                                  urgency: float = 1.0) -> np.ndarray:
        """Optimal execution trajectory using Almgren-Chriss model"""
        # Model parameters
        eta = self.config.impact_coefficient  # Temporary impact
        gamma = eta / 10  # Permanent impact
        sigma = volatility
        
        # Risk aversion parameter (higher = more risk averse)
        lambda_risk = 1e-6 * urgency
        
        # Optimal trading rate parameter
        kappa = np.sqrt(lambda_risk * sigma**2 / eta)
        
        # Time points
        t = np.linspace(0, time_horizon, time_horizon)
        
        # Optimal trajectory
        remaining = total_shares * np.sinh(kappa * (time_horizon - t)) / np.sinh(kappa * time_horizon)
        trades = np.diff(np.concatenate([[total_shares], remaining]))
        
        return trades
    
    def predict_volume(self, observed_volume: float) -> float:
        """Predict next period volume using Kalman filter"""
        kf = self.volume_predictor
        
        # Prediction step
        F = np.array([[1, 1], [0, 1]])  # State transition
        kf['state'] = F @ kf['state']
        kf['covariance'] = F @ kf['covariance'] @ F.T + kf['process_noise']
        
        # Update step
        H = np.array([1, 0])  # Observation matrix
        innovation = observed_volume - H @ kf['state']
        S = kf['observation_noise'] + H @ kf['covariance'] @ H.T
        K = kf['covariance'] @ H.T / S  # Kalman gain
        
        kf['state'] += K * innovation
        kf['covariance'] -= np.outer(K, K) * S
        
        # Return predicted volume
        return kf['state'][0]
    
    def adaptive_participation_rate(self, predicted_volume: float,
                                   remaining_shares: float,
                                   time_remaining: int,
                                   market_conditions: str = 'normal') -> float:
        """Calculate adaptive participation rate"""
        # Base participation rate
        base_rate = 0.10
        
        # Urgency factor
        urgency = remaining_shares / (predicted_volume * time_remaining + 1)
        
        # Adjust for urgency
        if urgency > 5:
            participation = min(self.config.max_participation_rate, base_rate * 2)
        elif urgency < 0.5:
            participation = max(self.config.min_participation_rate, base_rate / 2)
        else:
            participation = base_rate
        
        # Adjust for market conditions
        condition_multipliers = {
            'trending': 1.2,
            'normal': 1.0,
            'volatile': 0.7,
            'crisis': 0.5
        }
        participation *= condition_multipliers.get(market_conditions, 1.0)
        
        return min(participation, self.config.max_participation_rate)
    
    def calculate_transaction_costs(self, trade_size: float,
                                   avg_daily_volume: float,
                                   volatility: float,
                                   spread: float = 0.0005) -> float:
        """Estimate transaction costs"""
        # Spread cost
        spread_cost = spread / 2
        
        # Market impact (square root model)
        participation = trade_size / avg_daily_volume
        impact_cost = self.config.impact_coefficient * np.sqrt(participation)
        
        # Timing risk
        execution_time = trade_size / (avg_daily_volume * 0.1)  # Assuming 10% participation
        timing_cost = 0.5 * volatility * np.sqrt(execution_time / 252)
        
        # Total cost
        total_cost = spread_cost + impact_cost + timing_cost
        
        return total_cost


# ============================================================================
# RISK MANAGEMENT
# ============================================================================

class RiskManager:
    """Comprehensive risk management system"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.risk_metrics = {}
        self.drawdown_peak = 0
        self.current_drawdown = 0
    
    def calculate_portfolio_risk(self, positions: pd.DataFrame,
                                returns: pd.DataFrame) -> Dict:
        """Calculate comprehensive risk metrics"""
        # Portfolio returns
        portfolio_returns = (positions.shift(1) * returns).sum(axis=1)
        
        # Volatility
        volatility = portfolio_returns.std() * np.sqrt(252)
        
        # VaR (95% confidence)
        var_95 = np.percentile(portfolio_returns, 5)
        
        # CVaR (Expected Shortfall)
        cvar_95 = portfolio_returns[portfolio_returns <= var_95].mean()
        
        # Maximum drawdown
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Correlation risk
        correlation_matrix = returns.corr()
        avg_correlation = correlation_matrix.values[np.triu_indices_from(
            correlation_matrix.values, k=1)].mean()
        
        self.risk_metrics = {
            'volatility': volatility,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'max_drawdown': max_drawdown,
            'avg_correlation': avg_correlation,
            'sharpe_ratio': portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(252)
        }
        
        return self.risk_metrics
    
    def check_risk_limits(self, positions: pd.DataFrame) -> Dict[str, bool]:
        """Check if positions violate risk limits"""
        violations = {}
        
        # Position concentration
        max_position = positions.abs().max().max()
        violations['position_limit'] = max_position > self.config.max_position_size
        
        # Gross exposure
        gross_exposure = positions.abs().sum().sum()
        violations['gross_exposure'] = gross_exposure > self.config.max_gross_exposure
        
        # Net exposure
        net_exposure = positions.sum().sum()
        violations['net_exposure'] = abs(net_exposure) > self.config.max_net_exposure
        
        # Leverage
        leverage = positions.abs().sum().sum()
        violations['leverage'] = leverage > self.config.max_leverage
        
        return violations
    
    def apply_stop_losses(self, positions: pd.DataFrame,
                         entry_prices: pd.DataFrame,
                         current_prices: pd.DataFrame) -> pd.DataFrame:
        """Apply stop loss rules"""
        # Calculate P&L
        pnl = (current_prices - entry_prices) / entry_prices
        
        # Apply stop loss
        stop_mask = pnl < self.config.stop_loss
        positions[stop_mask] = 0
        
        return positions
    
    def dynamic_position_scaling(self, base_positions: pd.DataFrame,
                                realized_vol: float) -> pd.DataFrame:
        """Scale positions based on realized volatility"""
        # Calculate scaling factor
        vol_scalar = self.config.target_volatility / realized_vol
        vol_scalar = np.clip(vol_scalar, 0.5, 1.5)  # Limit scaling
        
        # Scale positions
        scaled_positions = base_positions * vol_scalar
        
        return scaled_positions
    
    def update_drawdown(self, portfolio_value: float) -> str:
        """Update drawdown and return action if needed"""
        # Update peak
        if portfolio_value > self.drawdown_peak:
            self.drawdown_peak = portfolio_value
        
        # Calculate current drawdown
        self.current_drawdown = (portfolio_value - self.drawdown_peak) / self.drawdown_peak
        
        # Determine action
        if self.current_drawdown < -0.15:
            return "STOP"  # Full stop
        elif self.current_drawdown < -0.12:
            return "CASH_30"  # Move to 30% cash
        elif self.current_drawdown < -0.08:
            return "REDUCE_50"  # Reduce size 50%
        elif self.current_drawdown < -0.05:
            return "REDUCE_30"  # Reduce size 30%
        else:
            return "NORMAL"


# ============================================================================
# MAIN TRADING SYSTEM
# ============================================================================

class AdaptiveAlphaTradingSystem:
    """Main trading system orchestrator"""
    
    def __init__(self, config: TradingConfig = None):
        self.config = config or TradingConfig()
        
        # Initialize components
        self.signal_generator = SignalGenerator(self.config)
        self.regime_detector = RegimeDetector(self.config)
        self.portfolio_optimizer = PortfolioOptimizer(self.config)
        self.execution_optimizer = ExecutionOptimizer(self.config)
        self.risk_manager = RiskManager(self.config)
        
        # State tracking
        self.current_positions = pd.DataFrame()
        self.trade_history = []
        self.performance_metrics = {}
    
    def initialize(self, historical_data: pd.DataFrame):
        """Initialize system with historical data"""
        logger.info("Initializing trading system...")
        
        # Fit regime detector
        market_returns = historical_data.groupby('date')['ret_1d'].mean()
        market_volume = historical_data.groupby('date')['volume'].sum()
        self.regime_detector.fit(market_returns, market_volume)
        
        logger.info("System initialized successfully")
    
    def generate_signals(self, market_data: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals"""
        # Generate base signals
        signals = self.signal_generator.generate_all_signals(market_data)
        
        # Detect current regime
        market_returns = market_data.groupby('date')['ret_1d'].mean()
        market_volume = market_data.groupby('date')['volume'].sum()
        current_regime = self.regime_detector.predict_regime(market_returns, market_volume)
        
        # Get regime weights
        regime_weights = self.regime_detector.get_regime_weights(current_regime)
        
        # Combine signals with regime weights
        combined_signal = pd.Series(0, index=market_data.index)
        for signal_name, weight in regime_weights.items():
            if signal_name in signals.columns:
                combined_signal += weight * signals[signal_name]
        
        return combined_signal
    
    def optimize_portfolio(self, signals: pd.Series,
                          market_data: pd.DataFrame) -> pd.DataFrame:
        """Optimize portfolio allocation"""
        # Reshape signals for portfolio optimizer
        signal_df = signals.unstack(level='ticker')
        
        # Calculate expected returns and covariance
        returns = market_data.pivot(index='date', columns='ticker', values='ret_1d')
        expected_returns = returns.mean()
        
        # Use Ledoit-Wolf shrinkage for covariance estimation
        lw = LedoitWolf()
        covariance = pd.DataFrame(
            lw.fit(returns.fillna(0)).covariance_,
            index=returns.columns,
            columns=returns.columns
        )
        
        # Optimize
        weights = self.portfolio_optimizer.optimize_portfolio(
            signal_df, expected_returns, covariance
        )
        
        return weights
    
    def execute_trades(self, target_positions: pd.DataFrame,
                      current_positions: pd.DataFrame,
                      market_data: pd.DataFrame) -> List[Dict]:
        """Execute trades with smart routing"""
        trades = []
        
        # Calculate required trades
        position_diff = target_positions - current_positions
        
        for ticker in position_diff.index:
            if abs(position_diff[ticker]) < 0.001:  # Skip tiny trades
                continue
            
            # Get market data for ticker
            ticker_data = market_data[market_data['ticker'] == ticker].iloc[-1]
            
            # Calculate execution trajectory
            trade_size = abs(position_diff[ticker])
            volatility = ticker_data.get('vol_21', 0.02)
            avg_volume = ticker_data.get('volume_ma_21', 1e6)
            
            # Determine urgency based on signal decay
            signal_name = 'momentum'  # Default
            urgency = 1.0 / self.signal_generator.signal_metrics[signal_name].decay_days
            
            # Get optimal trajectory
            trajectory = self.execution_optimizer.almgren_chriss_trajectory(
                trade_size, 10, volatility, urgency
            )
            
            # Estimate costs
            est_cost = self.execution_optimizer.calculate_transaction_costs(
                trade_size, avg_volume, volatility
            )
            
            trades.append({
                'ticker': ticker,
                'size': position_diff[ticker],
                'trajectory': trajectory,
                'estimated_cost': est_cost,
                'timestamp': datetime.now()
            })
        
        self.trade_history.extend(trades)
        return trades
    
    def update_risk_management(self, positions: pd.DataFrame,
                               market_data: pd.DataFrame) -> pd.DataFrame:
        """Apply risk management rules"""
        # Calculate risk metrics
        returns = market_data.pivot(index='date', columns='ticker', values='ret_1d')
        risk_metrics = self.risk_manager.calculate_portfolio_risk(positions, returns)
        
        # Check risk limits
        violations = self.risk_manager.check_risk_limits(positions)
        
        # Apply dynamic scaling if needed
        if risk_metrics['volatility'] > self.config.target_volatility * 1.2:
            positions = self.risk_manager.dynamic_position_scaling(
                positions, risk_metrics['volatility']
            )
        
        # Check drawdown
        portfolio_value = (positions * market_data.pivot(
            index='date', columns='ticker', values='close'
        ).iloc[-1]).sum()
        
        action = self.risk_manager.update_drawdown(portfolio_value)
        
        if action == "STOP":
            logger.warning("EMERGENCY STOP: Drawdown limit reached")
            positions *= 0
        elif action == "CASH_30":
            logger.warning("Moving to 30% cash due to drawdown")
            positions *= 0.3
        elif action == "REDUCE_50":
            logger.warning("Reducing positions by 50% due to drawdown")
            positions *= 0.5
        elif action == "REDUCE_30":
            logger.warning("Reducing positions by 30% due to drawdown")
            positions *= 0.7
        
        return positions
    
    def run_backtest(self, market_data: pd.DataFrame,
                 start_date: str,
                 end_date: str) -> pd.DataFrame:
        """Run backtest with FULL SYSTEM - Bayes, Markov, risk management (fast path)"""
        logger.info(f"Running backtest from {start_date} to {end_date}")

        # Normalize dates
        market_data['date'] = pd.to_datetime(market_data['date'])
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

        # Slice the backtest window once
        test_data = market_data[
            (market_data['date'] >= start_date) &
            (market_data['date'] <= end_date)
        ].sort_values(['date', 'ticker'])

        # Bail out early if empty
        if len(test_data) == 0:
            logger.error("No data in date range!")
            return pd.DataFrame()

        logger.info(f"Found {len(test_data)} rows for backtest")

        # --- Precompute once ---
        # Daily aggregates for regime detection
        daily_mean_ret = test_data.groupby('date', sort=True)['ret_1d'].mean()
        daily_sum_vol  = test_data.groupby('date', sort=True)['volume'].sum()

        # All cross-sectional signals for the whole window (avoid per-day recompute)
        test_sorted = test_data.sort_values(['ticker', 'date'])
        all_signals = self.signal_generator.generate_all_signals(test_sorted)
        all_signals.index = test_sorted.index  # align to original row order
        # Optional memory saver:
        # all_signals = all_signals.astype('float32')

        # --- Backtest state ---
        results = []
        positions = pd.Series(0.0, index=test_data['ticker'].unique())
        portfolio_value = 1_000_000.0

        signal_performance = {'momentum': [], 'reversal': [], 'value': []}
        kelly_size = 0.01

        unique_dates = np.sort(test_data['date'].unique())

        for i in range(len(unique_dates) - 1):
            current_date = unique_dates[i]
            next_date    = unique_dates[i + 1]

            daily_mask = (test_data['date'] == current_date)
            daily_data = test_data.loc[daily_mask]

            # Slice today's rows from the precomputed signals
            signals = all_signals.loc[daily_data.index].copy()
            signals.index = daily_data['ticker'].values  # index by ticker
            # keep it numerically safe (avoid NaN/±inf killing the ranks)
            signals = signals.replace([np.inf, -np.inf], np.nan).fillna(0.0)


            # 2) Regime detection from precomputed daily series
            try:
                window_ret = daily_mean_ret.loc[:current_date].tail(252)
                window_vol = daily_sum_vol.loc[window_ret.index]
                if len(window_ret) > 20:
                    current_regime = self.regime_detector.predict_regime(window_ret, window_vol)
                else:
                    current_regime = 0
            except Exception:
                current_regime = 0

            # 3) Regime weights
            regime_weights = self.regime_detector.get_regime_weights(current_regime)

            # 4) Vectorized combine of signals using regime weights
            tickers_today = daily_data['ticker'].values
            combined_signal = pd.Series(0.0, index=tickers_today)

            valid = [(k, w) for k, w in regime_weights.items()
                    if (w != 0) and (k in signals.columns)]
            if valid:
                cols    = [k for k, _ in valid]
                weights = np.asarray([w for _, w in valid], dtype=float)
                S = np.nan_to_num(signals[cols].to_numpy(copy=False), nan=0.0)
                combined_signal.values[:] = S @ weights


            # 5) Bayesian update (monthly cadence)
            if i % 21 == 0 and len(signal_performance['momentum']) > 20:
                recent_returns = pd.Series(signal_performance['momentum'][-63:])
                if recent_returns.std() > 0:
                    post_mean, post_var = self.portfolio_optimizer.bayesian_position_sizing(recent_returns)
                    kelly_size = self.portfolio_optimizer.kelly_criterion(
                        post_mean, post_var,
                        confidence=min(1.0, len(recent_returns) / 100.0)
                    )
                    kelly_size = float(np.clip(kelly_size, 0.001, 0.02))

            # 6) Create positions (biweekly rebalance) with hysteresis + EWMA toward target
            if i % 10 == 0:
                signal_ranks = combined_signal.rank(pct=True)

                # --- sticky entries (hysteresis) ---
                upper, lower = 0.85, 0.15
                hold_long_thresh, hold_short_thresh = 0.55, 0.45

                prev_pos = positions.reindex(tickers_today).fillna(0.0)

                keep_long  = (prev_pos > 0) & (signal_ranks >= hold_long_thresh)
                keep_short = (prev_pos < 0) & (signal_ranks <= hold_short_thresh)

                target = pd.Series(0.0, index=tickers_today)
                target[(signal_ranks >= upper) | keep_long]  =  kelly_size
                target[(signal_ranks <= lower) | keep_short] = -kelly_size

                # --- risk-based throttles via drawdown ---
                if i > 0 and len(results) > 0:
                    dd = self.risk_manager.current_drawdown
                    if dd < -0.15:
                        target *= 0.0
                    elif dd < -0.10:
                        target *= 0.5
                    elif dd < -0.05:
                        target *= 0.7

                # --- vol targeting on recent realized vol ---
                if len(results) > 21:
                    recent_pnls = pd.Series([r['pnl'] for r in results[-21:]])
                    recent_vol = float(recent_pnls.std() * np.sqrt(252))
                    if recent_vol > self.config.target_volatility * 1.2 and recent_vol > 0:
                        target *= self.config.target_volatility / recent_vol

                # --- trade toward target (EWMA) ---
                alpha = 0.60  # fraction of the gap traded today
                new_positions = prev_pos + alpha * (target - prev_pos)

                # tiny-change buffer to avoid churn
                delta = new_positions - prev_pos
                new_positions[delta.abs() < 0.001] = prev_pos[delta.abs() < 0.001]

                # --- turnover & transaction costs (weights-based) ---
                turnover = float((new_positions - prev_pos).abs().sum())
                transaction_cost = float(self.config.transaction_cost_per_weight * turnover)

                # --- record trades ---
                changed = (new_positions - prev_pos)
                changed = changed[~np.isclose(changed, 0.0, atol=1e-9)]
                if not changed.empty:
                    for tkr, dw in changed.items():
                        self.trade_history.append({
                            'date': pd.Timestamp(current_date).to_pydatetime(),
                            'ticker': tkr,
                            'side': 'BUY' if dw > 0 else 'SELL',
                            'delta_weight': float(dw),
                            'from_weight': float(prev_pos.loc[tkr]),
                            'to_weight': float(new_positions.loc[tkr]),
                            'estimated_cost': float(self.config.transaction_cost_per_weight * abs(dw)),
                        })

                # close names that drop out of today’s universe
                absent = positions.index.difference(tickers_today)
                if len(absent):
                    prev_abs = positions.loc[absent].fillna(0.0)
                    closing  = prev_abs[~np.isclose(prev_abs, 0.0, atol=1e-9)]
                    for tkr, w in closing.items():
                        self.trade_history.append({
                            'date': pd.Timestamp(current_date).to_pydatetime(),
                            'ticker': tkr,
                            'side': 'SELL' if w > 0 else 'BUY',
                            'delta_weight': float(-w),
                            'from_weight': float(w),
                            'to_weight': 0.0,
                            'estimated_cost': float(self.config.transaction_cost_per_weight * abs(w)),
                        })
                    positions.loc[absent] = 0.0

                # commit in one shot
                positions.loc[tickers_today] = new_positions.values
            else:
                transaction_cost = 0.0


            # 10) Next-day P&L
            next_mask = (test_data['date'] == next_date)
            next_day_data = test_data.loc[next_mask]
            if len(next_day_data) > 0:
                next_returns = next_day_data.set_index('ticker')['ret_1d']
                common = positions.index.intersection(next_returns.index)
                if len(common) > 0:
                    gross_pnl = float((positions[common] * next_returns[common]).sum())
                    net_pnl = gross_pnl - transaction_cost
                else:
                    gross_pnl = 0.0
                    net_pnl = 0.0
            else:
                gross_pnl = 0.0
                net_pnl = 0.0

            # Update portfolio equity & drawdown
            portfolio_value *= (1.0 + net_pnl)
            self.risk_manager.update_drawdown(float(portfolio_value))

            # Track performance (using momentum bucket as proxy as before)
            signal_performance['momentum'].append(net_pnl)

            results.append({
                'date': next_date,
                'pnl': net_pnl,
                'gross_pnl': gross_pnl,
                'transaction_cost': transaction_cost,
                'regime': current_regime,
                'kelly_size': kelly_size,
                'n_long': int((positions > 0).sum()),
                'n_short': int((positions < 0).sum()),
                'drawdown': float(self.risk_manager.current_drawdown),
            })

        results_df = pd.DataFrame(results)
        if len(results_df) > 0:
            results_df['cumulative_return'] = (1.0 + results_df['pnl']).cumprod() - 1.0

            # Summary metrics
            self.performance_metrics = self.calculate_performance_metrics(results_df)
            logger.info("\nFULL SYSTEM Performance:")
            logger.info(f"Annual Return: {self.performance_metrics.get('annual_return', 0)*100:.2f}%")
            logger.info(f"Volatility: {self.performance_metrics.get('volatility', 0)*100:.2f}%")
            logger.info(f"Sharpe Ratio: {self.performance_metrics.get('sharpe_ratio', 0):.2f}")
            logger.info(f"Max Drawdown: {self.performance_metrics.get('max_drawdown', 0)*100:.2f}%")
            logger.info(f"Transaction Costs: {results_df['transaction_cost'].sum()*100:.2f}%")

        return results_df

    
    def calculate_performance_metrics(self, results: pd.DataFrame) -> Dict:
        """Calculate comprehensive performance metrics"""
        returns = results['pnl']
        
        metrics = {
            'total_return': returns.sum(),
            'annual_return': returns.mean() * 252,
            'volatility': returns.std() * np.sqrt(252),
            'sharpe_ratio': returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0,
            'max_drawdown': self.calculate_max_drawdown(returns),
            'win_rate': (returns > 0).mean(),
            'profit_factor': returns[returns > 0].sum() / abs(returns[returns < 0].sum()) if (returns < 0).any() else np.inf,
            'avg_win': returns[returns > 0].mean() if (returns > 0).any() else 0,
            'avg_loss': returns[returns < 0].mean() if (returns < 0).any() else 0,
            'total_trades': len(self.trade_history),
            'avg_trade_cost': np.mean([t['estimated_cost'] for t in self.trade_history]) if self.trade_history else 0
        }
        
        # Information metrics
        if 'signals' in results.columns:
            ic_values = []
            for _, row in results.iterrows():
                if len(row.get('signals', [])) > 30:
                    ic, _ = spearmanr(row['signals'], row['returns'])
                    if not np.isnan(ic):
                        ic_values.append(ic)
            
            if ic_values:
                metrics['information_coefficient'] = np.mean(ic_values)
                metrics['ic_sharpe'] = np.mean(ic_values) / np.std(ic_values)
        
        return metrics
    
    def calculate_max_drawdown(self, returns: pd.Series) -> float:
        """Calculate maximum drawdown"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def save_results(self, results: pd.DataFrame, filepath: str):
        """Save backtest results"""
        results.to_parquet(filepath)
        
        # Save performance metrics
        metrics_path = filepath.replace('.parquet', '_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.performance_metrics, f, indent=2, default=str)
        
        # Save trade history
        trades_path = filepath.replace('.parquet', '_trades.json')
        with open(trades_path, 'w') as f:
            json.dump(self.trade_history, f, indent=2, default=str)
        
        logger.info(f"Results saved to {filepath}")
    
    def plot_performance(self, results: pd.DataFrame):
        """Create performance visualization"""
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # Cumulative returns
        ax = axes[0, 0]
        ax.plot(results['date'], results['cumulative_return'] * 100, color='blue', linewidth=2)
        ax.set_title('Cumulative Returns')
        ax.set_xlabel('Date')
        ax.set_ylabel('Return (%)')
        ax.grid(True, alpha=0.3)
        
        # Drawdown
        ax = axes[0, 1]
        returns = results['pnl']
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        ax.fill_between(results['date'], 0, drawdown, color='red', alpha=0.3)
        ax.set_title('Drawdown')
        ax.set_xlabel('Date')
        ax.set_ylabel('Drawdown (%)')
        ax.grid(True, alpha=0.3)
        
        # Rolling Sharpe
        ax = axes[1, 0]
        rolling_sharpe = returns.rolling(252).mean() / returns.rolling(252).std() * np.sqrt(252)
        ax.plot(results['date'], rolling_sharpe, color='green')
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
        ax.set_title('Rolling Sharpe Ratio (1Y)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Sharpe Ratio')
        ax.grid(True, alpha=0.3)
        
        # Return distribution
        ax = axes[1, 1]
        ax.hist(returns * 100, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='red', linestyle='--')
        ax.set_title('Return Distribution')
        ax.set_xlabel('Daily Return (%)')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # Monthly returns heatmap
        ax = axes[2, 0]
        monthly_returns = results.set_index('date')['pnl'].resample('M').sum()
        monthly_matrix = monthly_returns.values.reshape(-1, 12)
        im = ax.imshow(monthly_matrix, cmap='RdYlGn', aspect='auto', vmin=-0.1, vmax=0.1)
        ax.set_title('Monthly Returns Heatmap')
        ax.set_xlabel('Month')
        ax.set_ylabel('Year')
        plt.colorbar(im, ax=ax)
        
        # Performance metrics table
        ax = axes[2, 1]
        ax.axis('tight')
        ax.axis('off')
        
        metrics_table = [
            ['Metric', 'Value'],
            ['Annual Return', f"{self.performance_metrics.get('annual_return', 0)*100:.2f}%"],
            ['Volatility', f"{self.performance_metrics.get('volatility', 0)*100:.2f}%"],
            ['Sharpe Ratio', f"{self.performance_metrics.get('sharpe_ratio', 0):.2f}"],
            ['Max Drawdown', f"{self.performance_metrics.get('max_drawdown', 0)*100:.2f}%"],
            ['Win Rate', f"{self.performance_metrics.get('win_rate', 0)*100:.1f}%"],
            ['Profit Factor', f"{self.performance_metrics.get('profit_factor', 0):.2f}"]
        ]
        
        table = ax.table(cellText=metrics_table, cellLoc='left', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        plt.suptitle('Adaptive Alpha Trading System Performance', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def prepare_data_for_trading(filepath: str) -> pd.DataFrame:
    """Prepare data for trading system"""
    df = pd.read_parquet(filepath)
    
    # Ensure required columns
    required_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 
                     'volume', 'ret_1d', 'fwdret_21d']
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.warning(f"Missing columns: {missing_cols}")
    
    # Add technical features if not present
    if 'vol_21' not in df.columns:
        df['vol_21'] = df.groupby('ticker')['ret_1d'].transform(
            lambda x: x.rolling(21, min_periods=15).std()
        )
    
    if 'volume_ma_21' not in df.columns:
        df['volume_ma_21'] = df.groupby('ticker')['volume'].transform(
            lambda x: x.rolling(21, min_periods=10).mean()
        )
    
    # Add sector if available
    if 'sector' not in df.columns:
        df['sector'] = 'Unknown'
    
    return df


def run_production_backtest(data_path: str, 
                           output_dir: str = 'trading_results',
                           start_date: str = '2020-01-01',
                           end_date: str = '2024-12-31'):
    """Run production backtest with full system"""
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load and prepare data
    logger.info("Loading market data...")
    market_data = prepare_data_for_trading(data_path)
    
    # Initialize trading system
    logger.info("Initializing trading system...")
    config = TradingConfig()
    system = AdaptiveAlphaTradingSystem(config)
    
    # Run backtest
    logger.info("Running backtest...")
    results = system.run_backtest(market_data, start_date, end_date)
    
    # Save results
    output_path = output_dir / 'backtest_results.parquet'
    system.save_results(results, str(output_path))
    
    # Create visualization
    logger.info("Creating performance plots...")
    fig = system.plot_performance(results)
    fig.savefig(output_dir / 'performance_report.png', dpi=100, bbox_inches='tight')
    plt.close()
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("BACKTEST COMPLETE")
    logger.info("="*60)
    
    metrics = system.performance_metrics
    logger.info(f"Annual Return: {metrics.get('annual_return', 0)*100:.2f}%")
    logger.info(f"Volatility: {metrics.get('volatility', 0)*100:.2f}%")
    logger.info(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
    logger.info(f"Max Drawdown: {metrics.get('max_drawdown', 0)*100:.2f}%")
    logger.info(f"Win Rate: {metrics.get('win_rate', 0)*100:.1f}%")
    logger.info(f"Total Trades: {metrics.get('total_trades', 0)}")
    
    # Assessment
    sharpe = metrics.get('sharpe_ratio', 0)
    if sharpe > 1.0:
        logger.info("\n✅ STRONG PERFORMANCE - Strategy is production-ready")
    elif sharpe > 0.5:
        logger.info("\n✅ VIABLE STRATEGY - Acceptable for trading with proper risk management")
    else:
        logger.info("\n⚠️ WEAK PERFORMANCE - Needs improvement before live trading")
    
    return results, system


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Adaptive Alpha Trading System')
    parser.add_argument('--data', type=str, default='alpha_output/features_enhanced.parquet',
                       help='Path to market data')
    parser.add_argument('--output', type=str, default='trading_results',
                       help='Output directory')
    parser.add_argument('--start', type=str, default='2020-01-01',
                       help='Backtest start date')
    parser.add_argument('--end', type=str, default='2024-12-31',
                       help='Backtest end date')
    
    args = parser.parse_args()
    
    # Run backtest
    results, system = run_production_backtest(
        args.data,
        args.output,
        args.start,
        args.end
    )
    
    logger.info(f"\nResults saved to {args.output}/")
    logger.info("Run complete!") 