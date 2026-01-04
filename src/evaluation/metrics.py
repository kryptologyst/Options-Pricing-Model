"""
Evaluation Module for Options Pricing Models

This module provides comprehensive evaluation metrics for options pricing models,
including pricing accuracy, Greeks accuracy, and risk metrics.

Author: AI Assistant
Date: 2024
License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings


@dataclass
class PricingMetrics:
    """Container for pricing evaluation metrics."""
    
    rmse: float
    mae: float
    mape: float
    r2: float
    max_error: float
    mean_error: float
    std_error: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "mape": self.mape,
            "r2": self.r2,
            "max_error": self.max_error,
            "mean_error": self.mean_error,
            "std_error": self.std_error
        }


@dataclass
class GreeksMetrics:
    """Container for Greeks evaluation metrics."""
    
    delta_rmse: float
    gamma_rmse: float
    theta_rmse: float
    vega_rmse: float
    rho_rmse: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "delta_rmse": self.delta_rmse,
            "gamma_rmse": self.gamma_rmse,
            "theta_rmse": self.theta_rmse,
            "vega_rmse": self.vega_rmse,
            "rho_rmse": self.rho_rmse
        }


class OptionsEvaluator:
    """Comprehensive evaluation for options pricing models."""
    
    def __init__(self, tolerance: float = 1e-6):
        """
        Initialize evaluator.
        
        Args:
            tolerance: Numerical tolerance for calculations
        """
        self.tolerance = tolerance
    
    def calculate_pricing_metrics(self,
                                 predicted_prices: np.ndarray,
                                 actual_prices: np.ndarray,
                                 weights: Optional[np.ndarray] = None) -> PricingMetrics:
        """
        Calculate pricing accuracy metrics.
        
        Args:
            predicted_prices: Predicted option prices
            actual_prices: Actual option prices
            weights: Optional weights for each prediction
            
        Returns:
            Pricing metrics
        """
        # Remove any NaN values
        mask = ~(np.isnan(predicted_prices) | np.isnan(actual_prices))
        pred_clean = predicted_prices[mask]
        actual_clean = actual_prices[mask]
        
        if len(pred_clean) == 0:
            raise ValueError("No valid predictions found")
        
        # Calculate errors
        errors = pred_clean - actual_clean
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(actual_clean, pred_clean, sample_weight=weights))
        mae = mean_absolute_error(actual_clean, pred_clean, sample_weight=weights)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs(errors / actual_clean)) * 100
        
        # R-squared
        r2 = r2_score(actual_clean, pred_clean, sample_weight=weights)
        
        # Additional statistics
        max_error = np.max(np.abs(errors))
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        
        return PricingMetrics(
            rmse=rmse,
            mae=mae,
            mape=mape,
            r2=r2,
            max_error=max_error,
            mean_error=mean_error,
            std_error=std_error
        )
    
    def calculate_greeks_metrics(self,
                                predicted_greeks: Dict[str, np.ndarray],
                                actual_greeks: Dict[str, np.ndarray]) -> GreeksMetrics:
        """
        Calculate Greeks accuracy metrics.
        
        Args:
            predicted_greeks: Dictionary of predicted Greeks
            actual_greeks: Dictionary of actual Greeks
            
        Returns:
            Greeks metrics
        """
        greeks_names = ['delta', 'gamma', 'theta', 'vega', 'rho']
        metrics = {}
        
        for greek in greeks_names:
            if greek in predicted_greeks and greek in actual_greeks:
                pred = predicted_greeks[greek]
                actual = actual_greeks[greek]
                
                # Remove NaN values
                mask = ~(np.isnan(pred) | np.isnan(actual))
                pred_clean = pred[mask]
                actual_clean = actual[mask]
                
                if len(pred_clean) > 0:
                    rmse = np.sqrt(mean_squared_error(actual_clean, pred_clean))
                    metrics[f"{greek}_rmse"] = rmse
                else:
                    metrics[f"{greek}_rmse"] = np.nan
            else:
                metrics[f"{greek}_rmse"] = np.nan
        
        return GreeksMetrics(**metrics)
    
    def evaluate_model_performance(self,
                                  model_predictions: Dict[str, Any],
                                  actual_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Args:
            model_predictions: Model predictions dictionary
            actual_data: Actual data dictionary
            
        Returns:
            Comprehensive evaluation results
        """
        results = {}
        
        # Pricing accuracy
        if 'prices' in model_predictions and 'prices' in actual_data:
            pricing_metrics = self.calculate_pricing_metrics(
                model_predictions['prices'],
                actual_data['prices']
            )
            results['pricing_metrics'] = pricing_metrics.to_dict()
        
        # Greeks accuracy
        if 'greeks' in model_predictions and 'greeks' in actual_data:
            greeks_metrics = self.calculate_greeks_metrics(
                model_predictions['greeks'],
                actual_data['greeks']
            )
            results['greeks_metrics'] = greeks_metrics.to_dict()
        
        # Additional analysis
        results['summary'] = self._generate_summary(results)
        
        return results
    
    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate evaluation summary."""
        summary = {}
        
        if 'pricing_metrics' in results:
            pricing = results['pricing_metrics']
            summary['pricing_accuracy'] = {
                'excellent': pricing['mape'] < 5,
                'good': pricing['mape'] < 10,
                'acceptable': pricing['mape'] < 20,
                'poor': pricing['mape'] >= 20
            }
        
        if 'greeks_metrics' in results:
            greeks = results['greeks_metrics']
            summary['greeks_accuracy'] = {
                'delta_accurate': greeks['delta_rmse'] < 0.1,
                'gamma_accurate': greeks['gamma_rmse'] < 0.01,
                'theta_accurate': greeks['theta_rmse'] < 0.1,
                'vega_accurate': greeks['vega_rmse'] < 0.1,
                'rho_accurate': greeks['rho_rmse'] < 0.1
            }
        
        return summary


class VolatilitySurfaceEvaluator:
    """Specialized evaluator for volatility surface models."""
    
    def __init__(self):
        """Initialize volatility surface evaluator."""
        pass
    
    def evaluate_surface_smoothness(self,
                                   volatility_surface: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate volatility surface smoothness.
        
        Args:
            volatility_surface: DataFrame with volatility surface data
            
        Returns:
            Smoothness metrics
        """
        # Group by expiration and calculate smoothness
        smoothness_metrics = {}
        
        for exp_date in volatility_surface['expiration'].unique():
            exp_data = volatility_surface[volatility_surface['expiration'] == exp_date]
            exp_data = exp_data.sort_values('strike')
            
            # Calculate second derivative (curvature)
            vol_values = exp_data['implied_vol'].values
            strikes = exp_data['strike'].values
            
            if len(vol_values) > 2:
                # Calculate second differences
                second_diff = np.diff(vol_values, n=2)
                smoothness = np.std(second_diff)
                smoothness_metrics[f'exp_{exp_date}'] = smoothness
        
        return smoothness_metrics
    
    def evaluate_arbitrage_violations(self,
                                     volatility_surface: pd.DataFrame,
                                     spot_price: float,
                                     risk_free_rate: float) -> Dict[str, Any]:
        """
        Check for arbitrage violations in volatility surface.
        
        Args:
            volatility_surface: DataFrame with volatility surface data
            spot_price: Current spot price
            risk_free_rate: Risk-free interest rate
            
        Returns:
            Arbitrage violation analysis
        """
        violations = {
            'butterfly_violations': 0,
            'calendar_violations': 0,
            'total_violations': 0
        }
        
        # Check butterfly spreads (convexity)
        for exp_date in volatility_surface['expiration'].unique():
            exp_data = volatility_surface[volatility_surface['expiration'] == exp_date]
            exp_data = exp_data.sort_values('strike')
            
            if len(exp_data) >= 3:
                for i in range(1, len(exp_data) - 1):
                    k1, k2, k3 = exp_data.iloc[i-1]['strike'], exp_data.iloc[i]['strike'], exp_data.iloc[i+1]['strike']
                    vol1, vol2, vol3 = exp_data.iloc[i-1]['implied_vol'], exp_data.iloc[i]['implied_vol'], exp_data.iloc[i+1]['implied_vol']
                    
                    # Butterfly spread should be positive
                    butterfly_price = self._calculate_butterfly_price(k1, k2, k3, vol1, vol2, vol3, spot_price, risk_free_rate)
                    if butterfly_price < 0:
                        violations['butterfly_violations'] += 1
        
        violations['total_violations'] = violations['butterfly_violations'] + violations['calendar_violations']
        
        return violations
    
    def _calculate_butterfly_price(self,
                                  k1: float, k2: float, k3: float,
                                  vol1: float, vol2: float, vol3: float,
                                  spot: float, rate: float) -> float:
        """Calculate butterfly spread price."""
        # Simplified butterfly calculation
        # In practice, this would use proper Black-Scholes pricing
        return vol2 - 0.5 * (vol1 + vol3)


class BacktestingEvaluator:
    """Evaluator for options trading strategies."""
    
    def __init__(self, transaction_cost: float = 0.01):
        """
        Initialize backtesting evaluator.
        
        Args:
            transaction_cost: Transaction cost as percentage
        """
        self.transaction_cost = transaction_cost
    
    def calculate_strategy_metrics(self,
                                  returns: np.ndarray,
                                  benchmark_returns: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate strategy performance metrics.
        
        Args:
            returns: Strategy returns
            benchmark_returns: Benchmark returns for comparison
            
        Returns:
            Strategy metrics
        """
        metrics = {}
        
        # Basic return metrics
        metrics['total_return'] = np.prod(1 + returns) - 1
        metrics['annualized_return'] = (1 + metrics['total_return']) ** (252 / len(returns)) - 1
        metrics['volatility'] = np.std(returns) * np.sqrt(252)
        metrics['sharpe_ratio'] = metrics['annualized_return'] / metrics['volatility'] if metrics['volatility'] > 0 else 0
        
        # Drawdown metrics
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns - running_max) / running_max
        metrics['max_drawdown'] = np.min(drawdowns)
        
        # Additional metrics
        metrics['win_rate'] = np.mean(returns > 0)
        metrics['avg_win'] = np.mean(returns[returns > 0]) if np.any(returns > 0) else 0
        metrics['avg_loss'] = np.mean(returns[returns < 0]) if np.any(returns < 0) else 0
        
        # Benchmark comparison
        if benchmark_returns is not None:
            excess_returns = returns - benchmark_returns
            metrics['alpha'] = np.mean(excess_returns) * 252
            metrics['beta'] = np.cov(returns, benchmark_returns)[0, 1] / np.var(benchmark_returns)
            metrics['information_ratio'] = metrics['alpha'] / (np.std(excess_returns) * np.sqrt(252))
        
        return metrics
    
    def evaluate_options_strategy(self,
                                 trades: pd.DataFrame,
                                 market_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate options trading strategy.
        
        Args:
            trades: DataFrame with trade information
            market_data: DataFrame with market data
            
        Returns:
            Strategy evaluation results
        """
        # Calculate trade P&L
        trade_pnl = []
        
        for _, trade in trades.iterrows():
            # Simplified P&L calculation
            # In practice, this would be more sophisticated
            entry_price = trade['entry_price']
            exit_price = trade['exit_price']
            quantity = trade['quantity']
            
            pnl = (exit_price - entry_price) * quantity
            pnl -= abs(pnl) * self.transaction_cost  # Transaction costs
            
            trade_pnl.append(pnl)
        
        trade_returns = np.array(trade_pnl) / trades['entry_price'].sum()
        
        # Calculate strategy metrics
        strategy_metrics = self.calculate_strategy_metrics(trade_returns)
        
        # Additional options-specific metrics
        options_metrics = {
            'total_trades': len(trades),
            'profitable_trades': np.sum(np.array(trade_pnl) > 0),
            'avg_trade_duration': (trades['exit_date'] - trades['entry_date']).mean().days,
            'max_consecutive_losses': self._calculate_max_consecutive_losses(trade_pnl),
            'profit_factor': self._calculate_profit_factor(trade_pnl)
        }
        
        return {
            'strategy_metrics': strategy_metrics,
            'options_metrics': options_metrics,
            'trade_analysis': {
                'total_pnl': sum(trade_pnl),
                'avg_pnl_per_trade': np.mean(trade_pnl),
                'pnl_std': np.std(trade_pnl)
            }
        }
    
    def _calculate_max_consecutive_losses(self, pnl: List[float]) -> int:
        """Calculate maximum consecutive losses."""
        max_consecutive = 0
        current_consecutive = 0
        
        for p in pnl:
            if p < 0:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def _calculate_profit_factor(self, pnl: List[float]) -> float:
        """Calculate profit factor (gross profit / gross loss)."""
        gross_profit = sum(p for p in pnl if p > 0)
        gross_loss = abs(sum(p for p in pnl if p < 0))
        
        return gross_profit / gross_loss if gross_loss > 0 else float('inf')


def create_evaluation_report(results: Dict[str, Any]) -> str:
    """
    Create a formatted evaluation report.
    
    Args:
        results: Evaluation results dictionary
        
    Returns:
        Formatted report string
    """
    report = "OPTIONS PRICING MODEL EVALUATION REPORT\n"
    report += "=" * 50 + "\n\n"
    
    if 'pricing_metrics' in results:
        pricing = results['pricing_metrics']
        report += "PRICING ACCURACY METRICS:\n"
        report += f"  RMSE: {pricing['rmse']:.4f}\n"
        report += f"  MAE: {pricing['mae']:.4f}\n"
        report += f"  MAPE: {pricing['mape']:.2f}%\n"
        report += f"  R²: {pricing['r2']:.4f}\n"
        report += f"  Max Error: {pricing['max_error']:.4f}\n"
        report += f"  Mean Error: {pricing['mean_error']:.4f}\n"
        report += f"  Std Error: {pricing['std_error']:.4f}\n\n"
    
    if 'greeks_metrics' in results:
        greeks = results['greeks_metrics']
        report += "GREEKS ACCURACY METRICS:\n"
        for greek in ['delta', 'gamma', 'theta', 'vega', 'rho']:
            rmse_key = f"{greek}_rmse"
            if rmse_key in greeks:
                report += f"  {greek.capitalize()} RMSE: {greeks[rmse_key]:.4f}\n"
        report += "\n"
    
    if 'summary' in results:
        summary = results['summary']
        report += "EVALUATION SUMMARY:\n"
        
        if 'pricing_accuracy' in summary:
            accuracy = summary['pricing_accuracy']
            if accuracy['excellent']:
                report += "  Pricing Accuracy: EXCELLENT (< 5% MAPE)\n"
            elif accuracy['good']:
                report += "  Pricing Accuracy: GOOD (< 10% MAPE)\n"
            elif accuracy['acceptable']:
                report += "  Pricing Accuracy: ACCEPTABLE (< 20% MAPE)\n"
            else:
                report += "  Pricing Accuracy: POOR (>= 20% MAPE)\n"
        
        report += "\n"
    
    return report


if __name__ == "__main__":
    # Example usage
    evaluator = OptionsEvaluator()
    
    # Sample data
    predicted_prices = np.array([10.5, 12.3, 8.7, 15.2, 9.8])
    actual_prices = np.array([10.2, 12.1, 8.9, 15.0, 9.5])
    
    # Calculate metrics
    pricing_metrics = evaluator.calculate_pricing_metrics(predicted_prices, actual_prices)
    
    print("Pricing Metrics:")
    for key, value in pricing_metrics.to_dict().items():
        print(f"  {key}: {value:.4f}")
    
    # Generate report
    results = {'pricing_metrics': pricing_metrics.to_dict()}
    report = create_evaluation_report(results)
    print(f"\n{report}")
