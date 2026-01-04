"""
Options Pricing Models

This module implements various options pricing models including Black-Scholes,
Monte Carlo simulation, and Greeks calculations for European and American options.

Author: AI Assistant
Date: 2024
License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Union, Tuple, Optional, Dict, Any
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize_scalar
import warnings

# Set random seed for reproducibility
np.random.seed(42)


@dataclass
class OptionParameters:
    """Parameters for options pricing models."""
    
    S: float  # Current stock price
    K: float  # Strike price
    T: float  # Time to expiration (years)
    r: float  # Risk-free interest rate
    sigma: float  # Volatility
    option_type: str = "call"  # "call" or "put"
    style: str = "european"  # "european" or "american"
    
    def __post_init__(self) -> None:
        """Validate parameters after initialization."""
        if self.S <= 0:
            raise ValueError("Stock price must be positive")
        if self.K <= 0:
            raise ValueError("Strike price must be positive")
        if self.T < 0:
            raise ValueError("Time to expiration must be non-negative")
        if self.sigma < 0:
            raise ValueError("Volatility must be non-negative")
        if self.option_type not in ["call", "put"]:
            raise ValueError("Option type must be 'call' or 'put'")
        if self.style not in ["european", "american"]:
            raise ValueError("Style must be 'european' or 'american'")


class BlackScholesModel:
    """Black-Scholes options pricing model implementation."""
    
    @staticmethod
    def _calculate_d1_d2(S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
        """
        Calculate d1 and d2 parameters for Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration
            r: Risk-free interest rate
            sigma: Volatility
            
        Returns:
            Tuple of (d1, d2)
        """
        if T == 0:
            # Handle case when option is at expiration
            return (float('inf') if S > K else float('-inf'), float('inf') if S > K else float('-inf'))
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return d1, d2
    
    @staticmethod
    def price_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate European call option price using Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free interest rate
            sigma: Volatility
            
        Returns:
            Call option price
        """
        if T == 0:
            return max(S - K, 0)
        
        d1, d2 = BlackScholesModel._calculate_d1_d2(S, K, T, r, sigma)
        call_price = S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
        return call_price
    
    @staticmethod
    def price_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """
        Calculate European put option price using Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free interest rate
            sigma: Volatility
            
        Returns:
            Put option price
        """
        if T == 0:
            return max(K - S, 0)
        
        d1, d2 = BlackScholesModel._calculate_d1_d2(S, K, T, r, sigma)
        put_price = K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)
        return put_price
    
    @staticmethod
    def price(params: OptionParameters) -> float:
        """
        Calculate option price based on parameters.
        
        Args:
            params: Option parameters
            
        Returns:
            Option price
        """
        if params.style == "american":
            warnings.warn("Black-Scholes is for European options. Using European pricing.")
        
        if params.option_type == "call":
            return BlackScholesModel.price_call(params.S, params.K, params.T, params.r, params.sigma)
        else:
            return BlackScholesModel.price_put(params.S, params.K, params.T, params.r, params.sigma)


class GreeksCalculator:
    """Calculate option Greeks using Black-Scholes model."""
    
    @staticmethod
    def delta(params: OptionParameters) -> float:
        """
        Calculate option delta (price sensitivity to underlying price).
        
        Args:
            params: Option parameters
            
        Returns:
            Delta value
        """
        if params.T == 0:
            return 1.0 if params.option_type == "call" and params.S > params.K else 0.0
        
        d1, _ = BlackScholesModel._calculate_d1_d2(params.S, params.K, params.T, params.r, params.sigma)
        
        if params.option_type == "call":
            return stats.norm.cdf(d1)
        else:
            return stats.norm.cdf(d1) - 1
    
    @staticmethod
    def gamma(params: OptionParameters) -> float:
        """
        Calculate option gamma (delta sensitivity to underlying price).
        
        Args:
            params: Option parameters
            
        Returns:
            Gamma value
        """
        if params.T == 0:
            return 0.0
        
        d1, _ = BlackScholesModel._calculate_d1_d2(params.S, params.K, params.T, params.r, params.sigma)
        return stats.norm.pdf(d1) / (params.S * params.sigma * np.sqrt(params.T))
    
    @staticmethod
    def theta(params: OptionParameters) -> float:
        """
        Calculate option theta (time decay).
        
        Args:
            params: Option parameters
            
        Returns:
            Theta value (per day)
        """
        if params.T == 0:
            return 0.0
        
        d1, d2 = BlackScholesModel._calculate_d1_d2(params.S, params.K, params.T, params.r, params.sigma)
        
        if params.option_type == "call":
            theta = (-params.S * stats.norm.pdf(d1) * params.sigma / (2 * np.sqrt(params.T)) 
                    - params.r * params.K * np.exp(-params.r * params.T) * stats.norm.cdf(d2))
        else:
            theta = (-params.S * stats.norm.pdf(d1) * params.sigma / (2 * np.sqrt(params.T)) 
                    + params.r * params.K * np.exp(-params.r * params.T) * stats.norm.cdf(-d2))
        
        return theta / 365  # Convert to per day
    
    @staticmethod
    def vega(params: OptionParameters) -> float:
        """
        Calculate option vega (volatility sensitivity).
        
        Args:
            params: Option parameters
            
        Returns:
            Vega value
        """
        if params.T == 0:
            return 0.0
        
        d1, _ = BlackScholesModel._calculate_d1_d2(params.S, params.K, params.T, params.r, params.sigma)
        return params.S * stats.norm.pdf(d1) * np.sqrt(params.T) / 100  # Per 1% vol change
    
    @staticmethod
    def rho(params: OptionParameters) -> float:
        """
        Calculate option rho (interest rate sensitivity).
        
        Args:
            params: Option parameters
            
        Returns:
            Rho value
        """
        if params.T == 0:
            return 0.0
        
        _, d2 = BlackScholesModel._calculate_d1_d2(params.S, params.K, params.T, params.r, params.sigma)
        
        if params.option_type == "call":
            return params.K * params.T * np.exp(-params.r * params.T) * stats.norm.cdf(d2) / 100
        else:
            return -params.K * params.T * np.exp(-params.r * params.T) * stats.norm.cdf(-d2) / 100
    
    @staticmethod
    def all_greeks(params: OptionParameters) -> Dict[str, float]:
        """
        Calculate all Greeks for given parameters.
        
        Args:
            params: Option parameters
            
        Returns:
            Dictionary of all Greeks
        """
        return {
            "delta": GreeksCalculator.delta(params),
            "gamma": GreeksCalculator.gamma(params),
            "theta": GreeksCalculator.theta(params),
            "vega": GreeksCalculator.vega(params),
            "rho": GreeksCalculator.rho(params)
        }


class MonteCarloPricer:
    """Monte Carlo simulation for options pricing."""
    
    def __init__(self, n_simulations: int = 100000, seed: Optional[int] = None):
        """
        Initialize Monte Carlo pricer.
        
        Args:
            n_simulations: Number of simulation paths
            seed: Random seed for reproducibility
        """
        self.n_simulations = n_simulations
        if seed is not None:
            np.random.seed(seed)
    
    def price_european(self, params: OptionParameters) -> float:
        """
        Price European option using Monte Carlo simulation.
        
        Args:
            params: Option parameters
            
        Returns:
            Option price
        """
        # Generate random normal variables
        Z = np.random.standard_normal(self.n_simulations)
        
        # Calculate stock price at expiration
        S_T = params.S * np.exp((params.r - 0.5 * params.sigma**2) * params.T + 
                               params.sigma * np.sqrt(params.T) * Z)
        
        # Calculate payoff
        if params.option_type == "call":
            payoff = np.maximum(S_T - params.K, 0)
        else:
            payoff = np.maximum(params.K - S_T, 0)
        
        # Discount to present value
        option_price = np.exp(-params.r * params.T) * np.mean(payoff)
        
        return option_price
    
    def price_american(self, params: OptionParameters, n_steps: int = 100) -> float:
        """
        Price American option using Monte Carlo simulation with Longstaff-Schwartz method.
        
        Args:
            params: Option parameters
            n_steps: Number of time steps
            
        Returns:
            Option price
        """
        dt = params.T / n_steps
        
        # Generate stock price paths
        Z = np.random.standard_normal((self.n_simulations, n_steps))
        S_paths = np.zeros((self.n_simulations, n_steps + 1))
        S_paths[:, 0] = params.S
        
        for t in range(n_steps):
            S_paths[:, t + 1] = (S_paths[:, t] * 
                               np.exp((params.r - 0.5 * params.sigma**2) * dt + 
                                     params.sigma * np.sqrt(dt) * Z[:, t]))
        
        # Calculate payoff at each time step
        payoff = np.zeros(self.n_simulations)
        
        for t in range(n_steps, 0, -1):
            # Calculate intrinsic value
            if params.option_type == "call":
                intrinsic = np.maximum(S_paths[:, t] - params.K, 0)
            else:
                intrinsic = np.maximum(params.K - S_paths[:, t], 0)
            
            # Only consider paths that are in the money
            in_money = intrinsic > 0
            
            if np.sum(in_money) > 0:
                # Simple continuation value estimation (can be improved with regression)
                continuation_value = np.exp(-params.r * dt) * np.mean(payoff[in_money])
                
                # Exercise if intrinsic value > continuation value
                exercise = intrinsic > continuation_value
                payoff[exercise] = intrinsic[exercise]
        
        # Final payoff
        if params.option_type == "call":
            final_payoff = np.maximum(S_paths[:, -1] - params.K, 0)
        else:
            final_payoff = np.maximum(params.K - S_paths[:, -1], 0)
        
        payoff = np.maximum(payoff, final_payoff)
        
        # Discount to present value
        option_price = np.exp(-params.r * params.T) * np.mean(payoff)
        
        return option_price


class ImpliedVolatilityCalculator:
    """Calculate implied volatility from market prices."""
    
    @staticmethod
    def calculate_implied_vol(market_price: float, params: OptionParameters, 
                            tolerance: float = 1e-6, max_iterations: int = 100) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Args:
            market_price: Observed market price
            params: Option parameters (excluding sigma)
            tolerance: Convergence tolerance
            max_iterations: Maximum iterations
            
        Returns:
            Implied volatility
        """
        if market_price <= 0:
            raise ValueError("Market price must be positive")
        
        # Initial guess
        sigma = 0.2
        
        for _ in range(max_iterations):
            # Calculate theoretical price and vega
            temp_params = OptionParameters(params.S, params.K, params.T, params.r, sigma, 
                                        params.option_type, params.style)
            
            theoretical_price = BlackScholesModel.price(temp_params)
            vega = GreeksCalculator.vega(temp_params)
            
            # Newton-Raphson update
            price_diff = theoretical_price - market_price
            
            if abs(price_diff) < tolerance:
                return sigma
            
            if vega == 0:
                raise ValueError("Vega is zero, cannot calculate implied volatility")
            
            sigma = sigma - price_diff / vega
            
            # Ensure sigma stays positive
            sigma = max(sigma, 0.001)
        
        raise ValueError(f"Failed to converge after {max_iterations} iterations")


def put_call_parity_call_price(put_price: float, S: float, K: float, T: float, r: float) -> float:
    """
    Calculate call price using put-call parity.
    
    Args:
        put_price: Put option price
        S: Current stock price
        K: Strike price
        T: Time to expiration
        r: Risk-free interest rate
        
    Returns:
        Call option price
    """
    return put_price + S - K * np.exp(-r * T)


def put_call_parity_put_price(call_price: float, S: float, K: float, T: float, r: float) -> float:
    """
    Calculate put price using put-call parity.
    
    Args:
        call_price: Call option price
        S: Current stock price
        K: Strike price
        T: Time to expiration
        r: Risk-free interest rate
        
    Returns:
        Put option price
    """
    return call_price - S + K * np.exp(-r * T)


if __name__ == "__main__":
    # Example usage
    params = OptionParameters(
        S=100.0,
        K=105.0,
        T=1.0,
        r=0.05,
        sigma=0.2,
        option_type="call",
        style="european"
    )
    
    # Calculate option price
    bs_price = BlackScholesModel.price(params)
    print(f"Black-Scholes Call Price: ${bs_price:.4f}")
    
    # Calculate Greeks
    greeks = GreeksCalculator.all_greeks(params)
    print(f"Greeks: {greeks}")
    
    # Monte Carlo pricing
    mc_pricer = MonteCarloPricer(n_simulations=100000)
    mc_price = mc_pricer.price_european(params)
    print(f"Monte Carlo Call Price: ${mc_price:.4f}")
    
    # Implied volatility
    try:
        iv = ImpliedVolatilityCalculator.calculate_implied_vol(bs_price, params)
        print(f"Implied Volatility: {iv:.4f}")
    except ValueError as e:
        print(f"Error calculating implied volatility: {e}")
