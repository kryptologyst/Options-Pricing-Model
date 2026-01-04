"""
Test suite for Options Pricing Model

This module contains comprehensive tests for all components of the options pricing system.

Author: AI Assistant
Date: 2024
License: MIT
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.options_pricing import (
    OptionParameters, BlackScholesModel, GreeksCalculator,
    MonteCarloPricer, ImpliedVolatilityCalculator,
    put_call_parity_call_price, put_call_parity_put_price
)
from data.synthetic_data import SyntheticDataGenerator, DataValidator
from evaluation.metrics import OptionsEvaluator, VolatilitySurfaceEvaluator


class TestOptionParameters:
    """Test OptionParameters dataclass."""
    
    def test_valid_parameters(self):
        """Test valid parameter initialization."""
        params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
        assert params.S == 100.0
        assert params.K == 105.0
        assert params.T == 1.0
        assert params.r == 0.05
        assert params.sigma == 0.2
        assert params.option_type == "call"
        assert params.style == "european"
    
    def test_invalid_stock_price(self):
        """Test invalid stock price."""
        with pytest.raises(ValueError):
            OptionParameters(S=-100.0, K=105.0, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_strike_price(self):
        """Test invalid strike price."""
        with pytest.raises(ValueError):
            OptionParameters(S=100.0, K=-105.0, T=1.0, r=0.05, sigma=0.2)
    
    def test_invalid_time_to_expiry(self):
        """Test invalid time to expiry."""
        with pytest.raises(ValueError):
            OptionParameters(S=100.0, K=105.0, T=-1.0, r=0.05, sigma=0.2)
    
    def test_invalid_volatility(self):
        """Test invalid volatility."""
        with pytest.raises(ValueError):
            OptionParameters(S=100.0, K=105.0, T=1.0, r=0.05, sigma=-0.2)
    
    def test_invalid_option_type(self):
        """Test invalid option type."""
        with pytest.raises(ValueError):
            OptionParameters(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2, option_type="invalid")
    
    def test_invalid_style(self):
        """Test invalid option style."""
        with pytest.raises(ValueError):
            OptionParameters(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2, style="invalid")


class TestBlackScholesModel:
    """Test Black-Scholes model implementation."""
    
    def setup_method(self):
        """Set up test parameters."""
        self.params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
    
    def test_call_price_calculation(self):
        """Test call option price calculation."""
        price = BlackScholesModel.price_call(
            self.params.S, self.params.K, self.params.T, 
            self.params.r, self.params.sigma
        )
        assert isinstance(price, float)
        assert price > 0
    
    def test_put_price_calculation(self):
        """Test put option price calculation."""
        price = BlackScholesModel.price_put(
            self.params.S, self.params.K, self.params.T, 
            self.params.r, self.params.sigma
        )
        assert isinstance(price, float)
        assert price > 0
    
    def test_price_method(self):
        """Test generic price method."""
        call_price = BlackScholesModel.price(self.params)
        assert isinstance(call_price, float)
        assert call_price > 0
        
        # Test put option
        put_params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="put", style="european"
        )
        put_price = BlackScholesModel.price(put_params)
        assert isinstance(put_price, float)
        assert put_price > 0
    
    def test_at_expiration(self):
        """Test pricing at expiration."""
        params_at_exp = OptionParameters(
            S=110.0, K=105.0, T=0.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
        call_price = BlackScholesModel.price(params_at_exp)
        assert call_price == 5.0  # Intrinsic value
        
        params_at_exp.option_type = "put"
        put_price = BlackScholesModel.price(params_at_exp)
        assert put_price == 0.0  # Out of the money
    
    def test_put_call_parity(self):
        """Test put-call parity relationship."""
        call_price = BlackScholesModel.price_call(
            self.params.S, self.params.K, self.params.T, 
            self.params.r, self.params.sigma
        )
        put_price = BlackScholesModel.price_put(
            self.params.S, self.params.K, self.params.T, 
            self.params.r, self.params.sigma
        )
        
        # Put-call parity: C - P = S - K*exp(-r*T)
        lhs = call_price - put_price
        rhs = self.params.S - self.params.K * np.exp(-self.params.r * self.params.T)
        
        assert abs(lhs - rhs) < 1e-10


class TestGreeksCalculator:
    """Test Greeks calculation."""
    
    def setup_method(self):
        """Set up test parameters."""
        self.params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
    
    def test_delta_calculation(self):
        """Test delta calculation."""
        delta = GreeksCalculator.delta(self.params)
        assert isinstance(delta, float)
        assert 0 <= delta <= 1  # For call options
    
    def test_gamma_calculation(self):
        """Test gamma calculation."""
        gamma = GreeksCalculator.gamma(self.params)
        assert isinstance(gamma, float)
        assert gamma > 0  # Gamma is always positive
    
    def test_theta_calculation(self):
        """Test theta calculation."""
        theta = GreeksCalculator.theta(self.params)
        assert isinstance(theta, float)
        # Theta is typically negative for long positions
    
    def test_vega_calculation(self):
        """Test vega calculation."""
        vega = GreeksCalculator.vega(self.params)
        assert isinstance(vega, float)
        assert vega > 0  # Vega is always positive
    
    def test_rho_calculation(self):
        """Test rho calculation."""
        rho = GreeksCalculator.rho(self.params)
        assert isinstance(rho, float)
    
    def test_all_greeks(self):
        """Test all Greeks calculation."""
        greeks = GreeksCalculator.all_greeks(self.params)
        assert isinstance(greeks, dict)
        assert all(key in greeks for key in ['delta', 'gamma', 'theta', 'vega', 'rho'])
        assert all(isinstance(value, float) for value in greeks.values())


class TestMonteCarloPricer:
    """Test Monte Carlo pricing."""
    
    def setup_method(self):
        """Set up test parameters."""
        self.params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
        self.mc_pricer = MonteCarloPricer(n_simulations=10000, seed=42)
    
    def test_european_pricing(self):
        """Test European option pricing."""
        price = self.mc_pricer.price_european(self.params)
        assert isinstance(price, float)
        assert price > 0
    
    def test_american_pricing(self):
        """Test American option pricing."""
        american_params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="american"
        )
        price = self.mc_pricer.price_american(american_params)
        assert isinstance(price, float)
        assert price > 0
    
    def test_convergence(self):
        """Test Monte Carlo convergence."""
        # Test with different number of simulations
        prices = []
        for n_sims in [1000, 5000, 10000]:
            pricer = MonteCarloPricer(n_simulations=n_sims, seed=42)
            price = pricer.price_european(self.params)
            prices.append(price)
        
        # Prices should be reasonably close
        assert all(abs(p - prices[0]) < 1.0 for p in prices)


class TestImpliedVolatilityCalculator:
    """Test implied volatility calculation."""
    
    def setup_method(self):
        """Set up test parameters."""
        self.params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
    
    def test_implied_volatility_calculation(self):
        """Test implied volatility calculation."""
        # Calculate theoretical price
        theoretical_price = BlackScholesModel.price(self.params)
        
        # Calculate implied volatility
        iv = ImpliedVolatilityCalculator.calculate_implied_vol(
            theoretical_price, self.params
        )
        
        assert isinstance(iv, float)
        assert iv > 0
        assert abs(iv - self.params.sigma) < 0.01  # Should be close to original vol
    
    def test_invalid_market_price(self):
        """Test invalid market price."""
        with pytest.raises(ValueError):
            ImpliedVolatilityCalculator.calculate_implied_vol(
                -1.0, self.params
            )


class TestSyntheticDataGenerator:
    """Test synthetic data generation."""
    
    def setup_method(self):
        """Set up test generator."""
        self.generator = SyntheticDataGenerator(seed=42)
    
    def test_stock_price_generation(self):
        """Test stock price generation."""
        data = self.generator.generate_stock_prices(
            initial_price=100.0, n_days=252, volatility=0.2, drift=0.05
        )
        
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 252
        assert 'price' in data.columns
        assert 'returns' in data.columns
        assert all(data['price'] > 0)
    
    def test_option_chain_generation(self):
        """Test option chain generation."""
        strikes = [95, 100, 105]
        expirations = [datetime.now() + timedelta(days=30)]
        
        chain = self.generator.generate_option_chain(
            spot_price=100.0, strikes=strikes, expirations=expirations
        )
        
        assert isinstance(chain, pd.DataFrame)
        assert len(chain) == len(strikes) * len(expirations) * 2  # call and put
        assert all(col in chain.columns for col in ['symbol', 'option_type', 'strike', 'expiration'])
    
    def test_volatility_surface_generation(self):
        """Test volatility surface generation."""
        strikes = [95, 100, 105]
        expirations = [datetime.now() + timedelta(days=30)]
        
        surface = self.generator.generate_volatility_surface(
            strikes=strikes, expirations=expirations, spot_price=100.0
        )
        
        assert isinstance(surface, pd.DataFrame)
        assert len(surface) == len(strikes) * len(expirations)
        assert all(col in surface.columns for col in ['strike', 'expiration', 'implied_vol'])
        assert all(surface['implied_vol'] > 0)


class TestDataValidator:
    """Test data validation."""
    
    def test_option_chain_validation(self):
        """Test option chain validation."""
        # Valid chain
        valid_chain = pd.DataFrame({
            'symbol': ['SPY', 'SPY'],
            'option_type': ['call', 'put'],
            'strike': [100.0, 105.0],
            'expiration': [datetime.now() + timedelta(days=30)] * 2
        })
        
        errors = DataValidator.validate_option_chain(valid_chain)
        assert len(errors) == 0
        
        # Invalid chain
        invalid_chain = pd.DataFrame({
            'symbol': ['SPY', 'SPY'],
            'option_type': ['invalid', 'put'],
            'strike': [100.0, -105.0],
            'expiration': [datetime.now() + timedelta(days=30)] * 2
        })
        
        errors = DataValidator.validate_option_chain(invalid_chain)
        assert len(errors) > 0
    
    def test_volatility_surface_validation(self):
        """Test volatility surface validation."""
        # Valid surface
        valid_surface = pd.DataFrame({
            'strike': [100.0, 105.0],
            'expiration': [datetime.now() + timedelta(days=30)] * 2,
            'implied_vol': [0.2, 0.25]
        })
        
        errors = DataValidator.validate_volatility_surface(valid_surface)
        assert len(errors) == 0
        
        # Invalid surface
        invalid_surface = pd.DataFrame({
            'strike': [100.0, 105.0],
            'expiration': [datetime.now() + timedelta(days=30)] * 2,
            'implied_vol': [0.2, -0.25]
        })
        
        errors = DataValidator.validate_volatility_surface(invalid_surface)
        assert len(errors) > 0


class TestOptionsEvaluator:
    """Test options evaluation metrics."""
    
    def setup_method(self):
        """Set up test evaluator."""
        self.evaluator = OptionsEvaluator()
    
    def test_pricing_metrics_calculation(self):
        """Test pricing metrics calculation."""
        predicted = np.array([10.5, 12.3, 8.7, 15.2, 9.8])
        actual = np.array([10.2, 12.1, 8.9, 15.0, 9.5])
        
        metrics = self.evaluator.calculate_pricing_metrics(predicted, actual)
        
        assert isinstance(metrics, type(self.evaluator).__module__ + '.PricingMetrics')
        assert metrics.rmse > 0
        assert metrics.mae > 0
        assert metrics.mape > 0
        assert metrics.r2 is not None
    
    def test_greeks_metrics_calculation(self):
        """Test Greeks metrics calculation."""
        predicted_greeks = {
            'delta': np.array([0.5, 0.6, 0.4]),
            'gamma': np.array([0.01, 0.02, 0.015]),
            'theta': np.array([-0.1, -0.2, -0.15]),
            'vega': np.array([0.3, 0.4, 0.35]),
            'rho': np.array([0.1, 0.2, 0.15])
        }
        
        actual_greeks = {
            'delta': np.array([0.52, 0.58, 0.42]),
            'gamma': np.array([0.011, 0.019, 0.016]),
            'theta': np.array([-0.11, -0.19, -0.16]),
            'vega': np.array([0.31, 0.39, 0.36]),
            'rho': np.array([0.11, 0.19, 0.16])
        }
        
        metrics = self.evaluator.calculate_greeks_metrics(predicted_greeks, actual_greeks)
        
        assert isinstance(metrics, type(self.evaluator).__module__ + '.GreeksMetrics')
        assert all(hasattr(metrics, f'{greek}_rmse') for greek in ['delta', 'gamma', 'theta', 'vega', 'rho'])


class TestPutCallParity:
    """Test put-call parity functions."""
    
    def test_put_call_parity_call_price(self):
        """Test put-call parity call price calculation."""
        put_price = 5.0
        S, K, T, r = 100.0, 105.0, 1.0, 0.05
        
        call_price = put_call_parity_call_price(put_price, S, K, T, r)
        
        assert isinstance(call_price, float)
        assert call_price > 0
    
    def test_put_call_parity_put_price(self):
        """Test put-call parity put price calculation."""
        call_price = 8.0
        S, K, T, r = 100.0, 105.0, 1.0, 0.05
        
        put_price = put_call_parity_put_price(call_price, S, K, T, r)
        
        assert isinstance(put_price, float)
        assert put_price > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
