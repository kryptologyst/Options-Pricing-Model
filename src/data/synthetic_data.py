"""
Data Generation Module for Options Pricing

This module generates synthetic options data for testing and demonstration purposes.
Includes market data simulation, volatility surfaces, and option chains.

Author: AI Assistant
Date: 2024
License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings


@dataclass
class MarketData:
    """Market data structure for options pricing."""
    
    symbol: str
    timestamp: datetime
    spot_price: float
    risk_free_rate: float
    dividend_yield: float = 0.0
    
    def to_dict(self) -> Dict[str, Union[str, float, datetime]]:
        """Convert to dictionary."""
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp,
            "spot_price": self.spot_price,
            "risk_free_rate": self.risk_free_rate,
            "dividend_yield": self.dividend_yield
        }


@dataclass
class OptionContract:
    """Option contract specification."""
    
    symbol: str
    option_type: str  # "call" or "put"
    strike: float
    expiration: datetime
    style: str = "european"  # "european" or "american"
    
    def to_dict(self) -> Dict[str, Union[str, float, datetime]]:
        """Convert to dictionary."""
        return {
            "symbol": self.symbol,
            "option_type": self.option_type,
            "strike": self.strike,
            "expiration": self.expiration,
            "style": self.style
        }


class SyntheticDataGenerator:
    """Generate synthetic options and market data."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize synthetic data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
    
    def generate_stock_prices(self, 
                            initial_price: float = 100.0,
                            n_days: int = 252,
                            volatility: float = 0.2,
                            drift: float = 0.05,
                            start_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Generate synthetic stock price data using geometric Brownian motion.
        
        Args:
            initial_price: Initial stock price
            n_days: Number of trading days
            volatility: Annual volatility
            drift: Annual drift (risk-free rate)
            start_date: Start date for the series
            
        Returns:
            DataFrame with stock price data
        """
        if start_date is None:
            start_date = datetime.now() - timedelta(days=n_days)
        
        # Generate dates
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        # Generate random returns
        dt = 1/252  # Daily time step
        returns = np.random.normal(drift * dt, volatility * np.sqrt(dt), n_days)
        
        # Calculate cumulative returns and prices
        cumulative_returns = np.cumsum(returns)
        prices = initial_price * np.exp(cumulative_returns)
        
        # Create DataFrame
        df = pd.DataFrame({
            'date': dates,
            'price': prices,
            'returns': returns,
            'volatility': volatility
        })
        
        df.set_index('date', inplace=True)
        return df
    
    def generate_option_chain(self,
                            spot_price: float,
                            strikes: List[float],
                            expirations: List[datetime],
                            option_types: List[str] = ["call", "put"],
                            symbol: str = "SPY") -> pd.DataFrame:
        """
        Generate synthetic option chain data.
        
        Args:
            spot_price: Current spot price
            strikes: List of strike prices
            expirations: List of expiration dates
            option_types: List of option types
            symbol: Underlying symbol
            
        Returns:
            DataFrame with option chain data
        """
        contracts = []
        
        for strike in strikes:
            for expiration in expirations:
                for option_type in option_types:
                    contract = OptionContract(
                        symbol=symbol,
                        option_type=option_type,
                        strike=strike,
                        expiration=expiration
                    )
                    contracts.append(contract.to_dict())
        
        return pd.DataFrame(contracts)
    
    def generate_volatility_surface(self,
                                  strikes: List[float],
                                  expirations: List[datetime],
                                  spot_price: float = 100.0,
                                  base_vol: float = 0.2,
                                  vol_smile_strength: float = 0.1) -> pd.DataFrame:
        """
        Generate synthetic volatility surface with smile/skew.
        
        Args:
            strikes: List of strike prices
            expirations: List of expiration dates
            spot_price: Current spot price
            base_vol: Base volatility level
            vol_smile_strength: Strength of volatility smile
            
        Returns:
            DataFrame with volatility surface data
        """
        surface_data = []
        
        for strike in strikes:
            for expiration in expirations:
                # Calculate time to expiration
                time_to_exp = (expiration - datetime.now()).days / 365.0
                
                # Volatility smile: higher vol for OTM options
                moneyness = strike / spot_price
                vol_adjustment = vol_smile_strength * (moneyness - 1.0) ** 2
                
                # Term structure: longer expiration = higher vol
                term_adjustment = 0.05 * np.sqrt(time_to_exp)
                
                implied_vol = base_vol + vol_adjustment + term_adjustment
                implied_vol = max(implied_vol, 0.01)  # Minimum vol
                
                surface_data.append({
                    'strike': strike,
                    'expiration': expiration,
                    'time_to_exp': time_to_exp,
                    'moneyness': moneyness,
                    'implied_vol': implied_vol
                })
        
        return pd.DataFrame(surface_data)
    
    def generate_market_data(self,
                           symbols: List[str],
                           n_days: int = 252,
                           base_price: float = 100.0) -> pd.DataFrame:
        """
        Generate synthetic market data for multiple symbols.
        
        Args:
            symbols: List of symbols to generate data for
            n_days: Number of trading days
            base_price: Base price level
            
        Returns:
            DataFrame with market data
        """
        all_data = []
        
        for symbol in symbols:
            # Generate different volatilities and drifts for each symbol
            volatility = np.random.uniform(0.15, 0.35)
            drift = np.random.uniform(0.02, 0.08)
            
            price_data = self.generate_stock_prices(
                initial_price=base_price,
                n_days=n_days,
                volatility=volatility,
                drift=drift
            )
            
            price_data['symbol'] = symbol
            all_data.append(price_data)
        
        return pd.concat(all_data, ignore_index=False)
    
    def generate_historical_options_data(self,
                                       spot_prices: pd.DataFrame,
                                       option_chain: pd.DataFrame,
                                       base_vol: float = 0.2) -> pd.DataFrame:
        """
        Generate historical options data based on spot price movements.
        
        Args:
            spot_prices: Historical spot price data
            option_chain: Option chain specification
            base_vol: Base volatility level
            
        Returns:
            DataFrame with historical options data
        """
        options_data = []
        
        for _, spot_row in spot_prices.iterrows():
            for _, option_row in option_chain.iterrows():
                # Calculate time to expiration
                time_to_exp = (option_row['expiration'] - spot_row.name).days / 365.0
                
                if time_to_exp <= 0:
                    continue
                
                # Add some randomness to volatility
                vol_adjustment = np.random.normal(0, 0.05)
                implied_vol = max(base_vol + vol_adjustment, 0.01)
                
                # Add some bid-ask spread
                mid_price = np.random.uniform(0.5, 2.0)  # Placeholder
                bid_price = mid_price * 0.95
                ask_price = mid_price * 1.05
                
                options_data.append({
                    'timestamp': spot_row.name,
                    'symbol': spot_row['symbol'],
                    'spot_price': spot_row['price'],
                    'option_type': option_row['option_type'],
                    'strike': option_row['strike'],
                    'expiration': option_row['expiration'],
                    'time_to_exp': time_to_exp,
                    'implied_vol': implied_vol,
                    'bid_price': bid_price,
                    'ask_price': ask_price,
                    'mid_price': mid_price,
                    'volume': np.random.randint(0, 1000),
                    'open_interest': np.random.randint(0, 10000)
                })
        
        return pd.DataFrame(options_data)


class DataValidator:
    """Validate generated data for consistency and realism."""
    
    @staticmethod
    def validate_option_chain(option_chain: pd.DataFrame) -> List[str]:
        """
        Validate option chain data.
        
        Args:
            option_chain: Option chain DataFrame
            
        Returns:
            List of validation errors
        """
        errors = []
        
        # Check required columns
        required_cols = ['symbol', 'option_type', 'strike', 'expiration']
        for col in required_cols:
            if col not in option_chain.columns:
                errors.append(f"Missing required column: {col}")
        
        # Check option types
        if 'option_type' in option_chain.columns:
            invalid_types = option_chain[~option_chain['option_type'].isin(['call', 'put'])]
            if not invalid_types.empty:
                errors.append("Invalid option types found")
        
        # Check strikes are positive
        if 'strike' in option_chain.columns:
            if (option_chain['strike'] <= 0).any():
                errors.append("Non-positive strike prices found")
        
        return errors
    
    @staticmethod
    def validate_volatility_surface(surface: pd.DataFrame) -> List[str]:
        """
        Validate volatility surface data.
        
        Args:
            surface: Volatility surface DataFrame
            
        Returns:
            List of validation errors
        """
        errors = []
        
        # Check required columns
        required_cols = ['strike', 'expiration', 'implied_vol']
        for col in required_cols:
            if col not in surface.columns:
                errors.append(f"Missing required column: {col}")
        
        # Check implied volatilities are positive
        if 'implied_vol' in surface.columns:
            if (surface['implied_vol'] <= 0).any():
                errors.append("Non-positive implied volatilities found")
        
        return errors


def create_sample_dataset() -> Dict[str, pd.DataFrame]:
    """
    Create a complete sample dataset for options pricing.
    
    Returns:
        Dictionary containing various data components
    """
    generator = SyntheticDataGenerator(seed=42)
    
    # Generate stock price data
    stock_data = generator.generate_stock_prices(
        initial_price=100.0,
        n_days=252,
        volatility=0.2,
        drift=0.05
    )
    
    # Generate option chain
    strikes = np.arange(80, 121, 5)
    expirations = [
        datetime.now() + timedelta(days=30),
        datetime.now() + timedelta(days=60),
        datetime.now() + timedelta(days=90),
        datetime.now() + timedelta(days=180)
    ]
    
    option_chain = generator.generate_option_chain(
        spot_price=100.0,
        strikes=strikes,
        expirations=expirations
    )
    
    # Generate volatility surface
    vol_surface = generator.generate_volatility_surface(
        strikes=strikes,
        expirations=expirations,
        spot_price=100.0
    )
    
    # Generate historical options data
    historical_options = generator.generate_historical_options_data(
        spot_prices=stock_data.reset_index().rename(columns={'date': 'timestamp', 'price': 'price'}).assign(symbol='SPY'),
        option_chain=option_chain
    )
    
    return {
        'stock_data': stock_data,
        'option_chain': option_chain,
        'volatility_surface': vol_surface,
        'historical_options': historical_options
    }


if __name__ == "__main__":
    # Generate sample data
    sample_data = create_sample_dataset()
    
    print("Generated sample dataset:")
    for name, df in sample_data.items():
        print(f"\n{name}:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(df.head())
    
    # Validate data
    validator = DataValidator()
    chain_errors = validator.validate_option_chain(sample_data['option_chain'])
    surface_errors = validator.validate_volatility_surface(sample_data['volatility_surface'])
    
    if chain_errors:
        print(f"\nOption chain validation errors: {chain_errors}")
    if surface_errors:
        print(f"\nVolatility surface validation errors: {surface_errors}")
    
    if not chain_errors and not surface_errors:
        print("\nAll data validation passed!")
