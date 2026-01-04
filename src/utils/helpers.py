"""
Utility functions for Options Pricing Model

This module contains common utility functions used across the project.

Author: AI Assistant
Date: 2024
License: MIT
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Any
from datetime import datetime, timedelta
import logging
import warnings
from pathlib import Path


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger("options_pricing")
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def validate_numeric_input(value: Any, name: str, min_val: Optional[float] = None, 
                         max_val: Optional[float] = None) -> float:
    """
    Validate and convert numeric input.
    
    Args:
        value: Input value to validate
        name: Name of the parameter for error messages
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        
    Returns:
        Validated float value
        
    Raises:
        ValueError: If validation fails
    """
    try:
        float_val = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} must be a numeric value")
    
    if min_val is not None and float_val < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    
    if max_val is not None and float_val > max_val:
        raise ValueError(f"{name} must be <= {max_val}")
    
    return float_val


def calculate_moneyness(spot_price: float, strike_price: float) -> float:
    """
    Calculate moneyness ratio (S/K).
    
    Args:
        spot_price: Current spot price
        strike_price: Strike price
        
    Returns:
        Moneyness ratio
    """
    if strike_price <= 0:
        raise ValueError("Strike price must be positive")
    
    return spot_price / strike_price


def classify_option_moneyness(moneyness: float) -> str:
    """
    Classify option moneyness.
    
    Args:
        moneyness: Moneyness ratio (S/K)
        
    Returns:
        Moneyness classification
    """
    if moneyness > 1.05:
        return "Deep ITM"
    elif moneyness > 1.02:
        return "ITM"
    elif moneyness > 0.98:
        return "ATM"
    elif moneyness > 0.95:
        return "OTM"
    else:
        return "Deep OTM"


def calculate_time_decay_factor(time_to_expiry: float, volatility: float) -> float:
    """
    Calculate time decay factor for options.
    
    Args:
        time_to_expiry: Time to expiry in years
        volatility: Annual volatility
        
    Returns:
        Time decay factor
    """
    if time_to_expiry <= 0:
        return 0.0
    
    return volatility * np.sqrt(time_to_expiry)


def calculate_leverage(delta: float, spot_price: float, option_price: float) -> float:
    """
    Calculate option leverage.
    
    Args:
        delta: Option delta
        spot_price: Current spot price
        option_price: Current option price
        
    Returns:
        Leverage ratio
    """
    if option_price <= 0:
        raise ValueError("Option price must be positive")
    
    return delta * spot_price / option_price


def calculate_breakeven_price(strike_price: float, option_price: float, 
                           option_type: str) -> float:
    """
    Calculate breakeven price for an option.
    
    Args:
        strike_price: Strike price
        option_price: Option price paid
        option_type: "call" or "put"
        
    Returns:
        Breakeven price
    """
    if option_type == "call":
        return strike_price + option_price
    elif option_type == "put":
        return strike_price - option_price
    else:
        raise ValueError("Option type must be 'call' or 'put'")


def calculate_profit_loss(spot_price: float, strike_price: float, 
                        option_price: float, option_type: str, 
                        quantity: int = 1) -> float:
    """
    Calculate profit/loss for an option position.
    
    Args:
        spot_price: Current spot price
        strike_price: Strike price
        option_price: Option price paid
        option_type: "call" or "put"
        quantity: Number of contracts
        
    Returns:
        Profit/loss amount
    """
    if option_type == "call":
        intrinsic_value = max(spot_price - strike_price, 0)
    elif option_type == "put":
        intrinsic_value = max(strike_price - spot_price, 0)
    else:
        raise ValueError("Option type must be 'call' or 'put'")
    
    return (intrinsic_value - option_price) * quantity


def calculate_implied_probability(delta: float, option_type: str) -> float:
    """
    Calculate implied probability of finishing in the money.
    
    Args:
        delta: Option delta
        option_type: "call" or "put"
        
    Returns:
        Implied probability
    """
    if option_type == "call":
        return delta
    elif option_type == "put":
        return 1 - delta
    else:
        raise ValueError("Option type must be 'call' or 'put'")


def format_currency(amount: float, currency: str = "USD") -> str:
    """
    Format currency amount for display.
    
    Args:
        amount: Amount to format
        currency: Currency code
        
    Returns:
        Formatted currency string
    """
    if currency == "USD":
        return f"${amount:,.2f}"
    else:
        return f"{amount:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format percentage for display.
    
    Args:
        value: Value to format as percentage
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"


def create_date_range(start_date: datetime, end_date: datetime, 
                     freq: str = "D") -> pd.DatetimeIndex:
    """
    Create date range for analysis.
    
    Args:
        start_date: Start date
        end_date: End date
        freq: Frequency string
        
    Returns:
        DatetimeIndex
    """
    return pd.date_range(start=start_date, end=end_date, freq=freq)


def calculate_trading_days(start_date: datetime, end_date: datetime) -> int:
    """
    Calculate number of trading days between dates.
    
    Args:
        start_date: Start date
        end_date: End date
        
    Returns:
        Number of trading days
    """
    # Simple implementation - excludes weekends
    # In practice, you might want to exclude holidays too
    date_range = pd.date_range(start=start_date, end=end_date, freq='B')
    return len(date_range)


def safe_divide(numerator: float, denominator: float, 
               default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator
        denominator: Denominator
        default: Default value if division by zero
        
    Returns:
        Division result or default
    """
    if abs(denominator) < 1e-10:
        return default
    return numerator / denominator


def clip_values(values: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Clip values to specified range.
    
    Args:
        values: Array of values
        min_val: Minimum value
        max_val: Maximum value
        
    Returns:
        Clipped array
    """
    return np.clip(values, min_val, max_val)


def calculate_rolling_statistics(data: pd.Series, window: int, 
                               stat: str = "mean") -> pd.Series:
    """
    Calculate rolling statistics.
    
    Args:
        data: Time series data
        window: Rolling window size
        stat: Statistic to calculate
        
    Returns:
        Rolling statistics series
    """
    if stat == "mean":
        return data.rolling(window=window).mean()
    elif stat == "std":
        return data.rolling(window=window).std()
    elif stat == "min":
        return data.rolling(window=window).min()
    elif stat == "max":
        return data.rolling(window=window).max()
    else:
        raise ValueError(f"Unknown statistic: {stat}")


def ensure_directory_exists(path: Union[str, Path]) -> None:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)


def save_dataframe_to_csv(df: pd.DataFrame, filepath: Union[str, Path], 
                         index: bool = True) -> None:
    """
    Save DataFrame to CSV with error handling.
    
    Args:
        df: DataFrame to save
        filepath: Output file path
        index: Whether to include index
    """
    try:
        ensure_directory_exists(Path(filepath).parent)
        df.to_csv(filepath, index=index)
    except Exception as e:
        raise IOError(f"Failed to save DataFrame to {filepath}: {e}")


def load_dataframe_from_csv(filepath: Union[str, Path], 
                           index_col: Optional[str] = None) -> pd.DataFrame:
    """
    Load DataFrame from CSV with error handling.
    
    Args:
        filepath: Input file path
        index_col: Column to use as index
        
    Returns:
        Loaded DataFrame
    """
    try:
        return pd.read_csv(filepath, index_col=index_col)
    except Exception as e:
        raise IOError(f"Failed to load DataFrame from {filepath}: {e}")


def suppress_warnings():
    """Suppress common warnings for cleaner output."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    np.seterr(all='ignore')


def enable_warnings():
    """Re-enable warnings."""
    warnings.resetwarnings()
    np.seterr(all='warn')


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        print(f"{self.name} completed in {duration:.4f} seconds")
    
    @property
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        
        end_time = self.end_time or datetime.now()
        return (end_time - self.start_time).total_seconds()


if __name__ == "__main__":
    # Example usage
    logger = setup_logging("INFO")
    logger.info("Utility functions loaded successfully")
    
    # Test some functions
    moneyness = calculate_moneyness(100.0, 105.0)
    print(f"Moneyness: {moneyness:.4f}")
    print(f"Classification: {classify_option_moneyness(moneyness)}")
    
    leverage = calculate_leverage(0.5, 100.0, 5.0)
    print(f"Leverage: {leverage:.2f}")
    
    # Test timer
    with Timer("Test operation"):
        import time
        time.sleep(0.1)
