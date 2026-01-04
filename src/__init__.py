"""
Options Pricing Model Package

A comprehensive options pricing framework for research and educational purposes.

Author: AI Assistant
Date: 2024
License: MIT
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__license__ = "MIT"

# Import main classes for easy access
from .models.options_pricing import (
    OptionParameters,
    BlackScholesModel,
    GreeksCalculator,
    MonteCarloPricer,
    ImpliedVolatilityCalculator
)

from .data.synthetic_data import (
    SyntheticDataGenerator,
    DataValidator
)

from .evaluation.metrics import (
    OptionsEvaluator,
    VolatilitySurfaceEvaluator,
    BacktestingEvaluator
)

from .utils.helpers import (
    setup_logging,
    calculate_moneyness,
    calculate_leverage,
    Timer
)

__all__ = [
    # Models
    "OptionParameters",
    "BlackScholesModel", 
    "GreeksCalculator",
    "MonteCarloPricer",
    "ImpliedVolatilityCalculator",
    
    # Data
    "SyntheticDataGenerator",
    "DataValidator",
    
    # Evaluation
    "OptionsEvaluator",
    "VolatilitySurfaceEvaluator", 
    "BacktestingEvaluator",
    
    # Utils
    "setup_logging",
    "calculate_moneyness",
    "calculate_leverage",
    "Timer"
]
