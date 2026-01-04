#!/usr/bin/env python3
"""
Quick test script to verify the options pricing model installation and functionality.

This script performs basic tests to ensure all components are working correctly.

Author: AI Assistant
Date: 2024
License: MIT
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported successfully."""
    print("Testing imports...")
    
    try:
        from models.options_pricing import OptionParameters, BlackScholesModel, GreeksCalculator
        print("✓ Core models imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import core models: {e}")
        return False
    
    try:
        from data.synthetic_data import SyntheticDataGenerator
        print("✓ Data generation imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import data generation: {e}")
        return False
    
    try:
        from evaluation.metrics import OptionsEvaluator
        print("✓ Evaluation metrics imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import evaluation: {e}")
        return False
    
    try:
        from utils.helpers import setup_logging
        print("✓ Utilities imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import utilities: {e}")
        return False
    
    return True


def test_basic_functionality():
    """Test basic options pricing functionality."""
    print("\nTesting basic functionality...")
    
    try:
        from models.options_pricing import OptionParameters, BlackScholesModel, GreeksCalculator
        
        # Test option parameters
        params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="call", style="european"
        )
        print("✓ Option parameters created successfully")
        
        # Test Black-Scholes pricing
        price = BlackScholesModel.price(params)
        assert price > 0, "Option price should be positive"
        print(f"✓ Black-Scholes pricing: ${price:.4f}")
        
        # Test Greeks calculation
        greeks = GreeksCalculator.all_greeks(params)
        assert len(greeks) == 5, "Should calculate all 5 Greeks"
        print(f"✓ Greeks calculated: Delta={greeks['delta']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False


def test_data_generation():
    """Test synthetic data generation."""
    print("\nTesting data generation...")
    
    try:
        from data.synthetic_data import SyntheticDataGenerator
        import numpy as np
        
        generator = SyntheticDataGenerator(seed=42)
        
        # Test stock price generation
        stock_data = generator.generate_stock_prices(
            initial_price=100.0, n_days=10, volatility=0.2, drift=0.05
        )
        assert len(stock_data) == 10, "Should generate correct number of days"
        print("✓ Stock price data generated successfully")
        
        # Test option chain generation
        from datetime import datetime, timedelta
        strikes = [95, 100, 105]
        expirations = [datetime.now() + timedelta(days=30)]
        
        option_chain = generator.generate_option_chain(
            spot_price=100.0, strikes=strikes, expirations=expirations
        )
        assert len(option_chain) == 6, "Should generate call and put for each strike"
        print("✓ Option chain generated successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Data generation test failed: {e}")
        return False


def test_evaluation():
    """Test evaluation metrics."""
    print("\nTesting evaluation metrics...")
    
    try:
        from evaluation.metrics import OptionsEvaluator
        import numpy as np
        
        evaluator = OptionsEvaluator()
        
        # Test pricing metrics
        predicted = np.array([10.5, 12.3, 8.7])
        actual = np.array([10.2, 12.1, 8.9])
        
        metrics = evaluator.calculate_pricing_metrics(predicted, actual)
        assert metrics.rmse > 0, "RMSE should be positive"
        print(f"✓ Pricing metrics calculated: RMSE={metrics.rmse:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Evaluation test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 50)
    print("OPTIONS PRICING MODEL - INSTALLATION TEST")
    print("=" * 50)
    print()
    print("DISCLAIMER: This is for research and educational purposes only.")
    print("NOT intended for investment advice.")
    print()
    
    all_tests_passed = True
    
    # Run tests
    tests = [
        test_imports,
        test_basic_functionality,
        test_data_generation,
        test_evaluation
    ]
    
    for test in tests:
        if not test():
            all_tests_passed = False
    
    print("\n" + "=" * 50)
    if all_tests_passed:
        print("✓ ALL TESTS PASSED!")
        print("The options pricing model is ready to use.")
        print()
        print("Next steps:")
        print("1. Run the main demo: python main.py")
        print("2. Launch interactive demo: streamlit run demo/app.py")
        print("3. Run full test suite: pytest tests/ -v")
    else:
        print("✗ SOME TESTS FAILED!")
        print("Please check the error messages above and fix any issues.")
    
    print("=" * 50)


if __name__ == "__main__":
    main()
