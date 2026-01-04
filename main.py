"""
Main script for Options Pricing Model

This script demonstrates the core functionality of the options pricing model
and serves as the main entry point for the application.

Author: AI Assistant
Date: 2024
License: MIT
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from models.options_pricing import (
    OptionParameters, BlackScholesModel, GreeksCalculator,
    MonteCarloPricer, ImpliedVolatilityCalculator
)
from data.synthetic_data import SyntheticDataGenerator
from evaluation.metrics import OptionsEvaluator, create_evaluation_report
from utils.helpers import setup_logging, Timer


def main():
    """Main function demonstrating options pricing capabilities."""
    
    # Set up logging
    logger = setup_logging("INFO")
    logger.info("Starting Options Pricing Model Demo")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    print("=" * 60)
    print("OPTIONS PRICING MODEL - RESEARCH DEMO")
    print("=" * 60)
    print()
    print("DISCLAIMER: This is for research and educational purposes only.")
    print("NOT intended for investment advice. May contain inaccuracies.")
    print()
    
    with Timer("Options Pricing Analysis"):
        
        # Example 1: Basic Black-Scholes pricing
        print("\n1. BASIC BLACK-SCHOLES PRICING")
        print("-" * 40)
        
        params = OptionParameters(
            S=100.0,      # Current stock price
            K=105.0,      # Strike price
            T=1.0,        # Time to expiration (1 year)
            r=0.05,       # Risk-free interest rate (5%)
            sigma=0.2,    # Volatility (20%)
            option_type="call",
            style="european"
        )
        
        # Calculate call option price
        call_price = BlackScholesModel.price(params)
        print(f"Call Option Price: ${call_price:.4f}")
        
        # Calculate put option price
        put_params = OptionParameters(
            S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.2,
            option_type="put", style="european"
        )
        put_price = BlackScholesModel.price(put_params)
        print(f"Put Option Price: ${put_price:.4f}")
        
        # Example 2: Greeks calculation
        print("\n2. GREEKS CALCULATION")
        print("-" * 40)
        
        greeks = GreeksCalculator.all_greeks(params)
        print(f"Delta:  {greeks['delta']:.4f}")
        print(f"Gamma:  {greeks['gamma']:.4f}")
        print(f"Theta:  {greeks['theta']:.4f}")
        print(f"Vega:   {greeks['vega']:.4f}")
        print(f"Rho:    {greeks['rho']:.4f}")
        
        # Example 3: Monte Carlo pricing
        print("\n3. MONTE CARLO PRICING")
        print("-" * 40)
        
        mc_pricer = MonteCarloPricer(n_simulations=100000, seed=42)
        mc_call_price = mc_pricer.price_european(params)
        print(f"Monte Carlo Call Price: ${mc_call_price:.4f}")
        
        # Compare with Black-Scholes
        price_diff = abs(call_price - mc_call_price)
        print(f"Difference from Black-Scholes: ${price_diff:.4f}")
        
        # Example 4: Implied volatility
        print("\n4. IMPLIED VOLATILITY CALCULATION")
        print("-" * 40)
        
        try:
            iv = ImpliedVolatilityCalculator.calculate_implied_vol(call_price, params)
            print(f"Implied Volatility: {iv:.4f}")
            print(f"Original Volatility: {params.sigma:.4f}")
            print(f"Difference: {abs(iv - params.sigma):.6f}")
        except ValueError as e:
            print(f"Error calculating implied volatility: {e}")
        
        # Example 5: Synthetic data generation
        print("\n5. SYNTHETIC DATA GENERATION")
        print("-" * 40)
        
        generator = SyntheticDataGenerator(seed=42)
        
        # Generate stock price data
        stock_data = generator.generate_stock_prices(
            initial_price=100.0,
            n_days=252,
            volatility=0.2,
            drift=0.05
        )
        
        print(f"Generated {len(stock_data)} days of stock price data")
        print(f"Final price: ${stock_data['price'].iloc[-1]:.2f}")
        print(f"Total return: {(stock_data['price'].iloc[-1] / stock_data['price'].iloc[0] - 1) * 100:.2f}%")
        
        # Generate option chain
        strikes = np.arange(95, 106, 5)
        expirations = [
            datetime.now() + timedelta(days=30),
            datetime.now() + timedelta(days=60),
            datetime.now() + timedelta(days=90)
        ]
        
        option_chain = generator.generate_option_chain(
            spot_price=100.0,
            strikes=strikes,
            expirations=expirations
        )
        
        print(f"Generated option chain with {len(option_chain)} contracts")
        
        # Example 6: Model evaluation
        print("\n6. MODEL EVALUATION")
        print("-" * 40)
        
        evaluator = OptionsEvaluator()
        
        # Generate test data
        test_params = []
        test_prices = []
        
        for strike in [95, 100, 105]:
            for vol in [0.15, 0.20, 0.25]:
                test_param = OptionParameters(
                    S=100.0, K=strike, T=1.0, r=0.05, sigma=vol,
                    option_type="call", style="european"
                )
                test_params.append(test_param)
                test_prices.append(BlackScholesModel.price(test_param))
        
        # Calculate pricing metrics
        predicted_prices = np.array(test_prices)
        actual_prices = np.array(test_prices)  # Using same prices for demo
        
        pricing_metrics = evaluator.calculate_pricing_metrics(
            predicted_prices, actual_prices
        )
        
        print(f"RMSE: {pricing_metrics.rmse:.4f}")
        print(f"MAE: {pricing_metrics.mae:.4f}")
        print(f"MAPE: {pricing_metrics.mape:.2f}%")
        print(f"R²: {pricing_metrics.r2:.4f}")
        
        # Example 7: Visualization
        print("\n7. GENERATING VISUALIZATIONS")
        print("-" * 40)
        
        # Create option price vs spot price plot
        spot_prices = np.linspace(80, 120, 100)
        option_prices = []
        
        for s in spot_prices:
            temp_params = OptionParameters(
                S=s, K=105.0, T=1.0, r=0.05, sigma=0.2,
                option_type="call", style="european"
            )
            price = BlackScholesModel.price(temp_params)
            option_prices.append(price)
        
        # Save plot
        plt.figure(figsize=(10, 6))
        plt.plot(spot_prices, option_prices, 'b-', linewidth=2, label='Call Option Price')
        
        # Add intrinsic value
        intrinsic = np.maximum(spot_prices - 105.0, 0)
        plt.plot(spot_prices, intrinsic, 'r--', linewidth=2, label='Intrinsic Value')
        
        plt.axvline(x=100, color='g', linestyle=':', alpha=0.7, label='Current Spot')
        plt.xlabel('Stock Price ($)')
        plt.ylabel('Option Price ($)')
        plt.title('European Call Option Pricing (Black-Scholes Model)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Ensure assets directory exists
        os.makedirs('assets', exist_ok=True)
        plt.savefig('assets/option_price_vs_spot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Saved option price vs spot price plot to assets/option_price_vs_spot.png")
        
        # Create Greeks plot
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Option Greeks vs Spot Price', fontsize=16)
        
        greek_names = ['delta', 'gamma', 'theta', 'vega', 'rho']
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (greek_name, color) in enumerate(zip(greek_names, colors)):
            row = i // 3
            col = i % 3
            
            greek_values = []
            for s in spot_prices:
                temp_params = OptionParameters(
                    S=s, K=105.0, T=1.0, r=0.05, sigma=0.2,
                    option_type="call", style="european"
                )
                greek_value = getattr(GreeksCalculator, greek_name)(temp_params)
                greek_values.append(greek_value)
            
            axes[row, col].plot(spot_prices, greek_values, color=color, linewidth=2)
            axes[row, col].set_title(f'{greek_name.capitalize()}')
            axes[row, col].set_xlabel('Stock Price ($)')
            axes[row, col].set_ylabel(f'{greek_name.capitalize()}')
            axes[row, col].grid(True, alpha=0.3)
        
        # Remove empty subplot
        axes[1, 2].remove()
        
        plt.tight_layout()
        plt.savefig('assets/greeks_vs_spot.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Saved Greeks vs spot price plot to assets/greeks_vs_spot.png")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print()
    print("Generated files:")
    print("- assets/option_price_vs_spot.png")
    print("- assets/greeks_vs_spot.png")
    print()
    print("To run the interactive demo:")
    print("streamlit run demo/app.py")
    print()
    print("To run tests:")
    print("pytest tests/ -v")
    print()
    print("Remember: This is for research and educational purposes only!")
    print("NOT intended for investment advice.")


if __name__ == "__main__":
    main()
