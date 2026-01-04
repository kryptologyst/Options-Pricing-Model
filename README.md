# Options Pricing Model

A comprehensive options pricing framework implementing Black-Scholes, Monte Carlo simulation, Greeks calculation, and volatility surface modeling for research and educational purposes.

## DISCLAIMER

**IMPORTANT: This software is for research and educational purposes only. It is NOT intended for investment advice and may contain inaccuracies. Past performance does not guarantee future results. Always consult with a qualified financial advisor before making investment decisions.**

## Features

- **Black-Scholes Model**: Complete implementation with European call/put options
- **Monte Carlo Simulation**: European and American options pricing with configurable parameters
- **Greeks Calculation**: Delta, Gamma, Theta, Vega, and Rho with analytical formulas
- **Implied Volatility**: Newton-Raphson method for volatility surface calibration
- **Synthetic Data Generation**: Realistic options data for testing and demonstration
- **Comprehensive Evaluation**: Pricing accuracy, Greeks accuracy, and risk metrics
- **Interactive Demo**: Streamlit web application with real-time visualization
- **Modern Architecture**: Type hints, comprehensive testing, and production-ready structure

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Options-Pricing-Model.git
cd Options-Pricing-Model
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the interactive demo:
```bash
streamlit run demo/app.py
```

### Basic Usage

```python
from src.models.options_pricing import OptionParameters, BlackScholesModel, GreeksCalculator

# Define option parameters
params = OptionParameters(
    S=100.0,      # Spot price
    K=105.0,      # Strike price
    T=1.0,        # Time to expiry (years)
    r=0.05,       # Risk-free rate
    sigma=0.2,    # Volatility
    option_type="call",
    style="european"
)

# Calculate option price
price = BlackScholesModel.price(params)
print(f"Option Price: ${price:.4f}")

# Calculate Greeks
greeks = GreeksCalculator.all_greeks(params)
print(f"Delta: {greeks['delta']:.4f}")
print(f"Gamma: {greeks['gamma']:.4f}")
print(f"Theta: {greeks['theta']:.4f}")
print(f"Vega: {greeks['vega']:.4f}")
print(f"Rho: {greeks['rho']:.4f}")
```

## Project Structure

```
0490_Options_Pricing_Model/
├── src/
│   ├── models/
│   │   └── options_pricing.py      # Core pricing models
│   ├── data/
│   │   └── synthetic_data.py        # Data generation
│   ├── evaluation/
│   │   └── metrics.py               # Evaluation metrics
│   └── utils/                       # Utility functions
├── demo/
│   └── app.py                       # Streamlit demo
├── configs/
│   └── config.yaml                  # Configuration
├── tests/
│   └── test_options_pricing.py      # Test suite
├── data/                            # Data storage
├── assets/                          # Generated assets
├── logs/                            # Log files
├── requirements.txt                 # Dependencies
├── .gitignore                       # Git ignore rules
└── README.md                        # This file
```

## Models Implemented

### Black-Scholes Model
- European call and put options
- Analytical Greeks calculation
- Put-call parity validation
- Edge case handling (expiration, zero volatility)

### Monte Carlo Simulation
- European options with geometric Brownian motion
- American options with Longstaff-Schwartz method
- Configurable simulation parameters
- Convergence analysis

### Greeks Calculation
- **Delta**: Price sensitivity to underlying asset
- **Gamma**: Delta sensitivity to underlying asset
- **Theta**: Time decay
- **Vega**: Volatility sensitivity
- **Rho**: Interest rate sensitivity

### Implied Volatility
- Newton-Raphson optimization
- Convergence validation
- Error handling for edge cases

## Data Generation

The framework includes comprehensive synthetic data generation:

- **Stock Price Simulation**: Geometric Brownian motion with configurable parameters
- **Option Chain Generation**: Multiple strikes and expirations
- **Volatility Surface**: Realistic smile/skew patterns
- **Historical Options Data**: Time series with bid-ask spreads and volume

## Evaluation Metrics

### Pricing Accuracy
- Root Mean Square Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)
- R-squared coefficient
- Maximum and standard errors

### Greeks Accuracy
- Individual Greeks RMSE
- Convergence analysis
- Sensitivity validation

### Risk Metrics
- Arbitrage violation detection
- Volatility surface smoothness
- Butterfly spread validation
- Calendar spread validation

## Interactive Demo

The Streamlit demo provides:

- **Real-time Pricing**: Adjust parameters and see immediate results
- **Visualization**: Interactive charts for price curves, Greeks, and volatility surfaces
- **Monte Carlo Analysis**: Convergence plots and simulation statistics
- **Risk Analysis**: Moneyness, leverage, and time value calculations

### Demo Features
- Parameter sliders for all option inputs
- Multiple visualization tabs
- Real-time Greeks calculation
- Monte Carlo convergence analysis
- Volatility surface 3D visualization

## Configuration

The system uses YAML configuration for:
- Model parameters and precision settings
- Data generation parameters
- Evaluation thresholds
- Risk management limits
- Visualization settings

## Testing

Comprehensive test suite covering:
- Parameter validation
- Model accuracy
- Edge cases
- Data generation
- Evaluation metrics

Run tests with:
```bash
pytest tests/ -v
```

## Dependencies

### Core Dependencies
- `numpy>=1.24.0` - Numerical computing
- `pandas>=2.0.0` - Data manipulation
- `scipy>=1.10.0` - Scientific computing
- `scikit-learn>=1.3.0` - Machine learning utilities

### Visualization
- `matplotlib>=3.7.0` - Static plotting
- `plotly>=5.15.0` - Interactive plotting
- `streamlit>=1.25.0` - Web application

### Optional Dependencies
- `torch>=2.0.0` - Deep learning (for advanced models)
- `xgboost>=1.7.0` - Gradient boosting
- `numba>=0.57.0` - JIT compilation for performance

## Performance Considerations

- **Monte Carlo Simulations**: Configurable from 1K to 1M simulations
- **Vectorized Operations**: NumPy-based for optimal performance
- **Memory Management**: Efficient data structures and lazy evaluation
- **Parallel Processing**: Support for multi-core Monte Carlo simulations

## Risk Management

Built-in risk management features:
- Parameter validation and bounds checking
- Arbitrage detection in volatility surfaces
- Position size limits
- Transaction cost modeling
- Stress testing capabilities

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Academic References

- Black, F., & Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy, 81(3), 637-654.
- Hull, J. C. (2018). Options, futures, and other derivatives. Pearson.
- Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American options by simulation: a simple least-squares approach. The Review of Financial Studies, 14(1), 113-147.

## Support

For questions, issues, or contributions, please:
1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed information

## Changelog

### Version 1.0.0
- Initial release with Black-Scholes implementation
- Monte Carlo simulation for European and American options
- Complete Greeks calculation
- Synthetic data generation
- Interactive Streamlit demo
- Comprehensive test suite
- Production-ready architecture

---

**Remember: This software is for research and educational purposes only. Not for investment advice.**
# Options-Pricing-Model
