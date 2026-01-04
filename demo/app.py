"""
Streamlit Demo for Options Pricing Model

Interactive web application for options pricing, Greeks calculation,
and volatility surface visualization.

Author: AI Assistant
Date: 2024
License: MIT
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.models.options_pricing import (
    OptionParameters, BlackScholesModel, GreeksCalculator, 
    MonteCarloPricer, ImpliedVolatilityCalculator
)
from src.data.synthetic_data import SyntheticDataGenerator
from src.evaluation.metrics import OptionsEvaluator


# Page configuration
st.set_page_config(
    page_title="Options Pricing Model",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin-bottom: 2rem;
        color: #856404;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">Options Pricing Model Demo</h1>', unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <strong>DISCLAIMER:</strong> This is a research and educational demonstration only. 
    This model is not intended for investment advice and may contain inaccuracies. 
    Past performance does not guarantee future results. Always consult with a qualified 
    financial advisor before making investment decisions.
</div>
""", unsafe_allow_html=True)

# Sidebar for input parameters
st.sidebar.header("Option Parameters")

# Basic parameters
spot_price = st.sidebar.number_input(
    "Spot Price (S)", 
    min_value=1.0, 
    max_value=1000.0, 
    value=100.0, 
    step=1.0,
    help="Current price of the underlying asset"
)

strike_price = st.sidebar.number_input(
    "Strike Price (K)", 
    min_value=1.0, 
    max_value=1000.0, 
    value=105.0, 
    step=1.0,
    help="Strike price of the option"
)

time_to_expiry = st.sidebar.number_input(
    "Time to Expiry (T)", 
    min_value=0.01, 
    max_value=5.0, 
    value=1.0, 
    step=0.1,
    help="Time to expiration in years"
)

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (r)", 
    min_value=0.0, 
    max_value=0.2, 
    value=0.05, 
    step=0.001,
    format="%.3f",
    help="Risk-free interest rate"
)

volatility = st.sidebar.number_input(
    "Volatility (σ)", 
    min_value=0.01, 
    max_value=1.0, 
    value=0.2, 
    step=0.01,
    format="%.3f",
    help="Annual volatility of the underlying asset"
)

option_type = st.sidebar.selectbox(
    "Option Type", 
    ["call", "put"],
    help="Type of option (call or put)"
)

option_style = st.sidebar.selectbox(
    "Option Style", 
    ["european", "american"],
    help="Style of option (European or American)"
)

# Advanced parameters
st.sidebar.header("Advanced Parameters")

monte_carlo_sims = st.sidebar.number_input(
    "Monte Carlo Simulations", 
    min_value=1000, 
    max_value=1000000, 
    value=100000, 
    step=10000,
    help="Number of Monte Carlo simulations"
)

# Create option parameters
try:
    params = OptionParameters(
        S=spot_price,
        K=strike_price,
        T=time_to_expiry,
        r=risk_free_rate,
        sigma=volatility,
        option_type=option_type,
        style=option_style
    )
    
    # Calculate option price using Black-Scholes
    bs_price = BlackScholesModel.price(params)
    
    # Calculate Greeks
    greeks = GreeksCalculator.all_greeks(params)
    
    # Monte Carlo pricing
    mc_pricer = MonteCarloPricer(n_simulations=monte_carlo_sims, seed=42)
    if option_style == "european":
        mc_price = mc_pricer.price_european(params)
    else:
        mc_price = mc_pricer.price_american(params)
    
    # Main content area
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Black-Scholes Price", f"${bs_price:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Monte Carlo Price", f"${mc_price:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        price_diff = abs(bs_price - mc_price)
        st.metric("Price Difference", f"${price_diff:.4f}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Greeks display
    st.header("Option Greeks")
    
    greeks_col1, greeks_col2, greeks_col3, greeks_col4, greeks_col5 = st.columns(5)
    
    with greeks_col1:
        st.metric("Delta", f"{greeks['delta']:.4f}")
    with greeks_col2:
        st.metric("Gamma", f"{greeks['gamma']:.4f}")
    with greeks_col3:
        st.metric("Theta", f"{greeks['theta']:.4f}")
    with greeks_col4:
        st.metric("Vega", f"{greeks['vega']:.4f}")
    with greeks_col5:
        st.metric("Rho", f"{greeks['rho']:.4f}")
    
    # Visualization tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Price vs Spot", "Greeks Analysis", "Volatility Surface", "Monte Carlo Analysis"])
    
    with tab1:
        st.header("Option Price vs Spot Price")
        
        # Generate spot price range
        spot_range = np.linspace(spot_price * 0.5, spot_price * 1.5, 100)
        option_prices = []
        
        for s in spot_range:
            temp_params = OptionParameters(
                S=s, K=strike_price, T=time_to_expiry, 
                r=risk_free_rate, sigma=volatility, 
                option_type=option_type, style=option_style
            )
            price = BlackScholesModel.price(temp_params)
            option_prices.append(price)
        
        # Create plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=spot_range, 
            y=option_prices, 
            mode='lines',
            name=f'{option_type.capitalize()} Option Price',
            line=dict(color='blue', width=2)
        ))
        
        # Add intrinsic value line
        if option_type == "call":
            intrinsic = np.maximum(spot_range - strike_price, 0)
        else:
            intrinsic = np.maximum(strike_price - spot_range, 0)
        
        fig.add_trace(go.Scatter(
            x=spot_range, 
            y=intrinsic, 
            mode='lines',
            name='Intrinsic Value',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        # Add current spot price marker
        fig.add_vline(x=spot_price, line_dash="dot", line_color="green", 
                     annotation_text=f"Current Spot: ${spot_price}")
        
        fig.update_layout(
            title=f"{option_type.capitalize()} Option Price vs Spot Price",
            xaxis_title="Spot Price ($)",
            yaxis_title="Option Price ($)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.header("Greeks Analysis")
        
        # Greeks vs spot price
        spot_range = np.linspace(spot_price * 0.5, spot_price * 1.5, 100)
        greeks_data = {'spot': spot_range}
        
        for greek_name in ['delta', 'gamma', 'theta', 'vega', 'rho']:
            greek_values = []
            for s in spot_range:
                temp_params = OptionParameters(
                    S=s, K=strike_price, T=time_to_expiry, 
                    r=risk_free_rate, sigma=volatility, 
                    option_type=option_type, style=option_style
                )
                greek_value = getattr(GreeksCalculator, greek_name)(temp_params)
                greek_values.append(greek_value)
            greeks_data[greek_name] = greek_values
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['Delta', 'Gamma', 'Theta', 'Vega', 'Rho'],
            vertical_spacing=0.1
        )
        
        greek_names = ['delta', 'gamma', 'theta', 'vega', 'rho']
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (greek_name, color) in enumerate(zip(greek_names, colors)):
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            fig.add_trace(
                go.Scatter(
                    x=spot_range, 
                    y=greeks_data[greek_name], 
                    mode='lines',
                    name=greek_name.capitalize(),
                    line=dict(color=color, width=2)
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title="Greeks vs Spot Price",
            height=800,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Volatility Surface")
        
        # Generate synthetic volatility surface
        generator = SyntheticDataGenerator(seed=42)
        
        strikes = np.arange(80, 121, 5)
        expirations = [
            datetime.now() + timedelta(days=30),
            datetime.now() + timedelta(days=60),
            datetime.now() + timedelta(days=90),
            datetime.now() + timedelta(days=180)
        ]
        
        vol_surface = generator.generate_volatility_surface(
            strikes=strikes,
            expirations=expirations,
            spot_price=spot_price,
            base_vol=volatility
        )
        
        # Create 3D surface plot
        fig = go.Figure(data=[
            go.Surface(
                x=vol_surface['strike'].values.reshape(-1, len(strikes)),
                y=vol_surface['time_to_exp'].values.reshape(-1, len(strikes)),
                z=vol_surface['implied_vol'].values.reshape(-1, len(strikes)),
                colorscale='Viridis'
            )
        ])
        
        fig.update_layout(
            title="Implied Volatility Surface",
            scene=dict(
                xaxis_title="Strike Price",
                yaxis_title="Time to Expiry",
                zaxis_title="Implied Volatility"
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display surface data
        st.subheader("Volatility Surface Data")
        st.dataframe(vol_surface.head(20))
    
    with tab4:
        st.header("Monte Carlo Analysis")
        
        # Run multiple Monte Carlo simulations to show convergence
        n_sims_list = [1000, 5000, 10000, 50000, 100000]
        mc_prices = []
        
        for n_sims in n_sims_list:
            mc_pricer_temp = MonteCarloPricer(n_simulations=n_sims, seed=42)
            if option_style == "european":
                mc_price_temp = mc_pricer_temp.price_european(params)
            else:
                mc_price_temp = mc_pricer_temp.price_american(params)
            mc_prices.append(mc_price_temp)
        
        # Create convergence plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=n_sims_list, 
            y=mc_prices, 
            mode='lines+markers',
            name='Monte Carlo Price',
            line=dict(color='blue', width=2)
        ))
        
        # Add Black-Scholes reference line
        fig.add_hline(y=bs_price, line_dash="dash", line_color="red", 
                     annotation_text=f"Black-Scholes: ${bs_price:.4f}")
        
        fig.update_layout(
            title="Monte Carlo Convergence",
            xaxis_title="Number of Simulations",
            yaxis_title="Option Price ($)",
            xaxis_type="log"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Display convergence data
        convergence_data = pd.DataFrame({
            'Simulations': n_sims_list,
            'MC Price': mc_prices,
            'Difference from BS': [abs(price - bs_price) for price in mc_prices]
        })
        
        st.subheader("Convergence Analysis")
        st.dataframe(convergence_data)
    
    # Risk metrics section
    st.header("Risk Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Time Value", f"${bs_price - max(spot_price - strike_price if option_type == 'call' else strike_price - spot_price, 0):.4f}")
    
    with col2:
        st.metric("Moneyness", f"{spot_price/strike_price:.4f}")
    
    with col3:
        st.metric("Leverage", f"{greeks['delta'] * spot_price / bs_price:.2f}")
    
except Exception as e:
    st.error(f"Error calculating option parameters: {str(e)}")
    st.info("Please check your input parameters and try again.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.8rem;">
    Options Pricing Model Demo - For Research and Educational Purposes Only
</div>
""", unsafe_allow_html=True)
