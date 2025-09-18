import pandas as pd
import mplfinance as mpf
from indicator import add_crown_liquidity_blocks_scalping_v2

print("Creating Corrected Combo Indicator + Fibonacci chart (V3)...")

# --- User-Defined Fibonacci Swing ---
swing_high_timestamp = '2025-07-21 10:30:00-04:00'
swing_low_timestamp  = '2025-07-21 09:00:00-04:00'

# 1. Load data and apply your indicator
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)
df_indicator = add_crown_liquidity_blocks_scalping_v2(df)

# 2. Calculate Fibonacci Retracement Levels
try:
    swing_high_price = df.loc[swing_high_timestamp]['High']
    swing_low_price = df.loc[swing_low_timestamp]['Low']
    price_range = swing_high_price - swing_low_price

    fib_levels = {
        'Fib 0.0%': swing_high_price, 'Fib 23.6%': swing_high_price - (price_range * 0.236),
        'Fib 38.2%': swing_high_price - (price_range * 0.382), 'Fib 50.0%': swing_high_price - (price_range * 0.5),
        'Fib 61.8%': swing_high_price - (price_range * 0.618), 'Fib 78.6%': swing_high_price - (price_range * 0.786),
        'Fib 100.0%': swing_low_price, 'Fib -27.2%': swing_high_price + (price_range * 0.272),
        'Fib -61.8%': swing_high_price + (price_range * 0.618)
    }
    fib_lines = list(fib_levels.values())
except KeyError:
    print("Error: Timestamps for swing high/low not found.")
    exit()

# 3. Select a slice of data to plot first
plot_df = df_indicator.loc[swing_low_timestamp : pd.to_datetime(swing_high_timestamp) + pd.Timedelta(hours=8)]

# 4. --- THIS IS THE FIX ---
# Prepare your indicator levels for plotting as separate 'addplot' objects
# This ensures they are drawn correctly based on the daily anchor price.
crown_plots = []
box_fills = []

# Gather all Royal Flow Lines and Midlines to be plotted (using the sliced data)
for col in plot_df.columns:
    if 'RFL' in col or 'Midline' in col:
        # Only add if the column has non-NaN values
        if not plot_df[col].dropna().empty:
            crown_plots.append(mpf.make_addplot(plot_df[col], color='r', alpha=0.4, width=0.7))

# Gather all Liquidity Boxes to be filled (using the sliced data)
for i in range(-10, 10):
    if f'Box_Top_{i}' in plot_df.columns and f'Box_Bottom_{i}' in plot_df.columns:
        fill = dict(y1=plot_df[f'Box_Top_{i}'].values, y2=plot_df[f'Box_Bottom_{i}'].values, alpha=0.1, color='gray')
        box_fills.append(fill)

# 5. Create and save the chart with the corrected plotting logic
mpf.plot(plot_df,
         type='candle',
         style='charles',
         title='Crown Indicator (Correctly Anchored) + Fibonacci',
         ylabel='Price ($)',
         figscale=1.8,
         # Plot Fibonacci levels as static horizontal lines
         hlines=dict(hlines=fib_lines, colors='cyan', alpha=0.5, linewidths=0.8),
         # Add your indicator lines and boxes as dynamic plots
         addplot=crown_plots,
         fill_between=box_fills,
         savefig='combo_chart_V3.png'
        )

print(f"Chart saved as 'combo_chart_V3.png'. The indicator should now be correctly anchored.")