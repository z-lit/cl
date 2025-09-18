import pandas as pd
import mplfinance as mpf

# --- IMPORTANT: This assumes your indicator code is in a file named 'indicator.py' ---
from indicator import add_crown_liquidity_blocks_scalping_v2

# 1. Load your data from the CSV file
# Make sure the 'Timestamp' column is parsed as dates and set as the index
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)

# 2. Apply your indicator logic to the data
# We'll use the default settings for now
df_with_indicator = add_crown_liquidity_blocks_scalping_v2(df)

# 3. Select a small slice of data to plot for clarity (e.g., the last 200 bars)
plot_df = df_with_indicator.tail(200)

# 4. Prepare the indicator levels for plotting
hlines = []
box_fills = []

# Gather all Royal Flow Lines and Midlines
for col in plot_df.columns:
    if 'RFL' in col or 'Midline' in col:
        hlines.append(plot_df[col].iloc[0]) # Get the constant value for the line

# Gather all Liquidity Boxes to be filled
for i in range(-10, 10):
    if f'Box_Top_{i}' in plot_df.columns and f'Box_Bottom_{i}' in plot_df.columns:
        fill = dict(y1=plot_df[f'Box_Top_{i}'].values, y2=plot_df[f'Box_Bottom_{i}'].values, alpha=0.1, color='gray')
        box_fills.append(fill)

# 5. Create and save the chart
mpf.plot(plot_df,
         type='candle',
         style='charles',
         title='Indicator Verification Chart',
         ylabel='Price ($)',
         hlines=dict(hlines=hlines, colors='r', alpha=0.3, linewidths=0.7),
         fill_between=box_fills,
         figscale=1.5, # Makes the chart larger
         savefig='verification_chart.png' # Saves the chart as an image
        )

print("Chart has been saved as 'verification_chart.png'. Please check the file.")