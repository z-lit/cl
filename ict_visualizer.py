import pandas as pd
import mplfinance as mpf

print("Creating ICT Standard Deviation Projection chart...")

# --- User-Defined Measuring Leg ---
# TODO: Find a clear price swing on your chart and set these timestamps.
# Use the format 'YYYY-MM-DD HH:MM:SS' (timezone will be handled automatically)
start_timestamp = '2025-07-21 09:30:00'
end_timestamp   = '2025-07-21 12:00:00'

# --- ICT Standard Deviation Levels to Project ---
ict_levels = [-4.25, -4, -3.75, -3.5, -3, -2.5, -2.25, -2, 0, 1, 2, 2.5, 3, 3.5, 3.75, 4, 4.25]

# 1. Load data
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)

# 2. Isolate the "Measuring Leg"
try:
    # Convert timestamps to timezone-aware to match the data
    start_ts = pd.to_datetime(start_timestamp).tz_localize('US/Eastern')
    end_ts = pd.to_datetime(end_timestamp).tz_localize('US/Eastern')
    
    leg_df = df.loc[start_ts:end_ts]
    leg_high = leg_df['High'].max()
    leg_low = leg_df['Low'].min()
    
    # 3. Calculate the Standard Deviation of the price WITHIN the leg
    leg_stdev = leg_df['Close'].std()
    print(f"Measuring Leg identified from {start_timestamp} to {end_timestamp}")
    print(f"Leg High: {leg_high}, Leg Low: {leg_low}, Leg Stdev: {leg_stdev:.2f}")

except (KeyError, IndexError):
    print(f"Error: Timestamps not found. Please check your start/end timestamps and data file.")
    exit()

# 4. Calculate the projection levels
projection_lines = []
for level in ict_levels:
    if level >= 0:
        # Project positive levels up from the high
        projection_lines.append(leg_high + (level * leg_stdev))
    else:
        # Project negative levels down from the low
        projection_lines.append(leg_low + (level * leg_stdev)) # level is already negative

# 5. Prepare chart for plotting (we'll show a wider view)
plot_start_time = start_ts - pd.Timedelta(hours=2)
plot_end_time = end_ts + pd.Timedelta(hours=8)
plot_df = df.loc[plot_start_time:plot_end_time]

# 6. Create and save the chart
mpf.plot(plot_df,
         type='candle',
         style='charles',
         title='ICT Standard Deviation Projections',
         ylabel='Price ($)',
         figscale=1.8,
         # Draw the calculated projection lines
         hlines=dict(hlines=projection_lines, colors='cyan', alpha=0.5, linewidths=0.8),
         # Add a shaded region to highlight the measuring leg
         fill_between=dict(y1=leg_high, y2=leg_low, where=(plot_df.index >= start_ts) & (plot_df.index <= end_ts), alpha=0.1, color='yellow'),
         savefig='ict_projection_chart.png'
        )

print(f"\nChart has been saved as 'ict_projection_chart.png'.")