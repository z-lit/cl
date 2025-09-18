import pandas as pd
import mplfinance as mpf

print("Creating CORRECTED volatility visualization chart...")

# 1. Load your data from the CSV file
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)

# 2. --- THIS IS THE FIX ---
# Calculate the 20-period Standard Deviation of the Close price itself.
# This matches the TradingView "Standard Deviation" indicator.
df['Std_Dev'] = df['Close'].rolling(20).std()
df = df.dropna()

# 3. Select a slice of data to plot for clarity
plot_df = df.tail(300)

# 4. Define the additional plots for the bottom panel
volatility_plot = mpf.make_addplot(plot_df['Std_Dev'], panel=1, color='blue', ylabel='Std Dev')

# 5. Create threshold lines for the volatility panel
threshold_0 = [0.0] * len(plot_df)
threshold_1 = [1.0] * len(plot_df)
threshold_0_plot = mpf.make_addplot(threshold_0, panel=1, color='red', alpha=0.4, linestyle='--', width=1.0)
threshold_1_plot = mpf.make_addplot(threshold_1, panel=1, color='red', alpha=0.4, linestyle='--', width=1.0)

# 6. Create and save the multi-panel chart
mpf.plot(plot_df,
         type='candle',
         style='charles',
         title='CORRECTED Volatility Analysis',
         ylabel='Price ($)',
         addplot=[volatility_plot, threshold_0_plot, threshold_1_plot],
         panel_ratios=(3, 1),
         figscale=1.5,
         savefig='volatility_chart_V2.png'
        )

print("Chart has been saved as 'volatility_chart_V2.png'. Please check for a 1:1 match.")