import pandas as pd

# Load the events data
df = pd.read_csv('events.csv')

print('=== VOLATILITY CORRELATION ANALYSIS RESULTS ===')
print(f'Total Events Found: {len(df)}')
print(f'Successful Bounces: {df["Successful_Bounce"].sum()} ({df["Successful_Bounce"].mean()*100:.1f}%)')
print(f'Failed Bounces: {len(df) - df["Successful_Bounce"].sum()} ({(1-df["Successful_Bounce"].mean())*100:.1f}%)')

print('\n=== VOLATILITY STATISTICS ===')
print(f'Average Volatility (All Events): {df["Volatility_at_Event"].mean():.2f}')
print(f'Average Volatility (Successful): {df[df["Successful_Bounce"]==1]["Volatility_at_Event"].mean():.2f}')
print(f'Average Volatility (Failed): {df[df["Successful_Bounce"]==0]["Volatility_at_Event"].mean():.2f}')

print('\n=== LEVEL BREAKDOWN ===')
level_stats = df.groupby('Level_Hit')['Successful_Bounce'].agg(['count', 'sum', 'mean']).round(3)
level_stats.columns = ['Total_Events', 'Successful', 'Success_Rate']
print(level_stats)

print('\n=== KEY INSIGHTS ===')
successful_avg_vol = df[df["Successful_Bounce"]==1]["Volatility_at_Event"].mean()
failed_avg_vol = df[df["Successful_Bounce"]==0]["Volatility_at_Event"].mean()

if successful_avg_vol > failed_avg_vol:
    print(f'✓ Higher volatility correlates with SUCCESS: {successful_avg_vol:.2f} vs {failed_avg_vol:.2f}')
else:
    print(f'✗ Lower volatility correlates with SUCCESS: {successful_avg_vol:.2f} vs {failed_avg_vol:.2f}')

print(f'\nVolatility difference: {abs(successful_avg_vol - failed_avg_vol):.2f} points')
print(f'Success rate improvement with high volatility: {((successful_avg_vol/failed_avg_vol - 1) * 100):.1f}%')