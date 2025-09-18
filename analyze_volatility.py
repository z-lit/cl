import pandas as pd
from indicator import add_crown_liquidity_blocks_scalping_v2

print("Starting Volatility Correlation Analysis...")

# --- 1. Load Data and Apply Indicator ---
print("Loading data and applying indicator...")
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)
df_indicator = add_crown_liquidity_blocks_scalping_v2(df)

# --- 2. Calculate Volatility (Standard Deviation) ---
price_changes = df_indicator['Close'].diff()
df_indicator['Std_Dev'] = price_changes.rolling(20).std()
df_indicator = df_indicator.dropna()

# --- 3. Isolate Key "Events" ---
print("Scanning for key events...")
key_levels = {
    "Midline_-10": df_indicator['Midline_-10'],
    "Midline_-2": df_indicator['Midline_-2'],
    "Box_Bottom_-2": df_indicator['Box_Bottom_-2']
}

events = []

# Iterate through each bar of the data
for i in range(1, len(df_indicator)):
    for level_name, level_series in key_levels.items():
        
        # Define an "event": the low wicks below a key level and the close is back above it
        if df_indicator['Low'].iloc[i] < level_series.iloc[i] and df_indicator['Close'].iloc[i] > level_series.iloc[i]:
            
            # --- 4. Define the Outcome of the Event ---
            # Did the price move up significantly in the next 6 bars (30 mins)?
            outcome_successful = False
            for j in range(1, 7):
                if (i + j) < len(df_indicator):
                    future_high = df_indicator['High'].iloc[i+j]
                    future_low = df_indicator['Low'].iloc[i+j]
                    entry_price = level_series.iloc[i]
                    
                    # If it hits a 50-point target first, it's a success
                    if future_high >= entry_price + 50:
                        outcome_successful = True
                        break
                    # If it hits a 15-point stop first, it's a failure
                    if future_low <= entry_price - 15:
                        outcome_successful = False
                        break
            
            # --- 5. Record the Event and its Context ---
            event_data = {
                'Timestamp': df_indicator.index[i],
                'Level_Hit': level_name,
                'Volatility_at_Event': df_indicator['Std_Dev'].iloc[i],
                'Successful_Bounce': 1 if outcome_successful else 0
            }
            events.append(event_data)

# --- 6. Create and Save the Event Log ---
events_df = pd.DataFrame(events)
events_df.to_csv('events.csv', index=False)

print("\nAnalysis Complete.")
print(f"Found {len(events_df)} total events.")
print("Event log saved to 'events.csv'.")
print("\nFirst 5 events found:")
print(events_df.head())