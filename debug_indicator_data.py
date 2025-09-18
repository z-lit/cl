import pandas as pd
from indicator import add_crown_liquidity_blocks_scalping_v2

print("Running final diagnostic script...")

try:
    # 1. Load your data from the CSV file
    df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)
    print("Data loaded successfully.")

    # 2. Apply your indicator logic to the data
    df_indicator = add_crown_liquidity_blocks_scalping_v2(df)
    print("Indicator function executed.")

    # 3. Print the last 5 rows of the key columns for inspection
    print("\n--- DIAGNOSTIC DATA ---")
    print("Below is the tail of your data. Please check if 'anchor_price' and the other levels have numbers or are 'NaN'.")
    
    # We will check a few key columns
    key_columns = ['Close', 'anchor_price', 'RFL_0', 'Midline_0', 'Box_Top_0', 'Box_Bottom_0']
    
    # Check if columns exist before trying to print them
    columns_to_print = [col for col in key_columns if col in df_indicator.columns]
    
    if not columns_to_print:
        print("Error: None of the key indicator columns were found in the DataFrame.")
    else:
        print(df_indicator[columns_to_print].tail())

except FileNotFoundError:
    print("\n--- ERROR ---")
    print("The data file 'nq_5min_data.csv' was not found. Please make sure it's in the same folder.")
except Exception as e:
    print(f"\n--- An unexpected error occurred ---")
    print(e)