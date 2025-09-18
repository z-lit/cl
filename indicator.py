import pandas as pd

def add_crown_liquidity_blocks_scalping_v2(df, asset_class="Futures (NQ)", anchor_source="4", box_height=10.0):
    """
    Replicates the 'Crown Liquidity blocks beta' indicator in Python.
    --- V2 with Correct Session Handling ---
    --- SCALPING MODE ONLY ---

    Args:
        df (pd.DataFrame): DataFrame with OHLC columns and a DatetimeIndex. Assumed to be in UTC.
        asset_class (str): "Futures (NQ)" or "Crypto (BTC/ETH)".
        anchor_source (str): "1" (High), "2" (Low), "3" (Close), "4" (Mid-Range).
        box_height (float): The height of the liquidity boxes.

    Returns:
        pd.DataFrame: The original DataFrame with new columns for all indicator levels.
    """
    
    # --- Simplified Spacing Logic for Scalping ONLY ---
    if asset_class == "Futures (NQ)":
        active_spacing = 60.0
    else: # Crypto
        active_spacing = 500.0
        
    # --- Session Handling ---
    # Convert index to America/New_York timezone to work with sessions
    # Check if already timezone-aware, if not localize to UTC first
    if df.index.tz is None:
        df_ny = df.index.tz_localize('UTC').tz_convert('America/New_York')
    else:
        df_ny = df.index.tz_convert('America/New_York')
    
    # Filter for the official RTH (Regular Trading Hours) session
    rth_df = df[(df_ny.time >= pd.to_datetime('09:30').time()) & (df_ny.time < pd.to_datetime('17:00').time())]
    
    # Group the RTH data by day
    daily_groups = rth_df.groupby(rth_df.index.date)
    
    # Calculate previous day's RTH high, low, close
    prev_day_stats = daily_groups.agg(
        prev_high=('High', 'max'),
        prev_low=('Low', 'min'),
        prev_close=('Close', 'last')
    ).shift(1)

    # Determine the anchor price for each day
    if anchor_source == "1":
        prev_day_stats['anchor_price'] = prev_day_stats['prev_high']
    elif anchor_source == "2":
        prev_day_stats['anchor_price'] = prev_day_stats['prev_low']
    elif anchor_source == "3":
        prev_day_stats['anchor_price'] = prev_day_stats['prev_close']
    else: # "4"
        prev_day_stats['anchor_price'] = (prev_day_stats['prev_high'] + prev_day_stats['prev_low']) / 2
        
    # Map the daily anchor price back to every row in the original dataframe
    df['Date'] = df.index.date
    df = df.join(prev_day_stats['anchor_price'], on='Date')
    df['anchor_price'] = df['anchor_price'].ffill() # Forward fill to cover non-session times

    # Calculate and add columns for all 21 lines and boxes
    for i in range(-10, 11):
        line_level = df['anchor_price'] + i * active_spacing
        df[f'RFL_{i}'] = line_level
        
        if i < 10:
            center_level = line_level + (active_spacing / 2)
            df[f'Midline_{i}'] = center_level
            df[f'Box_Top_{i}'] = center_level + box_height / 2
            df[f'Box_Bottom_{i}'] = center_level - box_height / 2
            
    return df