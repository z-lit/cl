import pandas as pd
import numpy as np

def load_data():
    """Load the NQ 5-minute data"""
    try:
        df = pd.read_csv('nq_5min_data.csv')
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df.set_index('Timestamp', inplace=True)
        return df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def analyze_conditions():
    """Analyze why only SHORT trades are being taken"""
    data = load_data()
    if data is None:
        return
    
    print(f"Analyzing {len(data)} bars of data...")
    
    # Calculate indicators using pandas
    def calculate_rsi(prices, period=14):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    rsi = calculate_rsi(data['Close'], 14).values
    sma_20 = data['Close'].rolling(window=20).mean().values
    
    # Skip first 50 bars like the strategy does
    start_idx = 50
    
    long_conditions = 0
    short_conditions = 0
    
    print("\n=== CONDITION ANALYSIS ===")
    print(f"RSI range: {np.nanmin(rsi):.2f} to {np.nanmax(rsi):.2f}")
    print(f"Price range: {data['Close'].min():.2f} to {data['Close'].max():.2f}")
    
    # Count conditions
    for i in range(start_idx, len(data)):
        current_price = data['Close'].iloc[i]
        current_rsi = rsi[i]
        current_sma = sma_20[i]
        
        if pd.isna(current_rsi) or pd.isna(current_sma):
            continue
            
        # LONG conditions: RSI < 40 AND price > SMA20
        if current_rsi < 40 and current_price > current_sma:
            long_conditions += 1
            if long_conditions <= 5:  # Show first 5 examples
                print(f"LONG opportunity {long_conditions}: Price={current_price:.2f}, RSI={current_rsi:.2f}, SMA20={current_sma:.2f}")
        
        # SHORT conditions: RSI > 60 AND price < SMA20  
        if current_rsi > 60 and current_price < current_sma:
            short_conditions += 1
            if short_conditions <= 5:  # Show first 5 examples
                print(f"SHORT opportunity {short_conditions}: Price={current_price:.2f}, RSI={current_rsi:.2f}, SMA20={current_sma:.2f}")
    
    print(f"\n=== SUMMARY ===")
    print(f"Total LONG opportunities: {long_conditions}")
    print(f"Total SHORT opportunities: {short_conditions}")
    
    # Additional analysis
    rsi_below_40 = np.sum(rsi[start_idx:] < 40)
    rsi_above_60 = np.sum(rsi[start_idx:] > 60)
    price_above_sma = np.sum(data['Close'].iloc[start_idx:].values > sma_20[start_idx:])
    price_below_sma = np.sum(data['Close'].iloc[start_idx:].values < sma_20[start_idx:])
    
    print(f"\n=== INDIVIDUAL CONDITIONS ===")
    print(f"RSI < 40: {rsi_below_40} times ({rsi_below_40/(len(data)-start_idx)*100:.1f}%)")
    print(f"RSI > 60: {rsi_above_60} times ({rsi_above_60/(len(data)-start_idx)*100:.1f}%)")
    print(f"Price > SMA20: {price_above_sma} times ({price_above_sma/(len(data)-start_idx)*100:.1f}%)")
    print(f"Price < SMA20: {price_below_sma} times ({price_below_sma/(len(data)-start_idx)*100:.1f}%)")

if __name__ == "__main__":
    analyze_conditions()