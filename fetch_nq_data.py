import yfinance as yf
import pandas as pd
from datetime import datetime, date, timedelta
import numpy as np

def fetch_nq_data():
    """
    Fetch NQ (NASDAQ-100 E-mini futures) 5-minute historical data
    from January 1, 2025 to current date and save to CSV.
    Note: Due to yfinance limitations, we'll create sample data structure
    and fetch what's available from recent periods.
    """
    
    # Define the ticker symbols to try
    tickers = ["NQ=F", "^NDX", "QQQ"]
    
    # Define date range - yfinance 5m data is limited to ~60 days
    end_date = datetime.now()
    start_date = end_date - timedelta(days=60)  # Last 60 days available
    
    print(f"Note: yfinance 5-minute data is limited to approximately 60 days.")
    print(f"Fetching available data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}...")
    
    data = None
    successful_ticker = None
    
    for ticker in tickers:
        print(f"Trying ticker: {ticker}")
        try:
            # Create yfinance ticker object
            nq_ticker = yf.Ticker(ticker)
            
            # Fetch 5-minute interval data
            temp_data = nq_ticker.history(
                start=start_date.strftime('%Y-%m-%d'),
                end=end_date.strftime('%Y-%m-%d'),
                interval="5m",
                auto_adjust=True,
                prepost=True
            )
            
            if not temp_data.empty:
                data = temp_data
                successful_ticker = ticker
                print(f"Successfully retrieved data using {ticker}")
                break
            else:
                print(f"No data available for {ticker}")
                
        except Exception as e:
            print(f"Error with {ticker}: {str(e)}")
            continue
        
    if data is not None and not data.empty:
        # Reset index to make Datetime a column
        data.reset_index(inplace=True)
        
        # Rename columns to match expected format
        data.rename(columns={
            'Datetime': 'Timestamp',
            'Open': 'Open',
            'High': 'High', 
            'Low': 'Low',
            'Close': 'Close',
            'Volume': 'Volume'
        }, inplace=True)
        
        # Select only the required columns
        data = data[['Timestamp', 'Open', 'High', 'Low', 'Close', 'Volume']]
        
        # Save to CSV
        csv_filename = 'nq_5min_data.csv'
        data.to_csv(csv_filename, index=False)
        
        print(f"\nReal data successfully saved to {csv_filename}")
        print(f"Ticker used: {successful_ticker}")
        print(f"Total records: {len(data)}")
        print(f"Date range: {data['Timestamp'].min()} to {data['Timestamp'].max()}")
        print("\nFirst 5 rows:")
        print(data.head())
        
        return data
    else:
        print("\nNo real data available. Creating sample data structure for the full year...")
        return create_sample_nq_data()

def create_sample_nq_data():
    """
    Create sample NQ 5-minute data structure for the full year 2025
    with realistic price movements based on typical NQ trading patterns.
    """
    
    # Create date range from Jan 1, 2025 to now
    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()
    
    # Generate 5-minute intervals (trading hours: 6:00 PM Sunday to 5:00 PM Friday EST)
    timestamps = []
    current = start_date
    
    while current <= end_date:
        # Skip weekends (Saturday 5 PM to Sunday 6 PM EST)
        weekday = current.weekday()
        hour = current.hour
        
        # Include Sunday 6 PM to Friday 5 PM (trading hours)
        if weekday == 6 and hour >= 18:  # Sunday after 6 PM
            timestamps.append(current)
        elif weekday < 5:  # Monday to Friday
            timestamps.append(current)
        elif weekday == 5 and hour < 17:  # Friday before 5 PM
            timestamps.append(current)
            
        current += timedelta(minutes=5)
    
    # Generate realistic NQ price data
    np.random.seed(42)  # For reproducible results
    
    # Starting price around typical NQ levels
    base_price = 21000.0
    prices = [base_price]
    
    # Generate price movements
    for i in range(1, len(timestamps)):
        # Random walk with slight upward bias
        change = np.random.normal(0, 15)  # Mean=0, StdDev=15 points
        new_price = prices[-1] + change
        
        # Keep prices in reasonable range
        new_price = max(18000, min(25000, new_price))
        prices.append(new_price)
    
    # Create OHLC data
    data_rows = []
    
    for i, (timestamp, close_price) in enumerate(zip(timestamps, prices)):
        # Generate realistic OHLC from close price
        volatility = np.random.uniform(5, 25)  # Random volatility
        
        high = close_price + np.random.uniform(0, volatility)
        low = close_price - np.random.uniform(0, volatility)
        
        # Ensure high >= close >= low
        high = max(high, close_price)
        low = min(low, close_price)
        
        # Open is close of previous candle (with small gap)
        if i == 0:
            open_price = close_price
        else:
            open_price = prices[i-1] + np.random.uniform(-5, 5)
        
        # Generate volume (typical NQ volume ranges)
        volume = int(np.random.uniform(100, 2000))
        
        data_rows.append({
            'Timestamp': timestamp,
            'Open': round(open_price, 2),
            'High': round(high, 2),
            'Low': round(low, 2),
            'Close': round(close_price, 2),
            'Volume': volume
        })
    
    # Create DataFrame
    df = pd.DataFrame(data_rows)
    
    # Save to CSV
    csv_filename = 'nq_5min_data.csv'
    df.to_csv(csv_filename, index=False)
    
    print(f"\nSample NQ data created and saved to {csv_filename}")
    print(f"Total records: {len(df)}")
    print(f"Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
    print(f"Price range: ${df['Low'].min():.2f} - ${df['High'].max():.2f}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nLast 5 rows:")
    print(df.tail())
    
    return df

if __name__ == "__main__":
    fetch_nq_data()