#!/usr/bin/env python3
"""
Debug Crown Liquidity Strategy - Find why no trades are generated
"""

import pandas as pd
import numpy as np
from crown_liquidity_strategy import CrownLiquidityStrategy, load_data
from backtesting import Backtest

def debug_strategy():
    """Debug the strategy to find why no trades are generated"""
    
    print("=" * 60)
    print("DEBUGGING CROWN LIQUIDITY STRATEGY")
    print("=" * 60)
    
    # Load data
    data = load_data()
    if data is None:
        print("❌ Failed to load data")
        return
    
    print(f"✅ Data loaded: {len(data)} bars")
    print(f"Date range: {data.index[0]} to {data.index[-1]}")
    print(f"Price range: {data['Close'].min():.2f} to {data['Close'].max():.2f}")
    
    # Create a simple test strategy to check basic functionality
    class DebugStrategy(CrownLiquidityStrategy):
        def next(self):
            # Skip if not enough data
            if len(self.data) < 100:
                return
            
            current_price = self.data.Close[-1]
            current_rsi = self.rsi[-1] if not np.isnan(self.rsi[-1]) else 50
            current_sma20 = self.sma_20[-1] if not np.isnan(self.sma_20[-1]) else current_price
            
            # Debug prints every 1000 bars
            if len(self.data) % 1000 == 0:
                print(f"Bar {len(self.data)}: Price={current_price:.2f}, RSI={current_rsi:.1f}, SMA20={current_sma20:.2f}")
                print(f"  Crown levels found: {len(self.crown_levels)}")
                
                # Check nearby levels
                nearby = self.get_nearby_levels(current_price, distance_pct=2.0)
                print(f"  Nearby levels (2%): {len(nearby)}")
            
            # Very simple entry conditions for testing
            if not self.position:
                # LONG: RSI < 45 and price > SMA20
                if current_rsi < 45 and current_price > current_sma20:
                    self.buy(size=0.01)
                    print(f"🟢 LONG ENTRY at {current_price:.2f} (RSI: {current_rsi:.1f})")
                
                # SHORT: RSI > 55 and price < SMA20  
                elif current_rsi > 55 and current_price < current_sma20:
                    self.sell(size=0.01)
                    print(f"🔴 SHORT ENTRY at {current_price:.2f} (RSI: {current_rsi:.1f})")
            
            # Simple exit after 20 bars
            elif self.position and len(self.data) - self.position.entry_bar >= 20:
                self.position.close()
                print(f"🏁 POSITION CLOSED at {current_price:.2f}")
    
    # Run debug backtest
    bt = Backtest(data, DebugStrategy, cash=50000, commission=0.002)
    
    try:
        print("\n🔍 Running debug backtest...")
        results = bt.run()
        
        print("\n" + "=" * 50)
        print("DEBUG BACKTEST RESULTS")
        print("=" * 50)
        print(f"Total Trades: {results['# Trades']}")
        print(f"Total Return: {results['Return [%]']:.2f}%")
        print(f"Win Rate: {results['Win Rate [%]']:.1f}%")
        
        if results['# Trades'] > 0:
            print("✅ Strategy is generating trades!")
            print("Issue might be with the original entry conditions.")
        else:
            print("❌ Still no trades - deeper debugging needed.")
            
    except Exception as e:
        print(f"❌ Debug backtest failed: {e}")
        import traceback
        traceback.print_exc()

def test_indicators():
    """Test individual indicators"""
    print("\n" + "=" * 40)
    print("TESTING INDICATORS")
    print("=" * 40)
    
    data = load_data()
    if data is None:
        return
    
    # Test RSI calculation
    closes = data['Close'].values
    
    # Simple RSI calculation
    def simple_rsi(prices, period=14):
        delta = np.diff(prices)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        
        avg_gain = np.full(len(prices), np.nan)
        avg_loss = np.full(len(prices), np.nan)
        
        if len(gain) >= period:
            avg_gain[period] = np.mean(gain[:period])
            avg_loss[period] = np.mean(loss[:period])
            
            for i in range(period + 1, len(prices)):
                avg_gain[i] = (avg_gain[i-1] * (period-1) + gain[i-1]) / period
                avg_loss[i] = (avg_loss[i-1] * (period-1) + loss[i-1]) / period
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    rsi_values = simple_rsi(closes)
    
    # Check RSI values
    valid_rsi = rsi_values[~np.isnan(rsi_values)]
    print(f"RSI calculated for {len(valid_rsi)} bars")
    print(f"RSI range: {valid_rsi.min():.1f} to {valid_rsi.max():.1f}")
    print(f"RSI < 40 count: {np.sum(valid_rsi < 40)}")
    print(f"RSI > 60 count: {np.sum(valid_rsi > 60)}")
    
    # Check SMA
    sma20 = pd.Series(closes).rolling(20).mean().values
    valid_sma = sma20[~np.isnan(sma20)]
    print(f"\nSMA20 calculated for {len(valid_sma)} bars")
    
    # Check conditions
    price_above_sma = closes > sma20
    price_below_sma = closes < sma20
    
    print(f"Price > SMA20: {np.sum(price_above_sma[~np.isnan(sma20)])} bars")
    print(f"Price < SMA20: {np.sum(price_below_sma[~np.isnan(sma20)])} bars")
    
    # Combined conditions
    long_condition = (rsi_values < 45) & (closes > sma20) & (~np.isnan(rsi_values)) & (~np.isnan(sma20))
    short_condition = (rsi_values > 55) & (closes < sma20) & (~np.isnan(rsi_values)) & (~np.isnan(sma20))
    
    print(f"\nLONG opportunities: {np.sum(long_condition)}")
    print(f"SHORT opportunities: {np.sum(short_condition)}")
    
    if np.sum(long_condition) > 0 or np.sum(short_condition) > 0:
        print("✅ Entry conditions are being met!")
    else:
        print("❌ Entry conditions are too restrictive")

if __name__ == "__main__":
    debug_strategy()
    test_indicators()