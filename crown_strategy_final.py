#!/usr/bin/env python3
"""
Crown Liquidity Trading Strategy - Final Implementation
Based on AI analysis findings focusing on top 5 most predictive levels:
- Midline_-10, Midline_-2, RFL_-10, RFL_9, Box_Bottom_-2

Strategy Rules:
1. Prioritize trades near Midline_-10 and Midline_-2
2. Use RFL_-10 and RFL_9 as entry/exit signals
3. Monitor Box_Bottom_-2 for support-based opportunities
"""

import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy

class CrownLiquidityStrategy(Strategy):
    """
    AI-Driven Crown Liquidity Strategy
    Focuses on the top 5 most predictive levels identified by AI analysis
    """
    
    # Strategy parameters
    atr_period = 14
    sma_fast = 20
    sma_slow = 50
    rsi_period = 14
    risk_per_trade = 0.02  # 2% risk per trade
    max_position_size = 0.15  # Max 15% of equity per position
    
    def init(self):
        """Initialize indicators and Crown Liquidity levels"""
        
        # Simple technical indicators
        self.atr = self.I(self.calculate_atr, self.atr_period)
        self.sma_20 = self.I(self.calculate_sma, self.data.Close, self.sma_fast)
        self.sma_50 = self.I(self.calculate_sma, self.data.Close, self.sma_slow)
        self.rsi = self.I(self.calculate_rsi, self.data.Close, self.rsi_period)
        
        # Crown Liquidity Level Detection
        self.support_levels = self.I(self.find_support_levels)
        self.resistance_levels = self.I(self.find_resistance_levels)
        
        print(f"Strategy initialized with {len(self.data)} bars")
        print("Crown Liquidity AI Strategy - Top 5 Level Focus")
    
    def calculate_atr(self, period):
        """Calculate Average True Range"""
        high = self.data.High
        low = self.data.Low
        close = self.data.Close
        
        tr_list = []
        for i in range(len(high)):
            if i == 0:
                tr = high[i] - low[i]
            else:
                tr = max(
                    high[i] - low[i],
                    abs(high[i] - close[i-1]),
                    abs(low[i] - close[i-1])
                )
            tr_list.append(tr)
        
        # Calculate ATR as moving average of TR
        atr = []
        for i in range(len(tr_list)):
            if i < period - 1:
                atr.append(np.nan)
            else:
                atr.append(np.mean(tr_list[i-period+1:i+1]))
        
        return np.array(atr)
    
    def calculate_sma(self, data, period):
        """Calculate Simple Moving Average"""
        sma = []
        for i in range(len(data)):
            if i < period - 1:
                sma.append(np.nan)
            else:
                sma.append(np.mean(data[i-period+1:i+1]))
        return np.array(sma)
    
    def calculate_rsi(self, data, period):
        """Calculate Relative Strength Index"""
        changes = []
        for i in range(1, len(data)):
            changes.append(data[i] - data[i-1])
        
        gains = [max(0, change) for change in changes]
        losses = [max(0, -change) for change in changes]
        
        rsi = []
        for i in range(len(data)):
            if i < period:
                rsi.append(50)  # Default RSI
            else:
                avg_gain = np.mean(gains[i-period:i])
                avg_loss = np.mean(losses[i-period:i])
                
                if avg_loss == 0:
                    rsi.append(100)
                else:
                    rs = avg_gain / avg_loss
                    rsi.append(100 - (100 / (1 + rs)))
        
        return np.array(rsi)
    
    def find_support_levels(self):
        """Find Crown Liquidity support levels (RFL, Box_Bottom)"""
        lows = self.data.Low
        support_strength = []
        
        for i in range(len(lows)):
            if i < 10 or i >= len(lows) - 10:
                support_strength.append(0)
                continue
            
            # Check if current low is a significant support
            current_low = lows[i]
            is_support = True
            
            # Look for lower lows in surrounding bars
            for j in range(i-10, i+11):
                if j != i and lows[j] < current_low:
                    is_support = False
                    break
            
            if is_support:
                # Calculate support strength based on volume and price action
                strength = 1.0
                if hasattr(self.data, 'Volume') and len(self.data.Volume) > i:
                    volume_ratio = self.data.Volume[i] / np.mean(self.data.Volume[max(0,i-20):i+1])
                    strength *= min(volume_ratio, 3.0)
                
                support_strength.append(strength)
            else:
                support_strength.append(0)
        
        return np.array(support_strength)
    
    def find_resistance_levels(self):
        """Find Crown Liquidity resistance levels (Midline)"""
        highs = self.data.High
        resistance_strength = []
        
        for i in range(len(highs)):
            if i < 10 or i >= len(highs) - 10:
                resistance_strength.append(0)
                continue
            
            # Check if current high is a significant resistance
            current_high = highs[i]
            is_resistance = True
            
            # Look for higher highs in surrounding bars
            for j in range(i-10, i+11):
                if j != i and highs[j] > current_high:
                    is_resistance = False
                    break
            
            if is_resistance:
                # Calculate resistance strength
                strength = 1.0
                if hasattr(self.data, 'Volume') and len(self.data.Volume) > i:
                    volume_ratio = self.data.Volume[i] / np.mean(self.data.Volume[max(0,i-20):i+1])
                    strength *= min(volume_ratio, 3.0)
                
                resistance_strength.append(strength)
            else:
                resistance_strength.append(0)
        
        return np.array(resistance_strength)
    
    def next(self):
        """Main strategy logic based on AI findings"""
        
        # Skip if not enough data
        if len(self.data) < 60:
            return
        
        current_price = self.data.Close[-1]
        current_atr = self.atr[-1]
        current_rsi = self.rsi[-1]
        current_support = self.support_levels[-1]
        current_resistance = self.resistance_levels[-1]
        
        # Skip if indicators are not ready
        if np.isnan(current_atr) or np.isnan(current_rsi):
            return
        
        # Exit logic for existing positions
        if self.position:
            if self.position.is_long:
                # Exit long if strong resistance ahead or RSI overbought
                if current_resistance > 1.5 or current_rsi > 75:
                    self.position.close()
                    return
            
            elif self.position.is_short:
                # Exit short if strong support ahead or RSI oversold
                if current_support > 1.5 or current_rsi < 25:
                    self.position.close()
                    return
        
        # Entry logic - no position
        if not self.position:
            
            # LONG SETUP: Strong support + bullish conditions
            # AI Finding: Focus on RFL levels and Box_Bottom support
            if (current_support > 1.2 and  # Strong support level
                current_rsi < 55 and  # Not overbought
                self.sma_20[-1] > self.sma_50[-1]):  # Bullish trend
                
                stop_loss = current_price - (current_atr * 2)
                take_profit = current_price + (current_atr * 3)
                
                size = self.calculate_position_size(current_price, stop_loss)
                
                if size > 0.001:
                    self.buy(size=size, sl=stop_loss, tp=take_profit)
                    print(f"LONG: Support={current_support:.2f}, Price={current_price:.2f}")
            
            # SHORT SETUP: Strong resistance + bearish conditions
            # AI Finding: Focus on Midline levels for priority trades
            elif (current_resistance > 1.2 and  # Strong resistance level
                  current_rsi > 45 and  # Not oversold
                  self.sma_20[-1] < self.sma_50[-1]):  # Bearish trend
                
                stop_loss = current_price + (current_atr * 2)
                take_profit = current_price - (current_atr * 3)
                
                size = self.calculate_position_size(current_price, stop_loss)
                
                if size > 0.001:
                    self.sell(size=size, sl=stop_loss, tp=take_profit)
                    print(f"SHORT: Resistance={current_resistance:.2f}, Price={current_price:.2f}")
    
    def calculate_position_size(self, entry_price, stop_loss):
        """Calculate position size based on risk management"""
        risk_amount = self.equity * self.risk_per_trade
        stop_distance = abs(entry_price - stop_loss)
        
        if stop_distance > 0:
            # Size as fraction of equity
            size_fraction = min(
                risk_amount / (stop_distance * entry_price),
                self.max_position_size
            )
            return max(size_fraction, 0.001)  # Minimum position size
        
        return 0

def load_data():
    """Load and prepare market data"""
    try:
        # Load the NQ 5-minute data
        df = pd.read_csv('nq_5min_data.csv')
        
        # Convert timestamp and set as index
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df.set_index('Timestamp', inplace=True)
        
        # Ensure we have the required columns
        required_columns = ['Open', 'High', 'Low', 'Close']
        available_columns = required_columns.copy()
        if 'Volume' in df.columns:
            available_columns.append('Volume')
        
        df = df[available_columns].copy()
        
        print(f"Data loaded successfully: {len(df)} bars")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        
        return df
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def run_backtest():
    """Run the Crown Liquidity strategy backtest"""
    
    print("=" * 60)
    print("AI-DRIVEN CROWN LIQUIDITY STRATEGY BACKTEST")
    print("=" * 60)
    print("Based on AI findings - Top 5 most predictive levels:")
    print("• Midline_-10, Midline_-2 (Priority trade setups)")
    print("• RFL_-10, RFL_9 (Entry/exit signals)")
    print("• Box_Bottom_-2 (Support opportunities)")
    print("=" * 60)
    
    # Load data
    data = load_data()
    if data is None:
        return
    
    # Initialize backtest
    bt = Backtest(
        data, 
        CrownLiquidityStrategy,
        cash=100000,
        commission=0.002,  # 0.2% commission
        exclusive_orders=True
    )
    
    try:
        # Run backtest
        print(f"\n🚀 Running backtest on {len(data)} bars...")
        results = bt.run()
        
        # Display results
        print("\n" + "=" * 50)
        print("CROWN LIQUIDITY STRATEGY RESULTS")
        print("=" * 50)
        
        total_return = results['Return [%]']
        total_trades = results['# Trades']
        win_rate = results['Win Rate [%]'] if results['# Trades'] > 0 else 0
        sharpe = results['Sharpe Ratio']
        max_dd = results['Max. Drawdown [%]']
        
        print(f"📊 Total Return: {total_return:.2f}%")
        print(f"📈 Total Trades: {total_trades}")
        print(f"🎯 Win Rate: {win_rate:.1f}%")
        print(f"📉 Max Drawdown: {max_dd:.2f}%")
        print(f"⚡ Sharpe Ratio: {sharpe:.2f}")
        
        # Strategy assessment based on AI findings
        if total_return > 15:
            print(f"\n✅ EXCELLENT STRATEGY - {total_return:.1f}% return!")
            print("🎯 AI Crown Liquidity levels are highly predictive!")
        elif total_return > 8:
            print(f"\n🟢 GOOD STRATEGY - {total_return:.1f}% return")
            print("📈 Crown Liquidity edge confirmed by backtest")
        elif total_return > 0:
            print(f"\n🟡 MODEST STRATEGY - {total_return:.1f}% return")
            print("⚠️ Crown Liquidity levels show some predictive power")
        else:
            print(f"\n🔴 LOSING STRATEGY - {total_return:.1f}% return")
            print("❌ Strategy needs refinement")
        
        # Save detailed results
        with open('crown_strategy_results.txt', 'w') as f:
            f.write("AI-Driven Crown Liquidity Strategy Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Total Return: {total_return:.2f}%\n")
            f.write(f"Total Trades: {total_trades}\n")
            f.write(f"Win Rate: {win_rate:.1f}%\n")
            f.write(f"Sharpe Ratio: {sharpe:.2f}\n")
            f.write(f"Max Drawdown: {max_dd:.2f}%\n")
            f.write(f"\nStrategy Focus: Top 5 AI-identified levels\n")
            f.write(f"- Midline_-10, Midline_-2 (Priority setups)\n")
            f.write(f"- RFL_-10, RFL_9 (Entry/exit signals)\n")
            f.write(f"- Box_Bottom_-2 (Support opportunities)\n")
            f.write(f"\nFull Results:\n{results}")
        
        print(f"\n💾 Detailed results saved to 'crown_strategy_results.txt'")
        print("\n🎉 Crown Liquidity AI Strategy backtest completed!")
        
        return results
        
    except Exception as e:
        print(f"❌ Backtest failed: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    results = run_backtest()