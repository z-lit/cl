import pandas as pd
import numpy as np
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
from indicator import add_crown_liquidity_blocks_scalping_v2
import warnings
warnings.filterwarnings('ignore')

class CrownLiquidityStrategy(Strategy):
    """
    AI-Driven Crown Liquidity Blocks Trading Strategy
    
    Based on Random Forest analysis identifying top 5 predictive levels:
    - Midline_-10, Midline_-2 (Primary Focus)
    - RFL_-10, RFL_9 (Entry/Exit Signals)
    - Box_Bottom_-2 (Support Opportunities)
    """
    
    # Strategy Parameters
    lookback_period = 20
    risk_per_trade = 0.02  # 2% risk per trade
    stop_loss_atr_multiplier = 2.0
    take_profit_ratio = 2.0  # Risk:Reward 1:2
    
    def init(self):
        """Initialize strategy indicators and variables"""
        # Calculate Crown Liquidity Blocks indicator on a copy of the data
        df_with_crown = add_crown_liquidity_blocks_scalping_v2(self.data.df.copy())
        
        # Debug: Check if Crown Liquidity levels are being calculated
        crown_cols = [col for col in df_with_crown.columns if any(x in col for x in ['Midline', 'RFL', 'Box_Bottom'])]
        print(f"Crown Liquidity columns found: {crown_cols}")
        
        # Check for non-null values in key columns
        for col in ['Midline_-10', 'Midline_-2', 'RFL_-10', 'RFL_9', 'Box_Bottom_-2']:
            if col in df_with_crown.columns:
                non_null_count = df_with_crown[col].notna().sum()
                print(f"{col}: {non_null_count} non-null values")
        
        print(f"Data loaded successfully: {len(df_with_crown)} rows")
        print(f"Date range: {df_with_crown.index[0]} to {df_with_crown.index[-1]}")
        print()
        
        # Extract predictive levels as arrays for faster access
        self.midline_minus_10 = df_with_crown.get('Midline_-10', pd.Series([np.nan] * len(df_with_crown))).values
        self.midline_minus_2 = df_with_crown.get('Midline_-2', pd.Series([np.nan] * len(df_with_crown))).values
        self.rfl_minus_10 = df_with_crown.get('RFL_-10', pd.Series([np.nan] * len(df_with_crown))).values
        self.rfl_9 = df_with_crown.get('RFL_9', pd.Series([np.nan] * len(df_with_crown))).values
        self.box_bottom_minus_2 = df_with_crown.get('Box_Bottom_-2', pd.Series([np.nan] * len(df_with_crown))).values
        
        # Debug: Check if arrays are properly assigned
        print(f"Array lengths - ML10: {len(self.midline_minus_10)}, ML2: {len(self.midline_minus_2)}, RFL10: {len(self.rfl_minus_10)}, RFL9: {len(self.rfl_9)}, BB2: {len(self.box_bottom_minus_2)}")
        print(f"Sample values at different indices:")
        for i in [20, 100, 500, 1000, 5000]:
            if i < len(self.midline_minus_10):
                print(f"  Index {i}: ML10={self.midline_minus_10[i]}, ML2={self.midline_minus_2[i]}, RFL10={self.rfl_minus_10[i]}")
        
        # Check actual DataFrame values
        print(f"DataFrame sample values:")
        for i in [20, 100, 500, 1000, 5000]:
            if i < len(df_with_crown):
                print(f"  Index {i}: ML10={df_with_crown.iloc[i]['Midline_-10'] if 'Midline_-10' in df_with_crown.columns else 'N/A'}, ML2={df_with_crown.iloc[i]['Midline_-2'] if 'Midline_-2' in df_with_crown.columns else 'N/A'}")
                break  # Just check one to avoid too much output
        
        # Calculate ATR for dynamic stop losses using pandas DataFrame
        df = self.data.df
        high = df['High']
        low = df['Low']
        close = df['Close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        self.atr = true_range.rolling(window=14).mean().values
        
        print(f"ATR calculated: {len(self.atr)} values, first non-null at index {pd.Series(self.atr).first_valid_index()}")
        print(f"Sample ATR values: {self.atr[20:25]}")
        
        # Trading state variables
        self.entry_price = None
        self.stop_loss = None
        self.take_profit = None
        
    def next(self):
        """Execute trading logic on each bar"""
        current_idx = len(self.data) - 1
        
        # Debug: Confirm next() is being called
        if current_idx < 5 or current_idx % 1000 == 0:
            print(f"next() called for bar {current_idx}")
        
        current_price = self.data.Close[-1]
        current_high = self.data.High[-1]
        current_low = self.data.Low[-1]
        
        # Skip if not enough data
        if current_idx < self.lookback_period:
            return
            
        # Get current indicator values
        midline_10 = self.midline_minus_10[current_idx]
        midline_2 = self.midline_minus_2[current_idx]
        rfl_10 = self.rfl_minus_10[current_idx]
        rfl_9 = self.rfl_9[current_idx]
        box_bottom_2 = self.box_bottom_minus_2[current_idx]
        current_atr = self.atr[current_idx]
        
        # Debug: Print first few signals to understand what's happening
        if current_idx < 10:
            print(f"Bar {current_idx}: Price={current_price:.2f}, ML10={midline_10:.2f if not pd.isna(midline_10) else 'NaN'}, ML2={midline_2:.2f if not pd.isna(midline_2) else 'NaN'}, RFL10={rfl_10:.2f if not pd.isna(rfl_10) else 'NaN'}, RFL9={rfl_9:.2f if not pd.isna(rfl_9) else 'NaN'}, BB2={box_bottom_2:.2f if not pd.isna(box_bottom_2) else 'NaN'}")
        
        # Skip if ATR is not available or Crown Liquidity indicators are warming up
        if current_idx < 500 or pd.isna(self.atr[current_idx]):
            return
        
        # Skip if any of the key liquidity levels are NaN
        if (pd.isna(midline_10) or pd.isna(midline_2) or pd.isna(rfl_10) or 
            pd.isna(rfl_9) or pd.isna(box_bottom_2)):
            return
        
        # Debug: Print a few bars after warm-up to see strategy logic
        if current_idx in [500, 501, 502, 1000, 2000]:
            print(f"\nBar {current_idx} - Strategy Logic Check:")
            print(f"  Price: {current_price:.2f}, High: {current_high:.2f}, Low: {current_low:.2f}")
            print(f"  ML10: {midline_10:.2f}, ML2: {midline_2:.2f}")
            print(f"  RFL10: {rfl_10:.2f}, RFL9: {rfl_9:.2f}, BB2: {box_bottom_2:.2f}")
            print(f"  Position: {self.position}")
            
            # Check signal conditions
            long_signal = self._get_long_signal(current_price, current_low, midline_10, midline_2, rfl_10, rfl_9, box_bottom_2)
            short_signal = self._get_short_signal(current_price, current_high, midline_10, midline_2, rfl_10, rfl_9, box_bottom_2)
            print(f"  Long Signal: {long_signal}, Short Signal: {short_signal}")
            
        # Exit Logic - Check stops first
        if self.position:
            if self.position.is_long:
                # Long position exit conditions
                if (current_low <= self.stop_loss or 
                    current_high >= self.take_profit or
                    self._should_exit_long(current_price, rfl_10, rfl_9)):
                    self.position.close()
                    self._reset_trade_variables()
            elif self.position.is_short:
                # Short position exit conditions
                if (current_high >= self.stop_loss or 
                    current_low <= self.take_profit or
                    self._should_exit_short(current_price, rfl_10, rfl_9)):
                    self.position.close()
                    self._reset_trade_variables()
        
        # Entry Logic - Only if no position
        if not self.position:
            # Long Entry Signals
            long_signal = self._get_long_signal(current_price, current_low, 
                                              midline_10, midline_2, rfl_10, 
                                              rfl_9, box_bottom_2)
            
            # Short Entry Signals  
            short_signal = self._get_short_signal(current_price, current_high,
                                                midline_10, midline_2, rfl_10,
                                                rfl_9, box_bottom_2)
            
            if long_signal:
                if current_idx in [500, 501, 502, 1000, 2000]:
                    print(f"  Attempting to enter LONG at {current_price:.2f}")
                self._enter_long(current_price, self.atr[current_idx])
            elif short_signal:
                if current_idx in [500, 501, 502, 1000, 2000]:
                    print(f"  Attempting to enter SHORT at {current_price:.2f}")
                self._enter_short(current_price, self.atr[current_idx])
    
    def _get_long_signal(self, price, low, midline_10, midline_2, rfl_10, rfl_9, box_bottom_2):
        """Identify long entry opportunities based on AI findings"""
        signals = []
        
        # Primary Focus: Trades near Midline levels (increased tolerance)
        if not pd.isna(midline_10) and abs(price - midline_10) / price < 0.03:  # Within 3%
            signals.append(True)
        if not pd.isna(midline_2) and abs(price - midline_2) / price < 0.03:
            signals.append(True)
            
        # Entry trigger: RFL levels (more flexible conditions)
        if not pd.isna(rfl_10) and price > rfl_10 * 0.97:  # Near or above RFL_-10 (3% tolerance)
            signals.append(True)
        if not pd.isna(rfl_9) and price > rfl_9 * 0.97:  # Near or above RFL_9 (3% tolerance)
            signals.append(True)
            
        # Support opportunity: Box Bottom (more flexible)
        if not pd.isna(box_bottom_2) and price > box_bottom_2 * 0.97:  # Near or above Box_Bottom (3% tolerance)
            signals.append(True)
            
        return len(signals) >= 1  # Require at least 1 signal (less restrictive)
    
    def _get_short_signal(self, price, high, midline_10, midline_2, rfl_10, rfl_9, box_bottom_2):
        """Identify short entry opportunities based on AI findings"""
        signals = []
        
        # Primary Focus: Trades near Midline levels (resistance, increased tolerance)
        if not pd.isna(midline_10) and abs(price - midline_10) / price < 0.03:  # Within 3%
            signals.append(True)
        if not pd.isna(midline_2) and abs(price - midline_2) / price < 0.03:
            signals.append(True)
            
        # Entry trigger: RFL levels (more flexible conditions)
        if not pd.isna(rfl_9) and price < rfl_9 * 1.03:  # Near or below RFL_9 (3% tolerance)
            signals.append(True)
        if not pd.isna(rfl_10) and price < rfl_10 * 1.03:  # Near or below RFL_-10 (3% tolerance)
            signals.append(True)
            
        return len(signals) >= 1  # Require at least 1 signal (less restrictive)
    
    def _should_exit_long(self, price, rfl_10, rfl_9):
        """Additional long exit conditions based on RFL levels"""
        # Exit if price breaks below key RFL support
        if not pd.isna(rfl_10) and price < rfl_10:
            return True
        return False
    
    def _should_exit_short(self, price, rfl_10, rfl_9):
        """Additional short exit conditions based on RFL levels"""
        # Exit if price breaks above key RFL resistance
        if not pd.isna(rfl_9) and price > rfl_9:
            return True
        return False
    
    def _enter_long(self, price, atr):
        """Enter long position with risk management"""
        print(f"    _enter_long called: price={price:.2f}, atr={atr:.2f}")
        
        self.entry_price = price
        self.stop_loss = price - (self.stop_loss_atr_multiplier * atr)
        self.take_profit = price + (self.take_profit_ratio * self.stop_loss_atr_multiplier * atr)
        
        # Calculate position size based on risk
        risk_amount = self.equity * self.risk_per_trade
        stop_distance = price - self.stop_loss
        print(f"    Risk calc: equity={self.equity:.2f}, risk_amount={risk_amount:.2f}, stop_distance={stop_distance:.2f}")
        
        if stop_distance > 0:
            position_size = risk_amount / (stop_distance * price)  # Fraction of equity
            position_size = max(0.01, min(0.95, position_size))  # Clamp between 1% and 95%
            print(f"    Position size: {position_size:.4f}, executing buy...")
            self.buy(size=position_size)
            print(f"    Buy executed, position: {self.position}")
        else:
            print(f"    ERROR: Invalid stop distance: {stop_distance}")
    
    def _enter_short(self, price, atr):
        """Enter short position with risk management"""
        print(f"    _enter_short called: price={price:.2f}, atr={atr:.2f}")
        
        self.entry_price = price
        self.stop_loss = price + (self.stop_loss_atr_multiplier * atr)
        self.take_profit = price - (self.take_profit_ratio * self.stop_loss_atr_multiplier * atr)
        
        # Calculate position size based on risk
        risk_amount = self.equity * self.risk_per_trade
        stop_distance = self.stop_loss - price
        print(f"    Risk calc: equity={self.equity:.2f}, risk_amount={risk_amount:.2f}, stop_distance={stop_distance:.2f}")
        
        if stop_distance > 0:
            position_size = risk_amount / (stop_distance * price)  # Fraction of equity
            position_size = max(0.01, min(0.95, position_size))  # Clamp between 1% and 95%
            print(f"    Position size: {position_size:.4f}, executing sell...")
            self.sell(size=position_size)
            print(f"    Sell executed, position: {self.position}")
        else:
            print(f"    ERROR: Invalid stop distance: {stop_distance}")
    
    def _reset_trade_variables(self):
        """Reset trade tracking variables"""
        self.entry_price = None
        self.stop_loss = None
        self.take_profit = None

def load_data():
    """Load and prepare NQ 5-minute data"""
    try:
        df = pd.read_csv('nq_5min_data.csv')
        df['Datetime'] = pd.to_datetime(df['Timestamp'])
        df.set_index('Datetime', inplace=True)
        df.drop('Timestamp', axis=1, inplace=True)
        
        # Ensure required columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        print(f"Data loaded successfully: {len(df)} rows")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        return df
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def run_backtest():
    """Execute the Crown Liquidity backtest"""
    print("=" * 60)
    print("CROWN LIQUIDITY BLOCKS - AI TRADING STRATEGY BACKTEST")
    print("=" * 60)
    print("\nBased on Random Forest Analysis - Top 5 Predictive Levels:")
    print("• Midline_-10, Midline_-2 (Primary Focus)")
    print("• RFL_-10, RFL_9 (Entry/Exit Signals)")
    print("• Box_Bottom_-2 (Support Opportunities)")
    print("\n" + "-" * 60)
    
    # Load data
    data = load_data()
    if data is None:
        return
    
    # Initialize backtest
    bt = Backtest(data, CrownLiquidityStrategy, cash=100000, commission=0.002)
    
    # Run backtest
    print("\nRunning backtest...")
    results = bt.run()
    
    # Display results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    
    print(f"\nPERFORMANCE METRICS:")
    print(f"• Start Date: {results['Start']}")
    print(f"• End Date: {results['End']}")
    print(f"• Duration: {results['Duration']}")
    print(f"• Initial Equity: ${results['Start']:,.2f}")
    print(f"• Final Equity: ${results['End']:,.2f}")
    print(f"• Total Return: {results['Return [%]']:.2f}%")
    print(f"• Annualized Return: {results['Return (Ann.) [%]']:.2f}%")
    print(f"• Volatility (Ann.): {results['Volatility (Ann.) [%]']:.2f}%")
    print(f"• Sharpe Ratio: {results['Sharpe Ratio']:.2f}")
    print(f"• Max Drawdown: {results['Max. Drawdown [%]']:.2f}%")
    
    print(f"\nTRADING STATISTICS:")
    print(f"• Total Trades: {results['# Trades']}")
    print(f"• Win Rate: {results['Win Rate [%]']:.2f}%")
    print(f"• Best Trade: {results['Best Trade [%]']:.2f}%")
    print(f"• Worst Trade: {results['Worst Trade [%]']:.2f}%")
    print(f"• Average Trade: {results['Avg. Trade [%]']:.2f}%")
    print(f"• Profit Factor: {results['Profit Factor']:.2f}")
    
    print(f"\nRISK METRICS:")
    print(f"• Calmar Ratio: {results['Calmar Ratio']:.2f}")
    print(f"• Max Drawdown Duration: {results['Max. Drawdown Duration']}")
    
    # Generate performance summary
    print("\n" + "=" * 60)
    print("AI STRATEGY PERFORMANCE SUMMARY")
    print("=" * 60)
    
    if results['Return [%]'] > 0:
        print(f"✅ PROFITABLE STRATEGY: +{results['Return [%]']:.2f}% total return")
    else:
        print(f"❌ LOSING STRATEGY: {results['Return [%]']:.2f}% total return")
        
    if results['Win Rate [%]'] > 50:
        print(f"✅ POSITIVE WIN RATE: {results['Win Rate [%]']:.2f}%")
    else:
        print(f"⚠️  LOW WIN RATE: {results['Win Rate [%]']:.2f}%")
        
    if results['Sharpe Ratio'] > 1.0:
        print(f"✅ GOOD RISK-ADJUSTED RETURNS: Sharpe {results['Sharpe Ratio']:.2f}")
    else:
        print(f"⚠️  POOR RISK-ADJUSTED RETURNS: Sharpe {results['Sharpe Ratio']:.2f}")
    
    print("\n" + "-" * 60)
    print("Strategy based on AI-identified Crown Liquidity levels")
    print("Model Accuracy: 83.44% | Top 5 Predictive Features")
    print("-" * 60)
    
    return results

if __name__ == "__main__":
    results = run_backtest()