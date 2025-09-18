import pandas as pd
from backtesting import Backtest, Strategy
from indicator import add_crown_liquidity_blocks_scalping_v2

# --- 1. Define the Final Trading Strategy ---
class CrownAIStrategy(Strategy):
    # Optimizable Parameters
    sl_points = 20
    tp_points = 100
    volatility_threshold = 15.0
    
    def init(self):
        # Calculate volatility
        price_changes = self.data.Close.to_series().diff()
        self.std_dev = price_changes.rolling(20).std()

        # Access to the Top 3 AI-Ranked Support Levels
        self.midline_minus_10 = self.I(lambda x: x, self.data.df['Midline_-10'], name="Midline_-10")
        self.midline_minus_2 = self.I(lambda x: x, self.data.df['Midline_-2'], name="Midline_-2")
        self.box_bottom_minus_2 = self.I(lambda x: x, self.data.df['Box_Bottom_-2'], name="Box_Bottom_-2")
        
    def next(self):
        price = self.data.Close[-1]
        sl = price - self.sl_points
        tp = price + self.tp_points

        # --- The Data-Proven Volatility Filter ---
        if self.std_dev[-1] > self.volatility_threshold:
            
            # --- AI-Driven Entry Logic ---
            if not self.position:
                if (self.data.Low[-1] < self.midline_minus_10[-1] and price > self.midline_minus_10[-1]) or \
                   (self.data.Low[-1] < self.midline_minus_2[-1] and price > self.midline_minus_2[-1]) or \
                   (self.data.Low[-1] < self.box_bottom_minus_2[-1] and price > self.box_bottom_minus_2[-1]):
                    self.buy(sl=sl, tp=tp)

# --- 2. Load Data and Apply Indicator ---
print("Loading data...")
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)
df_indicator = add_crown_liquidity_blocks_scalping_v2(df)

# --- 3. Run the Final Optimization ---
print("\nRunning FINAL optimization to find the best SL, TP, and Volatility Threshold...")
bt = Backtest(df_indicator, CrownAIStrategy, cash=100_000, margin=1/10)
stats_opt = bt.optimize(
    sl_points=range(10, 55, 5),
    tp_points=range(20, 155, 5),
    # Based on your analysis, we will test thresholds between the "bad" and "good" zones
    volatility_threshold=[i for i in range(12, 26, 2)], # Tests 12, 14, 16... 24
    maximize='Equity Final [$]',
    constraint=lambda p: p.sl_points < p.tp_points
)
print("--- FINAL OPTIMIZATION RESULTS ---")
print(stats_opt)
print("\n--- The Optimal Bot Parameters ---")
print(stats_opt._strategy)

# Plot the results of the best optimization run
bt.plot(plot_drawdown=True)