import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --- IMPORTANT: This assumes your indicator code is in a file named 'indicator.py' ---
from indicator import add_crown_liquidity_blocks_scalping_v2

# --- 1. Load Data and Apply Indicator ---
print("Loading data and applying indicator...")
df = pd.read_csv('nq_5min_data.csv', index_col='Timestamp', parse_dates=True)
df_indicator = add_crown_liquidity_blocks_scalping_v2(df)

# --- 2. Define the Target (What we want to predict) ---
# We'll define a simple target: did the price go up or down by a certain amount
# within the next 6 bars (30 minutes)?
future_window = 6
price_change_threshold = 0.1 / 100 # 0.1% price change

# Calculate future price changes
df_indicator['future_change'] = df_indicator['Close'].shift(-future_window) / df_indicator['Close'] - 1

# Create the target variable: 1 for up, -1 for down, 0 for neutral
df_indicator['Target'] = 0
df_indicator.loc[df_indicator['future_change'] > price_change_threshold, 'Target'] = 1
df_indicator.loc[df_indicator['future_change'] < -price_change_threshold, 'Target'] = -1

# --- 3. Define Features (What the AI uses to predict) ---
# We will use ALL the raw line and box levels from your indicator as features
feature_cols = [col for col in df_indicator.columns if 'RFL' in col or 'Midline' in col or 'Box' in col]

# Prepare our X (features) and y (target) data
df_indicator = df_indicator.dropna()
X = df_indicator[feature_cols]
y = df_indicator['Target']

# --- 4. Split Data into Training and Testing Sets ---
# We train the AI on the first 80% of the data and test it on the last 20%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# --- 5. Train the Random Forest AI ---
print("Training the Random Forest AI...")
# n_estimators is the number of "experts" in our "room"
# n_jobs=-1 uses all your CPU cores to speed up training
rf_model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
rf_model.fit(X_train, y_train)
print("Training complete.")

# --- 6. Analyze the Results: Feature Importance ---
print("\n--- AI Analysis: Most Important Indicator Levels ---")
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({'Feature': feature_cols, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

# Print the top 15 most important features
print(feature_importance_df.head(15))

# You can also check the model's accuracy on unseen data, but importance is our focus
accuracy = rf_model.score(X_test, y_test)
print(f"\nModel accuracy on unseen test data: {accuracy:.2%}")