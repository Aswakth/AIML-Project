# retail_pricing_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# ----------------------------
# Load preprocessed data
# ----------------------------
df = pd.read_csv("retail_preprocessed.csv")

features = ['RETAIL SALES', 'RETAIL TRANSFERS', 'WAREHOUSE SALES',
            'SUPPLIER_CODE', 'ITEM_TYPE_CODE', 'MONTH', 'SEASON_CODE', 'DEMAND_SCORE']
X = df[features].copy()
y = df['Total_Sales']

# ----------------------------
# Split 80/20
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# Clean training/test data
# ----------------------------
for dataset in [X_train, X_test]:
    dataset.replace([np.inf, -np.inf], np.nan, inplace=True)
    dataset.fillna(0, inplace=True)
    dataset['RETAIL SALES'] = dataset['RETAIL SALES'].clip(0, 1e6)
    dataset['RETAIL TRANSFERS'] = dataset['RETAIL TRANSFERS'].clip(0, 1e6)
    dataset['WAREHOUSE SALES'] = dataset['WAREHOUSE SALES'].clip(0, 1e6)
    dataset['DEMAND_SCORE'] = dataset['DEMAND_SCORE'].clip(-0.5, 1.0)  # allow negative for discounts

# ----------------------------
# Generate synthetic test data
# ----------------------------
n_synthetic = len(X_test)
synthetic_test = pd.DataFrame({
    'RETAIL SALES': np.random.randint(500, 5000, size=n_synthetic),
    'RETAIL TRANSFERS': np.random.randint(100, 2000, size=n_synthetic),
    'WAREHOUSE SALES': np.random.randint(50, 1000, size=n_synthetic),
    'SUPPLIER_CODE': np.random.randint(1, 10, size=n_synthetic),
    'ITEM_TYPE_CODE': np.random.randint(1, 20, size=n_synthetic),
    'MONTH': np.random.randint(1, 13, size=n_synthetic),
    'SEASON_CODE': np.random.randint(1, 5, size=n_synthetic),
    'DEMAND_SCORE': np.random.uniform(-0.5, 1.0, size=n_synthetic),  # negative for variation
    'Actual_Sales': np.random.randint(500, 5000, size=n_synthetic),
    'ITEM DESCRIPTION': [f"Synth_Item {i}" for i in range(n_synthetic)]
})

# Original test data
test_data = X_test.copy()
test_data['Actual_Sales'] = y_test
test_data['ITEM DESCRIPTION'] = df.loc[X_test.index, 'ITEM DESCRIPTION']

# Augmented test set
augmented_test_data = pd.concat([test_data, synthetic_test], ignore_index=True)
augmented_test_data.to_csv("augmented_test_data.csv", index=False)
print("✅ Augmented test data saved as 'augmented_test_data.csv'")

# ----------------------------
# Train hybrid model
# ----------------------------
tree = DecisionTreeRegressor(max_depth=5, random_state=42)
forest = RandomForestRegressor(n_estimators=100, random_state=42)
gboost = GradientBoostingRegressor(n_estimators=100, random_state=42)

tree.fit(X_train, y_train)
forest.fit(X_train, y_train)
gboost.fit(X_train, y_train)

meta_X_train = np.column_stack((tree.predict(X_train), forest.predict(X_train), gboost.predict(X_train)))
meta_model = LinearRegression()
meta_model.fit(meta_X_train, y_train)

# ----------------------------
# Evaluate on original 20% test
# ----------------------------
meta_X_test = np.column_stack((tree.predict(X_test), forest.predict(X_test), gboost.predict(X_test)))
pred_test = meta_model.predict(meta_X_test)
r2 = r2_score(y_test, pred_test)
mae = mean_absolute_error(y_test, pred_test)

# ----------------------------
# Save hybrid model
# ----------------------------
joblib.dump((tree, forest, gboost, meta_model), "retail_pricing_hybrid_model.pkl")

print("\n🎯 Hybrid Model Training Complete!")
print("----------------------------------")
print(f"📊 R² Score on original test: {r2:.4f}")
print(f"📉 MAE on original test: {mae:.2f}")
print("💾 Hybrid model saved as 'retail_pricing_hybrid_model.pkl'")
print("💾 Augmented test data saved as 'augmented_test_data.csv'")
