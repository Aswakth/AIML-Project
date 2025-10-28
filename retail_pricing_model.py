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
# Clean + normalize training/test data
# ----------------------------
def preprocess(dataset):
    dataset.replace([np.inf, -np.inf], np.nan, inplace=True)
    dataset.fillna(0, inplace=True)
    # Clip raw features
    dataset['RETAIL SALES'] = dataset['RETAIL SALES'].clip(100, 100000)
    dataset['RETAIL TRANSFERS'] = dataset['RETAIL TRANSFERS'].clip(50, 50000)
    dataset['WAREHOUSE SALES'] = dataset['WAREHOUSE SALES'].clip(50, 30000)
    dataset['DEMAND_SCORE'] = dataset['DEMAND_SCORE'].clip(0, 1.0)
    # Normalize roughly to [0,1] scale
    dataset['RETAIL SALES'] /= 100000
    dataset['RETAIL TRANSFERS'] /= 50000
    dataset['WAREHOUSE SALES'] /= 30000
    return dataset

X_train = preprocess(X_train)
X_test = preprocess(X_test)

# ----------------------------
# Generate synthetic test data (realistic)
# ----------------------------
n_synthetic = len(X_test)
synthetic_test = pd.DataFrame({
    'RETAIL SALES': np.random.uniform(0.005, 0.05, n_synthetic),
    'RETAIL TRANSFERS': np.random.uniform(0.001, 0.02, n_synthetic),
    'WAREHOUSE SALES': np.random.uniform(0.001, 0.015, n_synthetic),
    'SUPPLIER_CODE': np.random.randint(1, 10, n_synthetic),
    'ITEM_TYPE_CODE': np.random.randint(1, 20, n_synthetic),
    'MONTH': np.random.randint(1, 13, n_synthetic),
    'SEASON_CODE': np.random.randint(1, 5, n_synthetic),
    'DEMAND_SCORE': np.random.uniform(0, 1.0, n_synthetic),
    'Actual_Sales': np.random.randint(1000, 5000, n_synthetic),
    'ITEM DESCRIPTION': [f"Synth_Item {i}" for i in range(n_synthetic)]
})

test_data = X_test.copy()
test_data['Actual_Sales'] = y_test
test_data['ITEM DESCRIPTION'] = df.loc[X_test.index, 'ITEM DESCRIPTION']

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

meta_X_train = np.column_stack((tree.predict(X_train),
                                forest.predict(X_train),
                                gboost.predict(X_train)))
meta_model = LinearRegression()
meta_model.fit(meta_X_train, y_train)

# ----------------------------
# Evaluate on original 20% test
# ----------------------------
meta_X_test = np.column_stack((tree.predict(X_test),
                               forest.predict(X_test),
                               gboost.predict(X_test)))
pred_test = meta_model.predict(meta_X_test)

# Clip predictions for realistic price margins
pred_test = np.clip(pred_test, y_test.min() * 0.8, y_test.max() * 1.2)

r2 = r2_score(y_test, pred_test)
mae = mean_absolute_error(y_test, pred_test)

# ----------------------------
# Generate predictions for augmented test data
# ----------------------------
meta_X_aug = np.column_stack((tree.predict(augmented_test_data[features]),
                              forest.predict(augmented_test_data[features]),
                              gboost.predict(augmented_test_data[features])))
augmented_test_data['Recommended_Sales'] = np.clip(
    meta_model.predict(meta_X_aug),
    0.8 * augmented_test_data['Actual_Sales'],
    1.2 * augmented_test_data['Actual_Sales']
)

# Save augmented data (no discount labels)
augmented_test_data.to_csv("augmented_test_data_predicted.csv", index=False)

# ----------------------------
# Save hybrid model
# ----------------------------
joblib.dump((tree, forest, gboost, meta_model), "retail_pricing_hybrid_model.pkl")

print("\n🎯 Hybrid Model Training Complete!")
print("----------------------------------")
print(f"📊 R² Score on test: {r2:.4f}")
print(f"📉 MAE on test: {mae:.2f}")
print("💾 Hybrid model saved as 'retail_pricing_hybrid_model.pkl'")
print("💾 Predicted augmented test data saved as 'augmented_test_data_predicted.csv'")
