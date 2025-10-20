# retail_pricing_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
import joblib

# Load preprocessed data
df = pd.read_csv("retail_preprocessed.csv")

# Features and target
X = df[['RETAIL SALES','RETAIL TRANSFERS','WAREHOUSE SALES',
        'SUPPLIER_CODE','ITEM_TYPE_CODE','MONTH','SEASON_CODE','DEMAND_SCORE']].copy()
y = df['Total_Sales']  # Predict future sales (proxy for price recommendation)

# Replace infinities with NaN and fill NaNs
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

# Clip extremely large values to avoid float32 overflow
X['RETAIL SALES'] = X['RETAIL SALES'].clip(0, 1e6)
X['RETAIL TRANSFERS'] = X['RETAIL TRANSFERS'].clip(0, 1e6)
X['WAREHOUSE SALES'] = X['WAREHOUSE SALES'].clip(0, 1e6)
X['DEMAND_SCORE'] = X['DEMAND_SCORE'].clip(0, 1.0)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree Regressor
model = DecisionTreeRegressor(max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "retail_pricing_model.pkl")
print("Model saved as 'retail_pricing_model.pkl'")
