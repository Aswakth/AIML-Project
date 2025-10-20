# retail_pricing_recommender.py
import pandas as pd
import numpy as np
import joblib

# Load preprocessed data
df = pd.read_csv("retail_preprocessed.csv")

# Load trained model
model = joblib.load("retail_pricing_model.pkl")

# Define features used in training
features = ['RETAIL SALES','RETAIL TRANSFERS','WAREHOUSE SALES',
            'SUPPLIER_CODE','ITEM_TYPE_CODE','MONTH','SEASON_CODE','DEMAND_SCORE']

X = df[features].copy()

# Replace infinities with NaN and fill missing values
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

# Clip extreme values to prevent float32 overflow
X['RETAIL SALES'] = X['RETAIL SALES'].clip(0, 1e6)
X['RETAIL TRANSFERS'] = X['RETAIL TRANSFERS'].clip(0, 1e6)
X['WAREHOUSE SALES'] = X['WAREHOUSE SALES'].clip(0, 1e6)
X['DEMAND_SCORE'] = X['DEMAND_SCORE'].clip(0, 1.0)

# Predict future sales
df['Predicted_Sales'] = model.predict(X)

# Simple dynamic pricing logic
df['Recommended_Price'] = df['RETAIL SALES'] * (1 + df['DEMAND_SCORE'] * 0.2)

# Calculate discount for reference
df['Discount_Percent'] = ((df['RETAIL SALES'] - df['Recommended_Price']) / df['RETAIL SALES']) * 100
df['Discount_Label'] = df['Discount_Percent'].apply(lambda x: "High" if x > 20 else "Medium" if x > 10 else "Low")

# Save final recommendations
df.to_csv("retail_final_recommendations.csv", index=False)
print("Final recommendations saved as 'retail_final_recommendations.csv'")
