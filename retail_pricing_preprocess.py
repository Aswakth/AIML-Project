# retail_pricing_preprocess.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load CSV
df = pd.read_csv("retail_sales_with_seasonal_trends.csv")

# Keep relevant columns
df = df[['YEAR','MONTH','SUPPLIER','ITEM CODE','ITEM DESCRIPTION','ITEM TYPE',
         'RETAIL SALES','RETAIL TRANSFERS','WAREHOUSE SALES']]

# Fill missing values
df.fillna(0, inplace=True)

# Feature Engineering: Total Sales
df['Total_Sales'] = df['RETAIL SALES'] + df['WAREHOUSE SALES'] + df['RETAIL TRANSFERS']

# Convert categorical columns to string to avoid LabelEncoder errors
df['SUPPLIER'] = df['SUPPLIER'].astype(str)
df['ITEM TYPE'] = df['ITEM TYPE'].astype(str)

# Encode categorical columns
le_supplier = LabelEncoder()
le_item_type = LabelEncoder()
df['SUPPLIER_CODE'] = le_supplier.fit_transform(df['SUPPLIER'])
df['ITEM_TYPE_CODE'] = le_item_type.fit_transform(df['ITEM TYPE'])

# Add seasonal feature
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

df['SEASON'] = df['MONTH'].astype(int).apply(get_season)
le_season = LabelEncoder()
df['SEASON_CODE'] = le_season.fit_transform(df['SEASON'])

# Optional: Add Demand Score (Sales per Warehouse stock)
df['DEMAND_SCORE'] = df['Total_Sales'] / (df['WAREHOUSE SALES'] + 1)  # Avoid division by 0
df['DEMAND_SCORE'] = df['DEMAND_SCORE'].apply(lambda x: min(x, 1.0))

# Save preprocessed CSV
df.to_csv("retail_preprocessed.csv", index=False)
print("Preprocessed data saved as 'retail_preprocessed.csv'")
