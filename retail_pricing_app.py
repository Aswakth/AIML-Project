# retail_pricing_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("🛒 Retail Dynamic Pricing Recommender")

# Upload preprocessed CSV
uploaded_file = st.file_uploader("Upload preprocessed retail CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    # Load trained model
    model = joblib.load("retail_pricing_model.pkl")

    # Features for prediction
    features = ['RETAIL SALES','RETAIL TRANSFERS','WAREHOUSE SALES',
                'SUPPLIER_CODE','ITEM_TYPE_CODE','MONTH','SEASON_CODE','DEMAND_SCORE']

    # Make a safe copy to avoid SettingWithCopyWarning
    X = df[features].copy()

    # Clean data: replace infinities and NaNs
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)

    # Clip extreme values
    X['RETAIL SALES'] = X['RETAIL SALES'].clip(0, 1e6)
    X['RETAIL TRANSFERS'] = X['RETAIL TRANSFERS'].clip(0, 1e6)
    X['WAREHOUSE SALES'] = X['WAREHOUSE SALES'].clip(0, 1e6)
    X['DEMAND_SCORE'] = X['DEMAND_SCORE'].clip(0, 1.0)

    # Predict future sales
    df['Predicted_Sales'] = model.predict(X)

    # Dynamic pricing recommendation
    df['Recommended_Price'] = df['RETAIL SALES'] * (1 + df['DEMAND_SCORE']*0.2)
    df['Discount_Percent'] = ((df['RETAIL SALES'] - df['Recommended_Price']) / df['RETAIL SALES']) * 100
    df['Discount_Label'] = df['Discount_Percent'].apply(lambda x: "High" if x>20 else "Medium" if x>10 else "Low")

    # Show recommendations
    st.subheader("💡 Recommended Prices")
    st.dataframe(df[['ITEM DESCRIPTION','RETAIL SALES','Recommended_Price','Discount_Percent','Discount_Label']].head(20))

    # Chart visualization
    st.subheader("📊 Retail Sales vs Recommended Price")
    st.line_chart(df[['RETAIL SALES','Recommended_Price']].head(50))

    # CSV download
    csv = df.to_csv(index=False).encode()
    st.download_button("Download Recommendations CSV", data=csv, file_name="retail_final_recommendations.csv")
