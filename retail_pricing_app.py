# retail_pricing_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import r2_score, mean_absolute_error

st.title("🛒 Retail Dynamic Pricing Recommender (Hybrid Model)")

uploaded_file = st.file_uploader("Upload preprocessed CSV or augmented test data", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    # Load hybrid model
    tree, forest, gboost, meta_model = joblib.load("retail_pricing_hybrid_model.pkl")

    features = [
        'RETAIL SALES', 'RETAIL TRANSFERS', 'WAREHOUSE SALES',
        'SUPPLIER_CODE', 'ITEM_TYPE_CODE', 'MONTH', 'SEASON_CODE', 'DEMAND_SCORE'
    ]
    X = df[features].copy()

    # Clean data
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)
    X['RETAIL SALES'] = X['RETAIL SALES'].clip(0, 1e6)
    X['RETAIL TRANSFERS'] = X['RETAIL TRANSFERS'].clip(0, 1e6)
    X['WAREHOUSE SALES'] = X['WAREHOUSE SALES'].clip(0, 1e6)
    X['DEMAND_SCORE'] = X['DEMAND_SCORE'].clip(-0.5, 1.0)

    # Hybrid predictions
    tree_pred = tree.predict(X)
    forest_pred = forest.predict(X)
    gboost_pred = gboost.predict(X)
    meta_input = np.column_stack((tree_pred, forest_pred, gboost_pred))
    df['Predicted_Sales'] = meta_model.predict(meta_input)

    # Dynamic pricing with realistic discount variation
    df['Recommended_Price'] = df['Predicted_Sales'] * (1 - df['DEMAND_SCORE'] * 0.2)
    df['Discount_Percent'] = np.clip(
        ((df['RETAIL SALES'] - df['Recommended_Price']) / df['RETAIL SALES']) * 100, 0, 50
    )
    df['Discount_Label'] = df['Discount_Percent'].apply(
        lambda x: "High" if x > 30 else "Medium" if x > 15 else "Low"
    )

    # Show table
    show_cols = ['RETAIL SALES', 'Predicted_Sales', 'Recommended_Price', 'Discount_Percent', 'Discount_Label']
    if 'ITEM DESCRIPTION' in df.columns:
        show_cols = ['ITEM DESCRIPTION'] + show_cols
    st.subheader("💡 Recommended Prices (Hybrid Prediction)")
    st.dataframe(df[show_cols].head(20))

    # Chart
    st.subheader("📊 Retail vs Predicted vs Recommended Price")
    st.line_chart(df[['RETAIL SALES','Predicted_Sales','Recommended_Price']].head(50))

    # Performance metrics
    if 'Actual_Sales' in df.columns:
        r2 = r2_score(df['Actual_Sales'], df['Predicted_Sales'])
        mae = mean_absolute_error(df['Actual_Sales'], df['Predicted_Sales'])
        st.subheader("📈 Model Performance on Uploaded Data")
        st.write(f"**R² Score:** {r2:.4f}")
        st.write(f"**MAE:** {mae:.2f}")

    # CSV download
    csv = df.to_csv(index=False).encode()
    st.download_button("Download Recommendations CSV", data=csv, file_name="retail_final_recommendations.csv", mime="text/csv")
    st.success("✅ Predictions generated using Hybrid Model successfully!")
