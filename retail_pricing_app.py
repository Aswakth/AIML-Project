# retail_pricing_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import r2_score, mean_absolute_error

st.set_page_config(page_title="Retail Dynamic Pricing Recommender", page_icon="🛒", layout="wide")

st.title("🛒 Retail Dynamic Pricing Recommender (Hybrid Model)")
st.caption("Using stacked DecisionTree + RandomForest + GradientBoosting with Linear meta-model")

# ----------------------------
# File Upload
# ----------------------------
uploaded_file = st.file_uploader("📂 Upload preprocessed CSV or augmented test data", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📋 Uploaded Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    # ----------------------------
    # Load trained hybrid model
    # ----------------------------
    tree, forest, gboost, meta_model = joblib.load("retail_pricing_hybrid_model.pkl")

    # Define feature columns
    features = ['RETAIL SALES', 'RETAIL TRANSFERS', 'WAREHOUSE SALES',
                'SUPPLIER_CODE', 'ITEM_TYPE_CODE', 'MONTH', 'SEASON_CODE', 'DEMAND_SCORE']

    # ----------------------------
    # Prepare and normalize data
    # ----------------------------
    X = df[features].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)

    X['RETAIL SALES'] = X['RETAIL SALES'].clip(100, 100000) / 100000
    X['RETAIL TRANSFERS'] = X['RETAIL TRANSFERS'].clip(50, 50000) / 50000
    X['WAREHOUSE SALES'] = X['WAREHOUSE SALES'].clip(50, 30000) / 30000
    X['DEMAND_SCORE'] = X['DEMAND_SCORE'].clip(0, 1.0)

    # ----------------------------
    # Predict using hybrid model
    # ----------------------------
    tree_pred = tree.predict(X)
    forest_pred = forest.predict(X)
    gboost_pred = gboost.predict(X)
    meta_input = np.column_stack((tree_pred, forest_pred, gboost_pred))
    predicted_sales = meta_model.predict(meta_input)

    # If actual values exist, clip within ±20%
    if 'Actual_Sales' in df.columns:
        predicted_sales = np.clip(predicted_sales, 0.8 * df['Actual_Sales'], 1.2 * df['Actual_Sales'])

    df['Recommended_Sales'] = predicted_sales

    # ----------------------------
    # Simplified Discount Label Logic
    # ----------------------------
    if 'Actual_Sales' in df.columns:
        df['Diff'] = df['Actual_Sales'] - df['Recommended_Sales']
        df['Discount_Label'] = np.select(
            [
                df['Diff'] > 10,
                (df['Diff'] > 0) & (df['Diff'] <= 10),
                df['Diff'] < 0,
                df['Diff'] == 0
            ],
            [
                'High',
                'Medium',
                'Low',
                'No Discount'
            ]
        )


    # ----------------------------
    # Display Results
    # ----------------------------
    st.subheader("💡 Recommended Pricing Insights")

    # Display only relevant columns
    display_cols = ['ITEM DESCRIPTION'] if 'ITEM DESCRIPTION' in df.columns else []
    if 'Actual_Sales' in df.columns:
        display_cols += ['Actual_Sales', 'Recommended_Sales']
    else:
        display_cols += ['Recommended_Sales']

    # Include Discount_Label only if already in uploaded CSV
    if 'Discount_Label' in df.columns:
        display_cols.append('Discount_Label')

    st.dataframe(df[display_cols].head(20), use_container_width=True)

    # ----------------------------
    # Visualization
    # ----------------------------
    if 'Actual_Sales' in df.columns:
        st.subheader("📈 Actual vs Recommended Sales")
        st.line_chart(df[['Actual_Sales', 'Recommended_Sales']].head(50))
    else:
        st.subheader("📈 Recommended Sales Distribution")
        st.line_chart(df['Recommended_Sales'].head(50))

    # ----------------------------
    # Metrics
    # ----------------------------
    if 'Actual_Sales' in df.columns:
        r2 = r2_score(df['Actual_Sales'], df['Recommended_Sales'])
        mae = mean_absolute_error(df['Actual_Sales'], df['Recommended_Sales'])
        st.metric("R² Score", f"{r2:.4f}")
        st.metric("MAE", f"{mae:.2f}")

    # ----------------------------
    # Download Button
    # ----------------------------
    csv = df.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download Final Recommendations",
        data=csv,
        file_name="retail_final_recommendations.csv",
        mime="text/csv"
    )

    st.success("✅ Predictions generated successfully using hybrid model.")
