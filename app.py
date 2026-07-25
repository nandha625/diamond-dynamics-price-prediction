import streamlit as st
import pandas as pd
import numpy as np
import joblib

reg_model = joblib.load('models/best_regression_model.pkl')
selected_features = joblib.load('models/selected_features.pkl')
ordinal_encoder = joblib.load('models/ordinal_encoder.pkl')

cluster_model = joblib.load('models/best_cluster_model.pkl')
cluster_names = joblib.load('models/cluster_names.pkl')
cluster_scaler = joblib.load('models/cluster_scaler.pkl')

st.title("Diamond Dynamics - Price Prediction & Market Segmentation")

tab1, tab2 = st.tabs(["Price Prediction", "Market Segment Prediction"])

def carat_category(c):
    if c < 0.5:
        return 'Small'
    elif c < 1.0:
        return 'Medium'
    elif c < 2.0:
        return 'Large'
    else:
        return 'Very Large'

cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_order = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

with tab1:
    st.header("Predict Diamond Price (INR)")

    col1, col2 = st.columns(2)
    with col1:
        carat = st.number_input("Carat", min_value=0.1, max_value=5.0, value=1.0, step=0.01)
        depth = st.number_input("Depth (%)", min_value=40.0, max_value=80.0, value=61.5)
        table = st.number_input("Table (%)", min_value=40.0, max_value=80.0, value=57.0)
        x = st.number_input("Length (x, mm)", min_value=0.1, max_value=15.0, value=5.5)
        y = st.number_input("Width (y, mm)", min_value=0.1, max_value=15.0, value=5.5)
        z = st.number_input("Depth (z, mm)", min_value=0.1, max_value=15.0, value=3.4)
    with col2:
        cut = st.selectbox("Cut", cut_order)
        color = st.selectbox("Color", color_order)
        clarity = st.selectbox("Clarity", clarity_order)

    if st.button("Predict Price"):
        volume = x * y * z
        dimension_ratio = x / y
        cat = carat_category(carat)

        encoded = ordinal_encoder.transform([[cut, color, clarity, cat]])[0]
        cut_enc, color_enc, clarity_enc, carat_category_enc = encoded

        input_df = pd.DataFrame([{
            'carat': carat, 'depth': depth, 'table': table,
            'x': x, 'y': y, 'z': z, 'volume': volume,
            'dimension_ratio': dimension_ratio,
            'cut_enc': cut_enc, 'color_enc': color_enc,
            'clarity_enc': clarity_enc, 'carat_category_enc': carat_category_enc
        }])[selected_features]

        predicted_price = reg_model.predict(input_df)[0]
        st.success(f"Predicted Price: ₹{predicted_price:,.2f}")

with tab2:
    st.header("Predict Market Segment")

    col1, col2 = st.columns(2)
    with col1:
        carat2 = st.number_input("Carat", min_value=0.1, max_value=5.0, value=1.0, step=0.01, key="carat2")
        depth2 = st.number_input("Depth (%)", min_value=40.0, max_value=80.0, value=61.5, key="depth2")
        table2 = st.number_input("Table (%)", min_value=40.0, max_value=80.0, value=57.0, key="table2")
        x2 = st.number_input("Length (x, mm)", min_value=0.1, max_value=15.0, value=5.5, key="x2")
        y2 = st.number_input("Width (y, mm)", min_value=0.1, max_value=15.0, value=5.5, key="y2")
        z2 = st.number_input("Depth (z, mm)", min_value=0.1, max_value=15.0, value=3.4, key="z2")
    with col2:
        cut2 = st.selectbox("Cut", cut_order, key="cut2")
        color2 = st.selectbox("Color", color_order, key="color2")
        clarity2 = st.selectbox("Clarity", clarity_order, key="clarity2")

    if st.button("Predict Market Segment"):
        volume2 = x2 * y2 * z2
        encoded2 = ordinal_encoder.transform([[cut2, color2, clarity2, carat_category(carat2)]])[0]
        cut_enc2, color_enc2, clarity_enc2, _ = encoded2

        cluster_input = pd.DataFrame([{
            'carat': carat2, 'depth': depth2, 'table': table2,
            'x': x2, 'y': y2, 'z': z2, 'volume': volume2,
            'cut_enc': cut_enc2, 'color_enc': color_enc2, 'clarity_enc': clarity_enc2
        }])

        cluster_input_scaled = cluster_scaler.transform(cluster_input)
        cluster_pred = cluster_model.predict(cluster_input_scaled)[0]
        segment_name = cluster_names[cluster_pred]

        st.success(f"Market Segment: **{segment_name}**")