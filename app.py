import streamlit as st
import pandas as pd
import joblib
import gdown
import os

st.title("🛒 Shopper Spectrum - Customer Insights & Recommendations")

# Step 1: Load item_similarity.pkl from Google Drive
item_file = "item_similarity.pkl"

if not os.path.exists(item_file):
    url = 'https://drive.google.com/file/d/1u8ZsGFasaSnSUiXNIZ_vum7P-rIoy6lV/view?usp=sharing'  
    gdown.download(url, item_file, quiet=False)

# Step 2: Load Models
kmeans = joblib.load("rfm_kmeans_model.pkl")
scaler = joblib.load("rfm_scaler.pkl")
pca = joblib.load("rfm_pca.pkl")
item_similarity = pd.read_pickle(item_file)

# Step 3: Interface Tabs
tab1, tab2 = st.tabs(["Product Recommender", "Customer Segment Predictor"])

# Product Recommendation Tab
with tab1:
    st.header("Product Recommendation System")
    product_code = st.text_input("Enter Product Name (e.g., WHITE HANGING HEART T-LIGHT HOLDER)")

    if st.button("Get Recommendations"):
        if product_code in item_similarity.columns:
            similar = item_similarity[product_code].sort_values(ascending=False)[1:6]
            st.write("Top 5 similar products:")
            for item in similar.index:
                st.markdown(f"- {item}")
        else:
            st.warning("Product not found!")

# Customer Segmentation Tab
with tab2:
    st.header("Customer Segmentation")

    rec = st.number_input("Recency (in days)", min_value=0)
    freq = st.number_input("Frequency (number of purchases)", min_value=0)
    mon = st.number_input("Monetary (total amount spent)", min_value=0.0)

    if st.button("Predict Segment"):
        input_data = [[rec, freq, mon]]

        # Step 1: Scale
        scaled_data = scaler.transform(input_data)

        # Step 2: Apply PCA
        reduced_data = pca.transform(scaled_data)

        # Step 3: Predict with KMeans
        cluster = kmeans.predict(reduced_data)[0]

        # Labeling
        if cluster == 0:
            segment = "High-Value Customer"
        elif cluster == 1:
            segment = "Regular Customer"
        elif cluster == 2:
            segment = "At-Risk Customer"
        else:
            segment = "Occasional Buyer"

        st.success(f" Predicted Segment: {segment}")
