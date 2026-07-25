# Diamond Dynamics - Price Prediction & Market Segmentation

Predicts diamond prices (INR) and classifies diamonds into market segments using regression models and K-Means clustering.

## Dataset
- 53,940 diamonds, 10 features (carat, cut, color, clarity, depth, table, price, x, y, z)
- Cleaned: removed duplicates, fixed invalid zero dimensions, converted price to INR

## Approach
- **EDA & Feature Engineering:** log-transformed skewed features, outlier capping (IQR), engineered volume, price_per_carat, dimension_ratio, carat_category
- **Price Prediction:** trained Linear Regression, Decision Tree, Random Forest, KNN, and XGBoost. Best model: **XGBoost (R² = 0.983)**
- **Market Segmentation:** K-Means clustering (k=4, selected via elbow method + silhouette score), labeled as Budget Small, Mid-Range, Premium, and Luxury Large Diamonds

## App
Interactive Streamlit app with two modules:
1. **Price Prediction** – enter diamond attributes, get predicted price in INR
2. **Market Segment Prediction** – classify a diamond into its market segment

## Tech Stack
Python, pandas, scikit-learn, XGBoost, Streamlit

## Run Locally
```
pip install -r requirements.txt
streamlit run app.py
```