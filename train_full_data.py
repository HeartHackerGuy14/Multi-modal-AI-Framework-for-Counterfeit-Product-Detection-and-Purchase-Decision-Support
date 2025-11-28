"""
train_full_data.py

- Loads CSV (path set by DATA_PATH)
- Detects/matches required columns (flexible mapping)
- Preprocesses (fills missing categorical values, numeric price conversion)
- Trains RandomForestRegressor on 100% of data (no test split)
- Saves: model (joblib), encoders (joblib), product lookup CSV

Run:
    python train_full_data.py
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

# --- CONFIG ---
DATA_PATH = r"C:\Users\Vishwa Murugan\Desktop\Product Project\product_catalog_100000_with_company.csv"  # change if needed
OUT_DIR = r"C:\Users\Vishwa Murugan\Desktop\Product Project\Output"                            # where artifacts are written
os.makedirs(OUT_DIR, exist_ok=True)

# --- Load CSV ---
print("Loading CSV:", DATA_PATH)
df_raw = pd.read_csv(DATA_PATH)
print("CSV shape:", df_raw.shape)
print("Original columns:", df_raw.columns.tolist())

# --- Flexible column mapping ---
cols_lower = {c.lower(): c for c in df_raw.columns}
candidates = {
    "category": ["category", "cat", "product_category"],
    "company_name": ["company_name", "company", "brand", "companyname"],
    "product_name": ["product_name", "product", "name", "productname"],
    "product_code": ["product_code", "code", "productcode", "sku"],
    "color": ["color", "colour"],
    "min_price": ["min_price", "price_min_inr", "price_min", "minprice", "price_min"],
    "max_price": ["max_price", "price_max_inr", "price_max", "maxprice", "price_max"]
}
col_map = {}
for target, variants in candidates.items():
    found = None
    for v in variants:
        if v.lower() in cols_lower:
            found = cols_lower[v.lower()]
            break
    # try contains as fallback
    if not found:
        for orig in df_raw.columns:
            low = orig.lower()
            for v in variants:
                if v.lower() in low:
                    found = orig
                    break
            if found:
                break
    if found:
        col_map[target] = found

print("Detected column mapping:", col_map)

required = ["category","company_name","product_name","product_code","color","min_price","max_price"]
missing = [r for r in required if r not in col_map]
if missing:
    raise ValueError(f"Could not find required columns in CSV. Missing: {missing}")

# --- Build working df with standard names ---
df = pd.DataFrame()
for std, orig in col_map.items():
    df[std] = df_raw[orig]

# Normalize categorical columns
for c in ["category","company_name","product_name","product_code","color"]:
    df[c] = df[c].fillna("unknown").astype(str)

# Convert prices
df["min_price"] = pd.to_numeric(df["min_price"], errors="coerce")
df["max_price"] = pd.to_numeric(df["max_price"], errors="coerce")

# Drop rows missing price information
before = len(df)
df = df.dropna(subset=["min_price","max_price"])
after = len(df)
print(f"Dropped {before-after} rows with missing price info. Remaining: {len(df)}")

# Create target: average of min and max
df["target_price"] = ((df["min_price"] + df["max_price"]) / 2.0).astype(float)

# --- Encode categorical columns ---
categorical_cols = ["category","company_name","product_name","product_code","color"]
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col + "_le"] = le.fit_transform(df[col].astype(str))
    encoders[col] = le
    print(f"Encoded {col}: {len(le.classes_)} classes")

# Prepare features and target
X_cols = [c + "_le" for c in categorical_cols]
X = df[X_cols].values
y = df["target_price"].values
print("Feature shape:", X.shape, "Target shape:", y.shape)

# --- Train RandomForest on full data (no test split) ---
# Warning: training on all data risks overfitting (you requested 100% train)
print("Training RandomForest on full data...")
# Use lighter parameters if memory is limited
rf = RandomForestRegressor(n_estimators=30, max_depth=12, n_jobs=1, random_state=42)
rf.fit(X, y)
print("Training complete.")

# --- Save artifacts ---
model_path = os.path.join(OUT_DIR, "rf_model_full_train.joblib")
enc_path = os.path.join(OUT_DIR, "label_encoders.joblib")
lookup_path = os.path.join(OUT_DIR, "product_lookup_full.csv")

joblib.dump(rf, model_path)
joblib.dump(encoders, enc_path)
df[["category","company_name","product_name","product_code","color","min_price","max_price"]].to_csv(lookup_path, index=False)

print("Saved model:", model_path)
print("Saved encoders:", enc_path)
print("Saved lookup CSV:", lookup_path)
print("All done. You can now run the streamlit app to interact with the model.")
