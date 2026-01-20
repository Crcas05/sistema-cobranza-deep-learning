import pandas as pd
import numpy as np
import os
import joblib

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# -----------------------------
# PATHS
# -----------------------------
RAW_DATA_PATH = "data/raw/cobranza_sintetica.csv"
PROCESSED_DATA_PATH = "data/processed/"

os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
print("📥 Cargando dataset...")
df = pd.read_csv(RAW_DATA_PATH)

print(f"Dataset cargado con {df.shape[0]} registros y {df.shape[1]} columnas")

# -----------------------------
# TARGET & FEATURES
# -----------------------------
TARGET = "prioridad_cobranza"

X = df.drop(columns=[TARGET])
y = df[TARGET]

# -----------------------------
# ENCODING TARGET
# -----------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

joblib.dump(label_encoder, f"{PROCESSED_DATA_PATH}/label_encoder.pkl")

# -----------------------------
# ENCODING FEATURES
# -----------------------------
categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

print(f"Variables categóricas: {list(categorical_cols)}")
print(f"Variables numéricas: {list(numerical_cols)}")

X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

joblib.dump(scaler, f"{PROCESSED_DATA_PATH}/scaler.pkl")

# -----------------------------
# SAVE PROCESSED DATA
# -----------------------------
np.save(f"{PROCESSED_DATA_PATH}/X.npy", X_scaled)
np.save(f"{PROCESSED_DATA_PATH}/y.npy", y_encoded)

print("✅ Preprocesamiento completado")
print(f"X shape: {X_scaled.shape}")
print(f"y shape: {y_encoded.shape}")
