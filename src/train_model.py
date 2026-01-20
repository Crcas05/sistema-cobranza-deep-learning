import numpy as np
import os

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# -----------------------------
# PATHS
# -----------------------------
PROCESSED_DATA_PATH = "data/processed/"
MODEL_PATH = "models/"

os.makedirs(MODEL_PATH, exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
print("📥 Cargando data procesada...")
X = np.load(f"{PROCESSED_DATA_PATH}/X.npy")
y = np.load(f"{PROCESSED_DATA_PATH}/y.npy")

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# -----------------------------
# ONE-HOT ENCODING TARGET
# -----------------------------
num_classes = len(np.unique(y))
y_cat = to_categorical(y, num_classes=num_classes)

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# MODEL DEFINITION
# -----------------------------
model = Sequential([
    Dense(64, activation="relu", input_shape=(X.shape[1],)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(num_classes, activation="softmax")
])

# -----------------------------
# COMPILE MODEL
# -----------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -----------------------------
# TRAIN MODEL
# -----------------------------
print("🚀 Entrenando modelo...")
history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=20,
    batch_size=64,
    verbose=1
)

# -----------------------------
# EVALUATE MODEL
# -----------------------------
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Accuracy en test: {accuracy:.4f}")

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save(f"{MODEL_PATH}/model_dl.h5")
print("💾 Modelo entrenado guardado en models/model_dl.h5")
