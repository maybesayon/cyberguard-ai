"""
train.py — Train baseline RandomForest + MLP (Neural Network) models.
Uses scikit-learn MLPClassifier as the neural network (TF-compatible interface).
To swap in TensorFlow, see the commented block at the bottom.
Run:  python src/train.py
"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score
)

sys.path.insert(0, os.path.dirname(__file__))
from generate_data import generate_logs
from preprocess import load_and_clean, engineer_features, get_X_y, FEATURE_COLS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "logs.csv")


def ensure_data():
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print("Generating synthetic data...")
        df = generate_logs()
        df.to_csv(DATA_PATH, index=False)
    return DATA_PATH


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = ensure_data()

    df = load_and_clean(path)
    df = engineer_features(df)
    X, y = get_X_y(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Baseline: Random Forest ──────────────────────────────────────────────
    print("\n=== Random Forest Baseline ===")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    rf_preds  = rf.predict(X_test)
    rf_report = classification_report(y_test, rf_preds, output_dict=True)
    print(classification_report(y_test, rf_preds))

    with open(os.path.join(MODELS_DIR, "rf_model.pkl"), "wb") as f:
        pickle.dump(rf, f)

    # ── Scale for neural net ─────────────────────────────────────────────────
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # ── Neural Network (MLP) ─────────────────────────────────────────────────
    # Architecture mirrors the TensorFlow model: 64 → 32 → 16 → 1
    # Swap with TensorFlow Sequential by uncommenting the block at bottom.
    print("\n=== Neural Network (MLP Classifier) ===")
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),
        activation="relu",
        solver="adam",
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=10,
        verbose=False,
    )
    mlp.fit(X_train_s, y_train)

    tf_probs  = mlp.predict_proba(X_test_s)[:, 1]
    tf_preds  = (tf_probs > 0.5).astype(int)
    tf_report = classification_report(y_test, tf_preds, output_dict=True)
    tf_acc    = tf_report["accuracy"]
    tf_auc    = roc_auc_score(y_test, tf_probs)
    print(f"Test Accuracy: {tf_acc:.4f}  |  ROC-AUC: {tf_auc:.4f}")
    print(classification_report(y_test, tf_preds))

    with open(os.path.join(MODELS_DIR, "nn_model.pkl"), "wb") as f:
        pickle.dump(mlp, f)

    # ── Save metrics for dashboard ───────────────────────────────────────────
    improvement = round((tf_acc - rf_report["accuracy"]) * 100, 1)
    metrics = {
        "rf": {
            "accuracy":  rf_report["accuracy"],
            "f1":        rf_report["weighted avg"]["f1-score"],
            "precision": rf_report["weighted avg"]["precision"],
            "recall":    rf_report["weighted avg"]["recall"],
        },
        "tf": {
            "accuracy":  float(tf_acc),
            "f1":        tf_report["weighted avg"]["f1-score"],
            "precision": tf_report["weighted avg"]["precision"],
            "recall":    tf_report["weighted avg"]["recall"],
            "roc_auc":   float(tf_auc),
        },
        "improvement_pct":       improvement,
        "feature_names":         FEATURE_COLS,
        "rf_feature_importances": rf.feature_importances_.tolist(),
        "confusion_matrix":      confusion_matrix(y_test, tf_preds).tolist(),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nAll models saved to {MODELS_DIR}/")
    print(f"Improvement over baseline: {improvement:+.1f}%")
    return metrics

    # ── TensorFlow equivalent (uncomment to use) ─────────────────────────────
    # import tensorflow as tf
    # from tensorflow.keras import Sequential
    # from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
    # from tensorflow.keras.callbacks import EarlyStopping
    #
    # model = Sequential([
    #     Dense(64, activation="relu", input_shape=(X_train_s.shape[1],)),
    #     BatchNormalization(), Dropout(0.3),
    #     Dense(32, activation="relu"),
    #     BatchNormalization(), Dropout(0.2),
    #     Dense(16, activation="relu"),
    #     Dense(1, activation="sigmoid"),
    # ])
    # model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    # model.fit(X_train_s, y_train, epochs=50, batch_size=32,
    #           validation_split=0.2, callbacks=[EarlyStopping(patience=5)], verbose=1)
    # model.save(os.path.join(MODELS_DIR, "tf_model.keras"))


if __name__ == "__main__":
    train()
