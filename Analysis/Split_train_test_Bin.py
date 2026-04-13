#!/usr/bin/env python3
"""
split_train_test_binary.py

- Carga:
  * balanced_25k_processed_12.csv
  * balanced_25k_processed_full.csv
- Crea Labelbin (0 = BENIGN, 1 = ataque).
- Hace train/test split estratificado.
- Ajusta StandardScaler SOLO con train.
- Guarda:
  * splits_binary/train_12_bin.npz, test_12_bin.npz, scaler_12_bin.pkl
  * splits_binary/train_full_bin.npz, test_full_bin.npz, scaler_full_bin.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = "/home/fozamorano/SDN/CICDDoS2019_CSV"

CSV_12   = os.path.join(BASE_DIR, "balanced_25k_processed_12.csv")
CSV_FULL = os.path.join(BASE_DIR, "balanced_25k_processed_full.csv")

OUT_DIR = os.path.join(BASE_DIR, "splits_binary")

TEST_SIZE = 0.33
RANDOM_STATE = 42

LABEL_COL = "Label"

def add_labelbin(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Labelbin"] = np.where(
        df[LABEL_COL].astype(str).str.strip().str.upper() == "BENIGN", 0, 1
    )
    return df

def load_X_y_binary(csv_path: str,
                    feature_cols: list | None,
                    label_bin_col: str = "Labelbin"):
    df = pd.read_csv(csv_path)
    df = add_labelbin(df)
    y = df[label_bin_col].values

    if feature_cols is None:
        numeric_cols = [
            c for c in df.columns
            if c not in [LABEL_COL, label_bin_col, "Labelenc"]
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        X = df[numeric_cols]
    else:
        X = df[feature_cols]

    return X.values, y, df

def split_and_scale(X, y, out_prefix: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    np.savez_compressed(
        os.path.join(out_dir, f"train_{out_prefix}.npz"),
        X_train=X_train_scaled,
        y_train=y_train
    )
    np.savez_compressed(
        os.path.join(out_dir, f"test_{out_prefix}.npz"),
        X_test=X_test_scaled,
        y_test=y_test
    )

    with open(os.path.join(out_dir, f"scaler_{out_prefix}.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    print(f"{out_prefix}:")
    print("  X_train:", X_train_scaled.shape, "  X_test:", X_test_scaled.shape)
    print("  y_train:", y_train.shape, "  y_test:", y_test.shape)
    print()

def main():
    feature_cols_12 = [
        "Protocol",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Fwd Packets/s",
        "Bwd Packets/s",
        "Average Packet Size",
        "Down/Up Ratio",
    ]

    print("=== BINARIO 12 FEATURES ===")
    X12, y12, df12 = load_X_y_binary(CSV_12, feature_cols_12, "Labelbin")
    print("CSV 12:", CSV_12, "shape:", df12.shape)
    print("Distribución Labelbin:", np.bincount(y12))
    split_and_scale(X12, y12, out_prefix="12_bin", out_dir=OUT_DIR)

    print("=== BINARIO FULL FEATURES ===")
    Xfull, yfull, dffull = load_X_y_binary(CSV_FULL, feature_cols=None, label_bin_col="Labelbin")
    print("CSV FULL:", CSV_FULL, "shape:", dffull.shape)
    print("Distribución Labelbin:", np.bincount(yfull))
    split_and_scale(Xfull, yfull, out_prefix="full_bin", out_dir=OUT_DIR)

if __name__ == "__main__":
    main()