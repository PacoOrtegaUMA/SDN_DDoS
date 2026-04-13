#!/usr/bin/env python3
"""
test_generic_all.py (versión para Jupyter)

Define main(mode, size) que:
- Carga el test correspondiente (bin/mul, full/12)
- Carga modelos ya entrenados (RF, KNN, SVM, DNN, GRU, LSTM, CNN)
- Evalúa SOLO en test y deja en variables globales:
    df, predictions, y_test, mode, suffix
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
    confusion_matrix
)

# ---- CONFIG TF (CPU por defecto; pon '2' si quieres GPU) ----
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit/libdevice"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import tensorflow as tf
tf.config.optimizer.set_jit(False)
tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
tf.config.run_functions_eagerly(True)

print("XLA_FLAGS   =", os.environ.get("XLA_FLAGS"))
print("TF_XLA_FLAGS=", os.environ.get("TF_XLA_FLAGS"))
print("GPUs visibles:", tf.config.list_physical_devices("GPU"))

from tensorflow.keras.models import load_model
import pickle

BASE_DIR   = "/home/paco/Proyectos/SDN"
MODELS_DIR = os.path.join(BASE_DIR, "Models")
BIN_SPLIT  = os.path.join(BASE_DIR, "CICDDoS2019_CSV/splits_binary")
MUL_SPLIT  = os.path.join(BASE_DIR, "CICDDoS2019_CSV/splits_multiclass")
PLOTS_DIR  = os.path.join(BASE_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
LOGS_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOGS_DIR, exist_ok=True)

SEQ_MODELS = {"GRU", "LSTM", "CNN"}  # requieren reshape a (N,T,1)


# ---------- utilidades de selección ----------


def save_confusions_to_csv(predictions, y_test, mode, suffix):
    """
    Guarda matrices de confusión normalizadas (True) en CSV, una por modelo.
    """
    if mode == "bin":
        class_labels = ['BENIGN','DDoS']
    else:
        labels_esp = [
            'BENIGN','DNS','LDAP','MSSQL','NTP','NetBIOS',
            'SNMP','SSDP','UDP','SYN','TFTP','UDP-lag'
        ]
        n_classes = len(np.unique(y_test))
        class_labels = labels_esp[:n_classes]

    for name, info in predictions.items():
        y_pred = info["y_pred"]

        # matriz normalizada por filas (como normalize='true')
        cm = confusion_matrix(y_test, y_pred, normalize='true')
        cm_df = pd.DataFrame(cm, index=class_labels, columns=class_labels)

        csv_path = os.path.join(LOGS_DIR, f"confmat_{name}_{suffix}.csv")
        cm_df.to_csv(csv_path, index=True)
        print("Guardada matriz de confusión en:", csv_path)
        
def get_paths_and_suffix(mode, size):
    """
    mode: 'bin' o 'mul'
    size: 'full' o '12'
    """
    if mode == "bin":
        split_dir = BIN_SPLIT
        if size == "full":
            test_npz = os.path.join(split_dir, "test_full_bin.npz")
            suffix   = "full_bin"
        else:
            test_npz = os.path.join(split_dir, "test_12_bin.npz")
            suffix   = "12_bin"
    else:  # mul
        split_dir = MUL_SPLIT
        if size == "full":
            test_npz = os.path.join(split_dir, "test_full.npz")
            suffix   = "full_mul"
        else:
            test_npz = os.path.join(split_dir, "test_12.npz")
            suffix   = "12_mul"
    return test_npz, suffix

def load_test_data(test_npz):
    data = np.load(test_npz)
    X_test = data["X_test"]
    y_test = data["y_test"]
    print("X_test:", X_test.shape, "y_test:", y_test.shape)
    return X_test, y_test


# ---------- métricas ----------

def compute_metrics_bin(y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    return acc, prec, rec, f1

def compute_metrics_mul(y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return acc, prec, rec, f1


# ---------- main (solo define, no ejecuta) ----------

def main(mode: str, size: str):
    """
    Ejecuta test para (mode, size) y deja:
    - df  : DataFrame resumen (index=Model)
    - predictions: dict {Model: {'y_pred': array}}
    - y_test, mode, suffix
    en el espacio global para usarlos en otra celda.
    """
    global df, predictions, y_test, suffix  # para usarlos luego

    test_npz, suffix = get_paths_and_suffix(mode, size)
    print(f"\n*** TEST modo={mode}, size={size}, suffix={suffix} ***")
    print("Test NPZ:", test_npz)

    X_test, y_test = load_test_data(test_npz)
    T = X_test.shape[1]

    sklearn_models = {
        "RF":  f"rf_{suffix}.pkl",
        "KNN": f"knn_{suffix}.pkl",
        "SVM": f"svm_{suffix}.pkl",
    }
    deep_models = {
        "DNN":  f"dnn_{suffix}.h5",
        "GRU":  f"gru_{suffix}.h5",
        "LSTM": f"lstm_{suffix}.h5",
        "CNN":  f"cnn_{suffix}.h5",
    }

    results = []
    predictions = {}

    # -------- sklearn --------
    for name, filename in sklearn_models.items():
        path = os.path.join(MODELS_DIR, filename)
        if not os.path.isfile(path):
            print(f"[AVISO] No encuentro {path}, salto {name}")
            continue

        print(f"\n===== TEST {name} ({suffix}) (sklearn) =====")
        with open(path, "rb") as f:
            model = pickle.load(f)

        t0 = time.time()
        y_pred = model.predict(X_test)
        t_infer = time.time() - t0

        if mode == "bin":
            acc, prec, rec, f1 = compute_metrics_bin(y_test, y_pred)
        else:
            acc, prec, rec, f1 = compute_metrics_mul(y_test, y_pred)

        print("Accuracy :", acc)
        print("Precision:", prec)
        print("Recall   :", rec)
        print("F1_Score :", f1)
        print("time_s   :", t_infer)

        predictions[name] = {"y_pred": y_pred}
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "time_s": t_infer,
        })

    # -------- deep (Keras) --------
    for name, filename in deep_models.items():
        path = os.path.join(MODELS_DIR, filename)
        if not os.path.isfile(path):
            print(f"[AVISO] No encuentro {path}, salto {name}")
            continue

        print(f"\n===== TEST {name} ({suffix}) (Keras) =====")
        model = load_model(path)

        if name in SEQ_MODELS:
            X_in = X_test.reshape(-1, T, 1)
        else:
            X_in = X_test

        t0 = time.time()
        y_raw = model.predict(X_in, verbose=1)
        t_infer = time.time() - t0

        if mode == "bin":
            y_prob = y_raw.ravel()
            y_pred = (y_prob >= 0.5).astype(int)
            acc, prec, rec, f1 = compute_metrics_bin(y_test, y_pred)
        else:
            y_pred = np.argmax(y_raw, axis=1)
            acc, prec, rec, f1 = compute_metrics_mul(y_test, y_pred)

        print("Accuracy :", acc)
        print("Precision:", prec)
        print("Recall   :", rec)
        print("F1_Score :", f1)
        print("time_s   :", t_infer)

        predictions[name] = {"y_pred": y_pred}
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1,
            "time_s": t_infer,
        })

    # -------- resumen tabla --------
    if results:
        df = pd.DataFrame(results)
        df = df.set_index("Model")
        order = ["GRU", "LSTM", "CNN", "DNN", "SVM", "KNN", "RF"]
        df["order"] = df.index.to_series().apply(
            lambda m: order.index(m) if m in order else 999
        )
        df = df.sort_values("order").drop(columns=["order"])

        print(f"\n===== RESUMEN TEST {suffix.upper()} =====")
        print(df.to_string())
        # Guardar resumen en CSV
        csv_path = os.path.join(LOGS_DIR, f"summary_{suffix}.csv")
        df.to_csv(csv_path)
        print("Resumen guardado en:", csv_path)
        
    else:
        df = pd.DataFrame()  # por si acaso
        
if __name__ == "__main__":
    mode = "mul"   # 'bin' o 'mul'
    size = "full"    # 'full' o '12'
    main(mode, size)
    save_confusions_to_csv(predictions, y_test, mode, suffix) 