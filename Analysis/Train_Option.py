#!/usr/bin/env python3
"""
train_generic_all.py

- mode: 'bin' o 'mul'
- size: 'full' o '12'

Cargas:
  bin/full -> splits_binary/train_full_bin.npz, test_full_bin.npz
  bin/12   -> splits_binary/train_12_bin.npz,   test_12_bin.npz
  mul/full -> splits_multiclass/train_full.npz, test_full.npz
  mul/12   -> splits_multiclass/train_12.npz,   test_12.npz

Entrena y evalúa:
  RF, KNN, LinearSVC
  DNN, GRU, LSTM, CNN1D

Guarda en Models con sufijo:
  *_full_bin, *_12_bin, *_full_mul, *_12_mul
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit/libdevice"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import tensorflow as tf
tf.config.optimizer.set_jit(False)
tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
tf.config.run_functions_eagerly(True)

print("XLA_FLAGS   =", os.environ.get("XLA_FLAGS"))
print("TF_XLA_FLAGS=", os.environ.get("TF_XLA_FLAGS"))
print("GPUs visibles:", tf.config.list_physical_devices("GPU"))

import pickle
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    InputLayer, Dense, BatchNormalization, Dropout,
    GRU, LSTM, Conv1D, MaxPooling1D, Flatten
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

BASE_DIR   = "/home/fozamorano/SDN"
BIN_SPLIT  = os.path.join(BASE_DIR, "CICDDoS2019_CSV/splits_binary")
MUL_SPLIT  = os.path.join(BASE_DIR, "CICDDoS2019_CSV/splits_multiclass")
MODELS_DIR = os.path.join(BASE_DIR, "Models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Modelos a entrenar
MODELS_TO_TRAIN = ["rf", "knn", "svm", "dnn", "gru", "lstm", "cnn"]


# ---------- utilidades comunes ----------

def get_paths_and_suffix(mode, size):
    """
    mode: 'bin' o 'mul'
    size: 'full' o '12'
    """
    if mode == "bin":
        split_dir = BIN_SPLIT
        if size == "full":
            train_npz = os.path.join(split_dir, "train_full_bin.npz")
            test_npz  = os.path.join(split_dir, "test_full_bin.npz")
            suffix    = "full_bin"
        else:
            train_npz = os.path.join(split_dir, "train_12_bin.npz")
            test_npz  = os.path.join(split_dir, "test_12_bin.npz")
            suffix    = "12_bin"
        n_classes = 2
    else:  # mul
        split_dir = MUL_SPLIT
        if size == "full":
            train_npz = os.path.join(split_dir, "train_full.npz")
            test_npz  = os.path.join(split_dir, "test_full.npz")
            suffix    = "full_mul"
        else:
            train_npz = os.path.join(split_dir, "train_12.npz")
            test_npz  = os.path.join(split_dir, "test_12.npz")
            suffix    = "12_mul"
        n_classes = 12
    return train_npz, test_npz, suffix, n_classes


def load_data(train_npz, test_npz):
    train = np.load(train_npz)
    test  = np.load(test_npz)
    X_train = train["X_train"]
    y_train = train["y_train"]
    X_test  = test["X_test"]
    y_test  = test["y_test"]
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("y_train:", y_train.shape, "y_test:", y_test.shape)
    return X_train, y_train, X_test, y_test


def compute_metrics_bin(y_true, y_pred):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
    }


def compute_metrics_mul(y_true, y_pred, average="macro"):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall":    recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1":        f1_score(y_true, y_pred, average=average, zero_division=0),
    }


# ---------- modelos clásicos ----------

def train_rf(X_train, y_train):
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


def train_knn(X_train, y_train, n_neighbors=5):
    knn = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        n_jobs=-1
    )
    knn.fit(X_train, y_train)
    return knn


def train_svm(X_train, y_train):
    svm = LinearSVC(
        C=1.0,
        max_iter=3000,
        dual=True,
        random_state=42
    )
    svm.fit(X_train, y_train)
    return svm


# ---------- builders Keras ----------

def build_dnn(input_dim: int, mode: str, n_classes: int):
    if mode == "bin":
        out_units, out_act, loss = 1, "sigmoid", "binary_crossentropy"
    else:
        out_units, out_act, loss = n_classes, "softmax", "categorical_crossentropy"

    model = Sequential([
        InputLayer(input_shape=(input_dim,)),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(64, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=["accuracy"]
    )
    return model


def build_gru(input_size: int, mode: str, n_classes: int):
    if mode == "bin":
        out_units, out_act, loss = 1, "sigmoid", "binary_crossentropy"
    else:
        out_units, out_act, loss = n_classes, "softmax", "categorical_crossentropy"

    model = Sequential([
        InputLayer(input_shape=(input_size, 1)),
        GRU(32),
        Dropout(0.5),
        Dense(16, activation="relu"),
        Dropout(0.5),
        Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=["accuracy"]
    )
    return model


def build_lstm(input_size: int, mode: str, n_classes: int):
    if mode == "bin":
        out_units, out_act, loss = 1, "sigmoid", "binary_crossentropy"
    else:
        out_units, out_act, loss = n_classes, "softmax", "categorical_crossentropy"

    model = Sequential([
        InputLayer(input_shape=(input_size, 1)),
        LSTM(32),
        Dropout(0.5),
        Dense(16, activation="relu"),
        Dropout(0.5),
        Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=["accuracy"]
    )
    return model


def build_cnn(input_size: int, mode: str, n_classes: int):
    if mode == "bin":
        out_units, out_act, loss = 1, "sigmoid", "binary_crossentropy"
    else:
        out_units, out_act, loss = n_classes, "softmax", "categorical_crossentropy"

    model = Sequential([
        InputLayer(input_shape=(input_size, 1)),
        Conv1D(64, 3, activation="relu", padding="same"),
        MaxPooling1D(2),
        Conv1D(32, 3, activation="relu", padding="same"),
        MaxPooling1D(2),
        Conv1D(16, 3, activation="relu", padding="same"),
        MaxPooling1D(2),
        Flatten(),
        Dropout(0.5),
        Dense(16, activation="relu"),
        Dense(out_units, activation=out_act),
    ])
    model.compile(
        optimizer="adam",
        loss=loss,
        metrics=["accuracy"]
    )
    return model


def train_keras_model(model, X_train, y_train, X_val, y_val, name: str):
    es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    rlp = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)

    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=256,
        validation_data=(X_val, y_val),
        callbacks=[es, rlp],
        verbose=2
    )

    path = os.path.join(MODELS_DIR, f"{name}.h5")
    model.save(path)
    print("Guardado:", path)
    return model


# ---------- main genérico ----------

def main(mode: str, size: str):
    assert mode in {"bin", "mul"}
    assert size in {"full", "12"}

    train_npz, test_npz, suffix, n_classes = get_paths_and_suffix(mode, size)
    print(f"\n*** TRAIN modo={mode}, size={size}, suffix={suffix} ***")
    print("Train:", train_npz)
    print("Test :", test_npz)

    X_train, y_train, X_test, y_test = load_data(train_npz, test_npz)
    n_features = X_train.shape[1]

    # --------- clásicos ----------
    if "rf" in MODELS_TO_TRAIN:
        print(f"=== RF {suffix} ===")
        rf = train_rf(X_train, y_train)
        with open(os.path.join(MODELS_DIR, f"rf_{suffix}.pkl"), "wb") as f:
            pickle.dump(rf, f)
        y_pred = rf.predict(X_test)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    if "knn" in MODELS_TO_TRAIN:
        print(f"=== KNN {suffix} ===")
        knn = train_knn(X_train, y_train)
        with open(os.path.join(MODELS_DIR, f"knn_{suffix}.pkl"), "wb") as f:
            pickle.dump(knn, f)
        y_pred = knn.predict(X_test)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    if "svm" in MODELS_TO_TRAIN:
        print(f"=== SVM {suffix} ===")
        svm = train_svm(X_train, y_train)
        with open(os.path.join(MODELS_DIR, f"svm_{suffix}.pkl"), "wb") as f:
            pickle.dump(svm, f)
        y_pred = svm.predict(X_test)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    # --------- deep ----------
    if any(m in MODELS_TO_TRAIN for m in ["dnn", "gru", "lstm", "cnn"]):
        T = n_features
        X_train_seq = X_train.reshape(-1, T, 1)
        X_test_seq  = X_test.reshape(-1, T, 1)
        if mode == "mul":
            y_train_cat = to_categorical(y_train, num_classes=n_classes)
            y_test_cat  = to_categorical(y_test,  num_classes=n_classes)
        else:
            y_train_cat = y_train
            y_test_cat  = y_test
    else:
        X_train_seq = X_test_seq = y_train_cat = y_test_cat = None

    if "dnn" in MODELS_TO_TRAIN:
        print(f"=== DNN {suffix} ===")
        dnn = build_dnn(n_features, mode, n_classes)
        dnn = train_keras_model(dnn, X_train, y_train_cat, X_test, y_test_cat, f"dnn_{suffix}")
        if mode == "bin":
            y_pred_prob = dnn.predict(X_test, verbose=0).ravel()
            y_pred = (y_pred_prob >= 0.5).astype(int)
        else:
            y_pred = np.argmax(dnn.predict(X_test, verbose=0), axis=1)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    if "gru" in MODELS_TO_TRAIN:
        print(f"=== GRU {suffix} ===")
        gru = build_gru(T, mode, n_classes)
        gru = train_keras_model(gru, X_train_seq, y_train_cat, X_test_seq, y_test_cat, f"gru_{suffix}")
        if mode == "bin":
            y_pred_prob = gru.predict(X_test_seq, verbose=0).ravel()
            y_pred = (y_pred_prob >= 0.5).astype(int)
        else:
            y_pred = np.argmax(gru.predict(X_test_seq, verbose=0), axis=1)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    if "lstm" in MODELS_TO_TRAIN:
        print(f"=== LSTM {suffix} ===")
        lstm = build_lstm(T, mode, n_classes)
        lstm = train_keras_model(lstm, X_train_seq, y_train_cat, X_test_seq, y_test_cat, f"lstm_{suffix}")
        if mode == "bin":
            y_pred_prob = lstm.predict(X_test_seq, verbose=0).ravel()
            y_pred = (y_pred_prob >= 0.5).astype(int)
        else:
            y_pred = np.argmax(lstm.predict(X_test_seq, verbose=0), axis=1)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    if "cnn" in MODELS_TO_TRAIN:
        print(f"=== CNN {suffix} ===")
        cnn = build_cnn(T, mode, n_classes)
        cnn = train_keras_model(cnn, X_train_seq, y_train_cat, X_test_seq, y_test_cat, f"cnn_{suffix}")
        if mode == "bin":
            y_pred_prob = cnn.predict(X_test_seq, verbose=0).ravel()
            y_pred = (y_pred_prob >= 0.5).astype(int)
        else:
            y_pred = np.argmax(cnn.predict(X_test_seq, verbose=0), axis=1)
        metrics = compute_metrics_bin(y_test, y_pred) if mode == "bin" else compute_metrics_mul(y_test, y_pred)
        print(metrics, "\n")

    print(f"Entrenamiento {suffix.upper()} completo:", MODELS_DIR)


if __name__ == "__main__":
    # Ejemplos:
    # main("bin", "12")
    # main("bin", "full")
    # main("mul", "12")
    # main("mul", "full")
    mode = "mul"
    size = "full"
    main(mode, size)
