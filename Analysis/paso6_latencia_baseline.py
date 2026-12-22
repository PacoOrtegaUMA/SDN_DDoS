#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso6_latencia_baseline.py
# v1.1  (2026-12-22)
#
# Cuanto tarda el baseline (CICFlowMeter + modelo) en poder bloquear cada
# ataque del dia de test. CICFlowMeter solo entrega un flujo cuando lo cierra:
# al ver FIN o RST, o cuando vence su timeout de flujo (por defecto 120 s). Los
# flujos de ataque de reflexion y UDP no llevan FIN ni RST, asi que no se
# pueden clasificar hasta que vence el timeout.
#
# Para cada ataque (Label) y cada timeout T de TIMEOUTS:
#   t0       = primer flujo de ese ataque en el test (Timestamp, resolucion 1 s)
#   entrega  = fin del flujo si cerro con FIN/RST;
#              si no, max(fin del flujo, inicio + T)   (caso mas favorable al
#              baseline: supone que CICFlowMeter revisa los timeouts al instante)
#   latencia = primera entrega de un flujo de ese ataque que el modelo marca
#              como ataque - t0
# Con T distinto de 120 s es un "y si": se usa el mismo modelo, lo que vale
# para los flujos de ataque (duran ~0 s y no cambian) pero no para los
# benignos largos, que se partirian en trozos.
#
# Lee:     dataset_v4_franjas/test_bin.csv (y train_bin.csv para los limites),
#          modelos_v4_franjas/ (indice_modelos.json, modelos, escalados)
# Escribe: SALIDA/latencia_baseline.txt y latencia_baseline.csv
# Uso:     python3 paso6_latencia_baseline.py
# =============================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"     # portatil: una sola GPU ("2" en el servidor)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
import pickle
import numpy as np
import pandas as pd

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE        = AQUI                                    # carpeta de este script
DATOS       = f"{BASE}/dataset_v4_franjas"
MODELOS_DIR = f"{BASE}/modelos_v4_franjas"
SALIDA      = f"{BASE}/resultados_test_franjas"
MODELOS     = ["rf", "xgb", "svm", "dnn"]
TIMEOUTS    = [1, 5, 10, 30, 60, 120]          # s; 120 = el de CICFlowMeter por defecto
FORMATO_T   = "%m/%d/%Y %I:%M:%S %p"           # Timestamp de CICFlowMeter V4
# -----------------------------------------------------------------

_LOG = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def limites(feats):
    df = pd.read_csv(f"{DATOS}/train_bin.csv", usecols=lambda c: c in set(feats), low_memory=False)
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X.max().fillna(0).to_numpy(float), X.min().fillna(0).to_numpy(float)


def carga_modelos():
    indice = json.load(open(os.path.join(MODELOS_DIR, "indice_modelos.json")))
    indice = [m for m in indice if m["tarea"] == "bin" and m["modelo"] in MODELOS]
    keras = None
    if any(m["fichero"].endswith((".keras", ".h5")) for m in indice):
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        from tensorflow import keras as _k
        keras = _k
    lim, out = None, []
    for m in indice:
        p = os.path.join(MODELOS_DIR, m["fichero"])
        feats = json.load(open(os.path.join(MODELOS_DIR, m["features"])))
        if lim is None:
            lim = limites(feats)
        es_red = p.endswith((".keras", ".h5"))
        obj = keras.models.load_model(p, compile=False) if es_red else pickle.load(open(p, "rb"))
        out.append({**m, "obj": obj, "es_red": es_red, "feats": feats, "lim": lim,
                    "scaler_obj": pickle.load(open(os.path.join(MODELOS_DIR, m["scaler"]), "rb"))})
    return sorted(out, key=lambda m: MODELOS.index(m["modelo"]))


def predice(m, df):
    X = df[m["feats"]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    vmax, vmin = m["lim"]
    X = np.where(np.isposinf(X), vmax[None, :], np.where(np.isneginf(X), vmin[None, :], X))
    X = np.nan_to_num(X, nan=0.0)
    if m["escalado"]:
        X = m["scaler_obj"].transform(X)
    X = np.asarray(X, dtype=np.float32)
    if m["es_red"] and m.get("secuencia"):
        X = X.reshape(-1, X.shape[1], 1)
    if not m["es_red"]:
        return np.asarray(m["obj"].predict(X)).astype(int)
    return (np.asarray(m["obj"].predict(X, batch_size=8192, verbose=0)).ravel() >= 0.5).astype(int)


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "latencia_baseline.txt"), "w", encoding="utf-8")
    log(f"paso6_latencia_baseline.py v1.1  ({time.strftime('%Y-%m-%d %H:%M')})")
    log(f"Test: {DATOS}/test_bin.csv   Timeouts: {TIMEOUTS} s")

    te = pd.read_csv(f"{DATOS}/test_bin.csv", low_memory=False)
    t = pd.to_datetime(te["Timestamp"], format=FORMATO_T, errors="coerce")
    if t.isna().mean() > 0.01:
        t = pd.to_datetime(te["Timestamp"], errors="coerce")
    te["t"] = t
    te["fin_t"] = te["t"] + pd.to_timedelta(pd.to_numeric(te["Flow Duration"], errors="coerce").fillna(0), unit="us")
    te["cierra"] = (pd.to_numeric(te["FIN Flag Count"], errors="coerce").fillna(0) > 0) | \
                   (pd.to_numeric(te["RST Flag Count"], errors="coerce").fillna(0) > 0)
    ata = te[te["Label"] != "BENIGN"]

    log("\nFlujos de ataque del test: cuantos cierran con FIN/RST y cuanto duran")
    res = ata.groupby("Label").agg(flujos=("cierra", "size"), con_FIN_RST=("cierra", "mean"),
                                   dur_mediana_s=("Flow Duration", lambda s: s.median() / 1e6))
    with pd.option_context("display.float_format", "{:.3f}".format):
        log(res.to_string())

    filas = []
    for m in carga_modelos():
        p = predice(m, te)
        for lab, g in ata.groupby("Label"):
            idx = g.index.to_numpy()
            det = p[idx] == 1
            t0 = g["t"].min()
            for T in TIMEOUTS:
                entrega = np.where(g["cierra"], g["fin_t"],
                                   np.maximum(g["fin_t"], g["t"] + pd.Timedelta(seconds=T)))
                entrega = pd.Series(entrega, index=idx)[det]
                lat = (entrega.min() - t0).total_seconds() if len(entrega) else np.nan
                filas.append({"modelo": m["modelo"], "Label": lab, "timeout_s": T,
                              "deteccion": float(det.mean()), "latencia_s": lat})
        log(f"  {m['modelo']}: hecho")

    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(SALIDA, "latencia_baseline.csv"), index=False)
    log("\nSegundos desde el inicio de cada ataque hasta el primer flujo que el baseline puede bloquear")
    log("(resolucion 1 s, la del Timestamp de CICFlowMeter)")
    for mod, g in df.groupby("modelo", sort=False):
        log(f"\n{mod}")
        log(g.pivot(index="Label", columns="timeout_s", values="latencia_s").to_string(float_format="{:.0f}".format))
    _LOG.close()


if __name__ == "__main__":
    main()
