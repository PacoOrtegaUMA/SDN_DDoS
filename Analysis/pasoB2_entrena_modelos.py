#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# pasoB2_entrena_modelos.py
# v1.9  (2026-12-22)
#
# Paso B2 (segundo paso del metodo propuesto): entrena los modelos del metodo
# propuesto con el train del dia 2 (01-12) que crea pasoB1_dataset_openflow.py,
# una vez por cada tiempo de muestreo X (dataset_openflow/X<x>/train_bin.csv y
# train_multi.csv: las 12 variables de contador de OpenFlow, con los K
# primeros sondeos de cada arranque de ataque y reglas benignas de cualquier
# edad). El entrenamiento es exactamente el del baseline
# (paso3_entrena_modelos.py), para que la comparacion sea justa: quita
# las columnas que no son features (Timestamp, Dst IP y las etiquetas) y las
# constantes; aparta para validacion un 15 % del train por bloques de
# BLOQUE_S segundos de Timestamp y estratificado por clase (los sondeos
# seguidos de una misma regla, casi iguales, no se reparten entre
# entrenamiento y validacion); escala solo con el entrenamiento (arcsinh +
# estandarizacion, ip_proto en one-hot con ONEHOT_PROTO); y entrena los
# modelos del paper (MODELOS: RF y XGBoost sin escalar, SVM RBF y DNN) y,
# para el repositorio, los de EXTRA (KNN, CNN 1D y GRU). Con AJUSTE, los
# hiperparametros de RF, XGBoost, SVM y KNN se eligen por F1 macro con
# validacion cruzada por bloques de tiempo sobre el entrenamiento; las redes
# tienen arquitectura fija y early stopping. Con PESOS, todas las clases pesan
# lo mismo (25 000 benignas frente a unos 7 000 de ataque con X = 1 s). El
# dia de test no se toca. Todos los modelos solo para X_ELEGIDO; para el
# resto de X, solo los de MODELOS_OTROS_X (por defecto, los del paper). Guarda en
# modelos_openflow/X<x>/ cada modelo, el escalado, la lista de features, los
# hiperparametros, el indice que lee pasoB3 y las metricas y matrices de
# confusion de validacion, el tiempo de inferencia (por fila y por lote de
# LOTE reglas, como un sondeo) y el tamano de cada modelo, y al final una
# tabla con todos los X. Las metricas que valen son las del dia 1 (pasoB3).
#
# Con METODO = "_ventana" lee dataset_openflow_ventana (pasoB1 con VENTANA =
# True: variables del ultimo periodo) y guarda en modelos_openflow_ventana;
# METODO = "" (el metodo del paper) usa las variables acumuladas. Con VARIANTE =
# "_dil" entrena con train_dil_*.csv y guarda en modelos_openflow_dil, sin
# tocar los modelos normales. Con SALTA_HECHOS no repite los modelos que ya
# estan entrenados (si se corta a medias, al relanzar sigue por donde iba); con
# VERBOSO_CV la busqueda de hiperparametros ensena su progreso. Necesita
# xgboost (pip install xgboost) aqui y en pasoB3.
#
# Lee:     dataset_openflow/X<x>/train<VARIANTE>_bin.csv y train<VARIANTE>_multi.csv
# Escribe: modelos_openflow<VARIANTE>/X<x>/: <modelo>_<tarea>.pkl o .keras, scaler_<tarea>.pkl,
#          features_<tarea>.json, clases_multi.json, indice_modelos.json, validacion.csv,
#          resultados.txt y cm_val_<modelo>_<tarea>.png; modelos_openflow<VARIANTE>/validacion_todos.csv
# Uso:     python3 pasoB2_entrena_modelos.py
#          Lo que ya hay se conserva y solo se sustituyen los modelos que se
#          vuelven a entrenar (con SALTA_HECHOS, los ya entrenados se saltan). Si se cambia el escalado (ONEHOT_PROTO), conviene borrar
#          antes modelos_openflow. En notebook: %run pasoB2_entrena_modelos.py en
#          un kernel NUEVO (si TensorFlow ya estaba cargado, CUDA_VISIBLE_DEVICES
#          no se aplica).
# =============================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"     # portatil: una sola GPU ("2" en el servidor)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["XLA_FLAGS"] = "--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit/libdevice"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import sys
import json
import time
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, GridSearchCV, StratifiedKFold,
                                     StratifiedGroupKFold)
from sklearn.preprocessing import StandardScaler, LabelEncoder, FunctionTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------- CONFIGURACION -------------------------
VERSION = "pasoB2_entrena_modelos.py v1.9"
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE    = AQUI                                    # carpeta de este script
METODO  = ""                               # "_ventana" = variables del ultimo periodo; "" = acumuladas (el del paper)
DATOS   = f"{BASE}/dataset_openflow{METODO}"      # salida de pasoB1_dataset_openflow.py: una carpeta X<x> por X
VARIANTE = ""                                       # "" = train normal; "_dil" = con los arranques diluidos del dia 2
MODELOS_DIR = f"{BASE}/modelos_openflow{METODO}{VARIANTE}"
XS      = [0.1, 0.5, 1, 1.5, 2, 3, 5]             # los X de pasoB1; los que no tengan carpeta se saltan
X_ELEGIDO = 1                                       # el X del paper: MODELOS + EXTRA
MODELOS_OTROS_X = ["rf", "xgb", "svm", "dnn"]       # para el resto de X ([] = no entrenar nada)
TAREAS  = ["bin", "multi"]                 # "bin", "multi"
MODELOS = ["rf", "xgb", "svm", "dnn"]      # los del paper
EXTRA   = ["knn", "cnn", "gru"]            # solo para el repositorio; [] para no entrenarlos ("lstm" tambien vale)
EXCLUIR = []
SALTA_HECHOS = False  # True = no repite los modelos que ya estan en indice_modelos.json (con su fichero); False = reentrena todo
VAL     = 0.15        # fraccion del dia de train que se aparta para validacion (y early stopping)
PESOS   = True        # clases ponderadas (inversamente a su frecuencia) en todos los modelos menos KNN
ONEHOT_PROTO = True   # protocolo en one-hot para SVM, KNN y redes (los arboles lo usan tal cual)
AJUSTE  = True        # busca hiperparametros (rejilla + validacion cruzada) para rf, xgb, svm y knn
FOLDS   = 5           # particiones de la validacion cruzada
BLOQUE_S = 60         # segundos por bloque: las filas de un mismo bloque van a la misma particion
VERBOSO_CV = 2       # progreso de la busqueda: 0 nada, 1 resumen, 2 una linea por ajuste con su tiempo
MAX_AJUSTE = 20000    # filas (muestra estratificada del entrenamiento) para la busqueda; None = todas
SVM_MAX = None        # tope de filas para entrenar la SVM final (None = todas; la RBF crece ~n^2)
LOTE    = 100         # reglas por sondeo para medir el tiempo de inferencia por lote
EPOCAS  = 50
BATCH   = 256
SEED    = 42
REJILLAS = {          # se elige por F1 macro de la validacion cruzada
    "rf":  {"max_depth": [None, 20, 10], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]},
    "xgb": {"n_estimators": [200, 500], "max_depth": [4, 6, 10], "learning_rate": [0.05, 0.1, 0.3]},
    "svm": {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1, 1]},
    "knn": {"n_neighbors": [3, 5, 11], "weights": ["uniform", "distance"]},
}
# ------------------------------------------------------------------

# ======================= NUCLEO COMUN (igual en paso3 y pasoB2) =======================
ID_COLS = {"unnamed: 0", "flow id", "source ip", "src ip", "source port", "src port",
           "destination ip", "dst ip", "destination port", "dst port",
           "timestamp", "simillarhttp", "inbound"}
META_COLS = {"label", "clase", "label_bin"}
REDES = {"dnn", "gru", "lstm", "cnn"}
SECUENCIA = {"gru", "lstm", "cnn"}      # entrada (n_features, 1)
ARBOLES = {"rf", "xgb"}                 # sin escalado
ORDEN = ["rf", "xgb", "svm", "dnn", "knn", "cnn", "gru", "lstm"]
PROTO_COLS = ["ip_proto", "Protocol"]   # variable categorica: one-hot para SVM, KNN y redes

tf = keras = layers = None
SALIDA = None          # carpeta donde se guarda (la usan guarda y dibuja_cm)


# --------------------------- datos ---------------------------
def carga(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        n = c.lower()
        if n in ID_COLS or n in META_COLS:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def bloques_tiempo(tr):
    """Grupo de cada fila = bloque de BLOQUE_S segundos de su Timestamp. Las filas
    del mismo bloque (sondeos seguidos de una regla, flujos casi iguales del mismo
    ataque) van siempre a la misma particion, para que la validacion cruzada no
    premie memorizar. None si no hay Timestamp legible (se cae a particion al azar)."""
    col = next((c for c in tr.columns if c.lower() == "timestamp"), None)
    if col is None:
        return None
    s = tr[col]
    if pd.api.types.is_numeric_dtype(s):
        seg = s.astype(float)
    else:
        try:
            ts = pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            ts = pd.to_datetime(s, errors="coerce")
        if ts.isna().mean() > 0.5:
            return None
        seg = (ts - ts.min()).dt.total_seconds()
    g = np.floor(seg.fillna(-BLOQUE_S) / BLOQUE_S).astype(np.int64).to_numpy()
    return g


def nuevo_scaler(feats):
    """arcsinh (como log, pero aguanta negativos y colas de 1e9) + estandarizado,
    y la variable de protocolo en one-hot si ONEHOT_PROTO. Solo numpy/sklearn: el
    .pkl se carga en el controlador sin este script, y transform() recibe las
    columnas en el orden de features_<tarea>.json."""
    num = Pipeline([("asinh", FunctionTransformer(np.arcsinh)), ("std", StandardScaler())])
    ip = [i for i, f in enumerate(feats) if f in PROTO_COLS] if ONEHOT_PROTO else []
    if not ip:
        return num
    try:
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                      # sklearn < 1.2
        oh = OneHotEncoder(handle_unknown="ignore", sparse=False)
    resto = [i for i in range(len(feats)) if i not in ip]
    return ColumnTransformer([("proto", oh, ip), ("num", num, resto)])


# --------------------------- modelos ---------------------------
def importa_tf():
    """TensorFlow solo se carga si hay redes."""
    global tf, keras, layers
    import tensorflow as _tf
    tf = _tf
    tf.config.optimizer.set_jit(False)
    tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})
    from tensorflow import keras as _k
    keras, layers = _k, _k.layers
    keras.utils.set_random_seed(SEED)
    tf.get_logger().setLevel("ERROR")
    print("GPUs visibles:", tf.config.list_physical_devices("GPU"))


def modelo_sklearn(nombre, n_cl):
    cw = "balanced" if PESOS else None
    if nombre == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED, class_weight=cw)
    if nombre == "xgb":
        from xgboost import XGBClassifier
        obj = "binary:logistic" if n_cl == 2 else "multi:softprob"
        return XGBClassifier(objective=obj, tree_method="hist", n_jobs=-1, random_state=SEED,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss" if n_cl == 2 else "mlogloss")
    if nombre == "svm":
        return SVC(kernel="rbf", C=10, gamma="scale", class_weight=cw, cache_size=2000,
                   random_state=SEED)
    if nombre == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    raise ValueError(nombre)


def modelo_red(nombre, n_in, n_cl):
    if n_cl == 2:
        salida, perdida = layers.Dense(1, activation="sigmoid"), "binary_crossentropy"
    else:
        salida, perdida = layers.Dense(n_cl, activation="softmax"), "sparse_categorical_crossentropy"

    if nombre == "dnn":
        capas = [keras.Input(shape=(n_in,))]
        for u in (256, 128, 64):
            capas += [layers.Dense(u, activation="relu"),
                      layers.BatchNormalization(), layers.Dropout(0.5)]
    elif nombre in ("gru", "lstm"):
        rec = layers.GRU(32) if nombre == "gru" else layers.LSTM(32)
        capas = [keras.Input(shape=(n_in, 1)), rec, layers.Dropout(0.5),
                 layers.Dense(16, activation="relu"), layers.Dropout(0.5)]
    elif nombre == "cnn":
        capas = [keras.Input(shape=(n_in, 1))]
        for f in (64, 32, 16):
            capas += [layers.Conv1D(f, 3, activation="relu", padding="same"),
                      layers.MaxPooling1D(2, padding="same")]
        capas += [layers.Flatten(), layers.Dropout(0.5),
                  layers.Dense(16, activation="relu")]
    else:
        raise ValueError(nombre)

    m = keras.Sequential(capas + [salida])
    m.compile(optimizer="adam", loss=perdida, metrics=["accuracy"], jit_compile=False)
    return m


def ajusta(nom, est, X, y, g, idx, n_cl, rep):
    """Busqueda en rejilla con validacion cruzada por bloques de tiempo sobre una
    muestra estratificada (MAX_AJUSTE filas) del entrenamiento. Devuelve los
    mejores hiperparametros (o {} si no hay rejilla o AJUSTE=False)."""
    rejilla = REJILLAS.get(nom)
    if not AJUSTE or not rejilla:
        return {}
    if MAX_AJUSTE and len(idx) > MAX_AJUSTE:
        idx, _ = train_test_split(idx, train_size=MAX_AJUSTE, random_state=SEED, stratify=y[idx])
    if g is not None:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        gg = g[idx]
    else:
        cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        gg = None
    extra = {}
    if nom == "xgb" and PESOS:
        extra["sample_weight"] = compute_sample_weight("balanced", y[idx])
    # rf ya reparte sus arboles entre todos los nucleos; xgb con pocas filas apenas
    # usa 2, asi que en la busqueda va en un hilo y se lanzan varios ajustes a la vez
    paralelo = 1 if nom == "rf" else -1
    if nom == "xgb":
        est = clone(est).set_params(n_jobs=1)
    gs = GridSearchCV(est, rejilla, scoring="f1_macro", cv=cv, n_jobs=paralelo, refit=False, verbose=VERBOSO_CV)
    n_comb = int(np.prod([len(v) for v in rejilla.values()]))
    print(f"  ajuste {nom}: {n_comb} combinaciones x {FOLDS} particiones = {n_comb * FOLDS} ajustes "
          f"con {len(idx):,} filas ({time.strftime('%H:%M')})", flush=True)
    t0 = time.perf_counter()
    gs.fit(X[idx], y[idx], groups=gg, **extra)
    mejor = gs.best_params_
    rep.write(f"Ajuste {nom}: {len(idx):,} filas, {FOLDS} particiones "
              f"{'por bloques de ' + str(BLOQUE_S) + ' s' if gg is not None else 'al azar'}, "
              f"{time.perf_counter() - t0:.0f} s. Mejor F1 macro CV={gs.best_score_:.4f} con {mejor}\n")
    print(f"  ajuste: F1m CV={gs.best_score_:.4f}  {mejor}", flush=True)
    return mejor


def predice(m, X, es_red, n_cl):
    if not es_red:
        return np.asarray(m.predict(X))
    p = m.predict(X, batch_size=4096, verbose=0)
    return (p.ravel() >= 0.5).astype(int) if n_cl == 2 else p.argmax(axis=1)


def tiempos(m, X, es_red, n_cl):
    """Tiempo de inferencia: por fila (todo X de golpe) y por lote de LOTE filas
    (como un sondeo con LOTE reglas vivas; mediana de 20 repeticiones)."""
    t0 = time.perf_counter()
    predice(m, X, es_red, n_cl)
    us_fila = (time.perf_counter() - t0) / len(X) * 1e6
    lote = X[:LOTE]
    nj = None
    if not es_red and "n_jobs" in m.get_params():     # un sondeo pequeno va mas rapido en un hilo
        nj = m.get_params()["n_jobs"]
        m.set_params(n_jobs=1)
    rep = []
    for _ in range(21):
        t0 = time.perf_counter()
        if es_red:
            m.predict_on_batch(lote)
        else:
            m.predict(lote)
        rep.append(time.perf_counter() - t0)
    if nj is not None:
        m.set_params(n_jobs=nj)
    return us_fila, float(np.median(rep[1:]) * 1e3)


def guarda(m, nombre, tarea, es_red):
    base = os.path.join(SALIDA, f"{nombre}_{tarea}")
    if es_red:
        try:
            path = base + ".keras"
            m.save(path)
        except Exception:
            path = base + ".h5"
            m.save(path)
    else:
        path = base + ".pkl"
        with open(path, "wb") as f:
            pickle.dump(m, f)
    return path, os.path.getsize(path) / 1024


# --------------------------- metricas ---------------------------
def metricas(y, p, nombres, i_ben):
    presentes = sorted(np.unique(y))
    d = {"acc": accuracy_score(y, p),
         "f1_macro": f1_score(y, p, labels=presentes, average="macro", zero_division=0)}
    ben = y == i_ben
    d["fpr"] = float((p[ben] != i_ben).mean()) if ben.any() else np.nan     # benigno -> ataque
    d["det"] = float((p[~ben] != i_ben).mean()) if (~ben).any() else np.nan  # ataque -> no benigno
    rec = recall_score(y, p, labels=presentes, average=None, zero_division=0)
    for c, r in zip(presentes, rec):
        d[f"rec_{nombres[c]}"] = float(r)
    return d


def dibuja_cm(y, p, nombres, titulo, fichero):
    n = len(nombres)
    cm = confusion_matrix(y, p, labels=list(range(n)))
    with np.errstate(invalid="ignore", divide="ignore"):
        cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2.5, 1.1 * n + 2))
    im = ax.imshow(np.nan_to_num(cmn), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(nombres, rotation=45, ha="right")
    ax.set_yticklabels(nombres)
    for i in range(n):
        for j in range(n):
            v = cmn[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, fichero + ".png"), dpi=150)
    plt.close(fig)
    return cm


# --------------------------- entrenamiento ---------------------------
def entrena(TRAIN, modelos):
    """Entrena TAREAS x modelos con los train de TRAIN (en SALIDA). Devuelve las filas de validacion."""
    os.makedirs(SALIDA, exist_ok=True)
    rep = open(os.path.join(SALIDA, "resultados.txt"), "a")
    rep.write(f"\n\n######## Ejecucion {time.strftime('%Y-%m-%d %H:%M')}  {VERSION}  "
              f"TAREAS={TAREAS}  MODELOS={modelos}  AJUSTE={AJUSTE}  PESOS={PESOS}  "
              f"ONEHOT_PROTO={ONEHOT_PROTO} ########\n")
    csv_out = os.path.join(SALIDA, "validacion.csv")
    idx_out = os.path.join(SALIDA, "indice_modelos.json")
    # Lo entrenado en ejecuciones anteriores se conserva (se sustituye si se reentrena)
    filas = pd.read_csv(csv_out).to_dict("records") if os.path.exists(csv_out) else []
    indice = json.load(open(idx_out)) if os.path.exists(idx_out) else []

    def sustituye(lista, nueva):
        lista[:] = [e for e in lista
                    if (e["tarea"], e["modelo"]) != (nueva["tarea"], nueva["modelo"])]
        lista.append(nueva)

    for tarea in TAREAS:
        f_tr = TRAIN.format(tarea=tarea)
        print(f"\n[+] Tarea {tarea}: cargando {os.path.basename(f_tr)}")
        tr = carga(f_tr)

        feats = [c for c in tr.columns
                 if c.lower() not in ID_COLS and c.lower() not in META_COLS
                 and pd.api.types.is_numeric_dtype(tr[c])]
        feats = [c for c in feats if tr[c].nunique(dropna=True) > 1]   # fuera constantes
        feats = [c for c in feats if c not in EXCLUIR]
        ok = ~tr[feats].replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
        rep.write(f"\n################ TAREA {tarea} ################\n")
        rep.write(f"Train: {f_tr}\nFeatures ({len(feats)}): {feats}\n")
        rep.write(f"Filas descartadas por NaN/Inf: {int((~ok).sum())}\n")
        tr = tr[ok].reset_index(drop=True)

        if tarea == "bin":
            nombres = ["benigno", "ataque"]
            y = tr["label_bin"].astype(int).to_numpy()
        else:
            le = LabelEncoder().fit(tr["clase"])
            nombres = list(le.classes_)
            y = le.transform(tr["clase"])
            json.dump(nombres, open(os.path.join(SALIDA, "clases_multi.json"), "w"))
        i_ben = nombres.index("benigno")
        n_cl = len(nombres)

        # Entrenamiento / validacion, ambos del dia de train: por bloques de tiempo y
        # estratificado por clase (una de las round(1/VAL) particiones es la validacion)
        g = bloques_tiempo(tr)
        estr = tr["clase"].to_numpy()
        if g is not None:
            sgk = StratifiedGroupKFold(n_splits=max(2, int(round(1 / VAL))), shuffle=True, random_state=SEED)
            i_tr, i_va = next(sgk.split(np.zeros(len(tr)), estr, g))
            modo = f"por bloques de {BLOQUE_S} s ({len(np.unique(g)):,} bloques)"
        else:
            i_tr, i_va = train_test_split(np.arange(len(tr)), test_size=VAL,
                                          random_state=SEED, stratify=estr)
            modo = "al azar (sin Timestamp legible)"
        print(f"[+] Features: {len(feats)}   entrenamiento {len(i_tr):,}   validacion {len(i_va):,}  {modo}")
        rep.write(f"Particion entrenamiento/validacion {modo}\n")
        rep.write("Entrenamiento:\n" + pd.Series(np.array(nombres)[y[i_tr]]).value_counts().to_string() + "\n")
        rep.write("Validacion:\n" + pd.Series(np.array(nombres)[y[i_va]]).value_counts().to_string() + "\n")

        X = tr[feats].to_numpy(np.float64)
        sc = nuevo_scaler(feats).fit(X[i_tr])
        X_esc = np.asarray(sc.transform(X), dtype=np.float32)
        X_raw = X.astype(np.float32)
        pickle.dump(sc, open(os.path.join(SALIDA, f"scaler_{tarea}.pkl"), "wb"))
        json.dump(feats, open(os.path.join(SALIDA, f"features_{tarea}.json"), "w"), indent=1)
        n_in = X_esc.shape[1]
        clase_va = estr[i_va]
        cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(n_cl), y=y[i_tr]))) if PESOS else None

        hechos = {(e["tarea"], e["modelo"]) for e in indice
                  if os.path.exists(os.path.join(SALIDA, e["fichero"]))}
        for nom in modelos:
            if SALTA_HECHOS and (tarea, nom) in hechos:
                print(f"\n=== {tarea} | {nom} === ya entrenado; se salta (SALTA_HECHOS)", flush=True)
                continue
            es_red = nom in REDES
            if es_red and tf is None:
                importa_tf()
            print(f"\n=== {tarea} | {nom} ===", flush=True)

            Xa = X_raw if nom in ARBOLES else X_esc
            if nom in SECUENCIA:
                Xa = Xa.reshape(-1, n_in, 1)

            params = {}
            t0 = time.perf_counter()
            if es_red:
                m = modelo_red(nom, n_in, n_cl)
                cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                    restore_best_weights=True),
                      keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                        patience=3, verbose=0)]
                m.fit(Xa[i_tr], y[i_tr], validation_data=(Xa[i_va], y[i_va]),
                      epochs=EPOCAS, batch_size=BATCH, callbacks=cb,
                      class_weight=cw, verbose=2)
            else:
                est = modelo_sklearn(nom, n_cl)
                params = ajusta(nom, est, Xa, y, g, i_tr, n_cl, rep)
                est.set_params(**params)
                i_fit = i_tr
                if nom == "svm" and SVM_MAX and len(i_tr) > SVM_MAX:
                    i_fit, _ = train_test_split(i_tr, train_size=SVM_MAX, random_state=SEED, stratify=y[i_tr])
                    rep.write(f"SVM entrenada con {len(i_fit):,} filas (SVM_MAX)\n")
                print(f"  entrenando {nom} final con {len(i_fit):,} filas ({time.strftime('%H:%M')})", flush=True)
                t0 = time.perf_counter()               # el tiempo de entrenamiento no incluye el ajuste
                if nom == "xgb" and PESOS:
                    m = est.fit(Xa[i_fit], y[i_fit], sample_weight=compute_sample_weight("balanced", y[i_fit]))
                else:
                    m = est.fit(Xa[i_fit], y[i_fit])
            t_train = time.perf_counter() - t0
            path, kb = guarda(m, nom, tarea, es_red)

            p_va = predice(m, Xa[i_va], es_red, n_cl)
            us_fila, ms_lote = tiempos(m, Xa[i_va], es_red, n_cl)
            met = metricas(y[i_va], p_va, nombres, i_ben)
            if tarea == "bin":   # que fraccion de cada familia de ataque se detecta
                for c in sorted(set(clase_va) - {"benigno"}):
                    met[f"det_{c}"] = float((p_va[clase_va == c] == 1).mean())
            fila = {"tarea": tarea, "modelo": nom, **met, "t_train_s": t_train, "tam_KB": kb,
                    "us_por_fila": us_fila, f"ms_lote{LOTE}": ms_lote, "params": json.dumps(params)}
            sustituye(filas, fila)
            pd.DataFrame(filas).to_csv(csv_out, index=False)   # se guarda tras cada modelo

            sustituye(indice, {"tarea": tarea, "modelo": nom,
                               "fichero": os.path.basename(path),
                               "escalado": nom not in ARBOLES,
                               "secuencia": nom in SECUENCIA,
                               "scaler": f"scaler_{tarea}.pkl",
                               "features": f"features_{tarea}.json",
                               "clases": nombres,
                               "params": params})
            json.dump(indice, open(idx_out, "w"), indent=1)

            cm = dibuja_cm(y[i_va], p_va, nombres, f"{nom} {tarea} (validacion, dia de train)",
                           f"cm_val_{nom}_{tarea}")
            rep.write(f"\n===== {tarea} | {nom} (validacion) =====\n")
            rep.write(classification_report(y[i_va], p_va, labels=list(range(n_cl)),
                                            target_names=nombres, digits=4, zero_division=0))
            rep.write("Matriz (filas real, columnas predicha). Orden: " + ", ".join(nombres) + "\n")
            rep.write(np.array2string(cm) + "\n")
            rep.write(f"FPR={met['fpr']:.4f}  det={met['det']:.4f}  t_train={t_train:.1f}s  "
                      f"tam={kb:.0f}KB  {us_fila:.2f} us/fila  {ms_lote:.2f} ms/lote de {LOTE}\n")
            rep.flush()
            print(f"validacion: F1m={met['f1_macro']:.4f} acc={met['acc']:.4f} "
                  f"FPR={met['fpr']:.4f} det={met['det']:.4f} | {t_train:.1f} s  {kb:.0f} KB  "
                  f"{us_fila:.2f} us/fila  {ms_lote:.2f} ms/lote{LOTE}")

    rep.close()
    return filas


def resumen(filas, titulo):
    """Resumen (validacion, dia de train): todo lo entrenado hasta ahora, no solo esta ejecucion."""
    orden = {m: i for i, m in enumerate(ORDEN)}
    df = pd.DataFrame(filas)
    df = df.sort_values(["tarea", "modelo"], key=lambda s: s.map(orden) if s.name == "modelo" else s)
    cols = [c for c in ["modelo", "f1_macro", "acc", "fpr", "det", "t_train_s", "tam_KB",
                        "us_por_fila", f"ms_lote{LOTE}"] if c in df.columns]
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        for tarea in df["tarea"].unique():
            d = df[df["tarea"] == tarea].dropna(axis=1, how="all")
            print(f"\n================ {tarea} (validacion, {titulo}) ================")
            print(d[[c for c in cols if c in d.columns]].to_string(index=False))
            extra = [c for c in d.columns if c.startswith("det_") or c.startswith("rec_")]
            print(d[["modelo"] + extra].to_string(index=False))




def main():
    global SALIDA
    print(f"{VERSION}  ({time.strftime('%Y-%m-%d %H:%M')})  XS={XS}  X_ELEGIDO={X_ELEGIDO}  "
          f"TAREAS={TAREAS}  MODELOS={MODELOS}  EXTRA={EXTRA}  VARIANTE='{VARIANTE}' -> {MODELOS_DIR}")
    todas = []
    for x in XS:
        nx = f"X{x:g}"
        modelos = MODELOS + EXTRA if x == X_ELEGIDO else MODELOS_OTROS_X
        if not modelos:
            continue
        TRAIN = os.path.join(DATOS, nx, f"train{VARIANTE}_{{tarea}}.csv")
        if not all(os.path.exists(TRAIN.format(tarea=t)) for t in TAREAS):
            print(f"\n!! {nx}: no estan sus train en {os.path.join(DATOS, nx)} (lanza pasoB1); se salta")
            continue
        SALIDA = os.path.join(MODELOS_DIR, nx)
        print(f"\n################################ {nx}: {modelos} ################################")
        filas = entrena(TRAIN, modelos)
        resumen(filas, f"dia 2, {nx}")
        todas += [{"X": x, **f} for f in filas]
    if not todas:
        raise SystemExit(f"ERROR: no hay ningun train en {DATOS}")
    df = pd.DataFrame(todas)
    os.makedirs(MODELOS_DIR, exist_ok=True)
    df.to_csv(os.path.join(MODELOS_DIR, "validacion_todos.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        for tarea in df["tarea"].unique():
            d = df[df["tarea"] == tarea].assign(X=lambda z: z["X"].map(lambda v: f"X{v:g}"))
            for met in ("f1_macro", "fpr", "det"):
                t = d.pivot_table(index="X", columns="modelo", values=met, sort=False)
                print(f"\n==== {tarea}: {met} de validacion (dia 2) por X ====")
                print(t.to_string())
    print(f"\n[+] Modelos en {MODELOS_DIR}/X<x>/ y la tabla de todos los X en {MODELOS_DIR}/validacion_todos.csv")


if __name__ == "__main__":
    main()
