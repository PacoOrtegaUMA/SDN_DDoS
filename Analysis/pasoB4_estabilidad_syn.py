#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# pasoB4_estabilidad_syn.py
# v1.1  (2026-12-22)
#
# Demuestra (con numeros, no con palabras) por que RF y XGBoost binarios
# pierden el Syn del dia de test en unos X si y en otros no, y que no es un
# efecto de X. Tres pruebas, para cada X y cada modelo binario:
#
#  1) Semillas. Reentrena cada modelo con SEMILLAS distintas, con los mismos
#     hiperparametros que eligio pasoB2 (indice_modelos.json, sin volver a
#     buscar) y el mismo procedimiento (particion por bloques de tiempo,
#     escalado, pesos de clase). La semilla cambia la particion
#     entrenamiento/validacion y el azar del modelo. Si el Syn depende de la
#     semilla (a veces 100 %, a veces 0 %), es inestabilidad del modelo, no X.
#  2) Contrafactual. A las filas Syn del test se les pone el Down/Up mediano
#     del Syn del dia de train (lo unico que cambia entre dias) y se vuelven a
#     clasificar. Si pasan a detectarse, el fallo es esa variable.
#  3) Cortes. En RF y XGBoost cuenta los cortes (umbrales) de los arboles
#     sobre Down/Up y en que zona caen: entre el Syn del train (~0.10) y el del
#     test (~0.40) un corte manda el Syn del test al lado benigno (si la
#     decision pasa por el); entre 0.40 y el benigno (~1) lo deja en el lado
#     ataque. Va a la figura downup_X<X_FIG>.png junto con el Down/Up de cada
#     grupo.
#
# Ademas da el F1 sin las filas Syn del test (que pasa si se quita Syn).
#
# Lee:     dataset_openflow/X<x>/train_bin.csv, test_bin.csv;
#          modelos_openflow/X<x>/indice_modelos.json, features_bin.json
# Escribe: SALIDA/semillas.csv (una fila por X, modelo y semilla),
#          cortes_downup.csv, estabilidad_syn.txt, tabla_semillas.tex y
#          downup_X<X_FIG>.png
# Uso:     python3 pasoB4_estabilidad_syn.py
# =============================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"     # portatil: una sola GPU ("2" en el servidor)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"

import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE        = AQUI                                    # carpeta de este script
DATOS       = f"{BASE}/dataset_openflow"
MODELOS_DIR = f"{BASE}/modelos_openflow"
SALIDA      = f"{BASE}/resultados_openflow/estabilidad_syn"
XS          = [0.5, 1, 1.5, 2, 3, 5]
MODELOS     = ["rf", "xgb", "svm", "dnn"]   # la DNN es la que mas tarda: quitala para una prueba rapida
SEMILLAS    = [0, 1, 2, 3, 4]
ATAQUE      = "Syn"                         # etiqueta (columna Label) del ataque que se estudia
DOWNUP      = "Down/Up Ratio"
X_FIG       = 1                             # X de la figura
# Igual que pasoB2 (no tocar si no se ha tocado alli)
VAL, BLOQUE_S, PESOS, ONEHOT_PROTO = 0.15, 60, True, True
EPOCAS, BATCH = 50, 256
# -----------------------------------------------------------------

PROTO_COLS = ["ip_proto", "Protocol"]
ARBOLES = {"rf", "xgb"}
_LOG = None
tf = keras = layers = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


# ----------------------- como en pasoB2 -----------------------
def bloques_tiempo(tr):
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
    return np.floor(seg.fillna(-BLOQUE_S) / BLOQUE_S).astype(np.int64).to_numpy()


def nuevo_scaler(feats):
    num = Pipeline([("asinh", FunctionTransformer(np.arcsinh)), ("std", StandardScaler())])
    ip = [i for i, f in enumerate(feats) if f in PROTO_COLS] if ONEHOT_PROTO else []
    if not ip:
        return num
    try:
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        oh = OneHotEncoder(handle_unknown="ignore", sparse=False)
    resto = [i for i in range(len(feats)) if i not in ip]
    return ColumnTransformer([("proto", oh, ip), ("num", num, resto)])


def importa_tf():
    global tf, keras, layers
    import tensorflow as _tf
    tf = _tf
    tf.config.optimizer.set_jit(False)
    from tensorflow import keras as _k
    keras, layers = _k, _k.layers
    tf.get_logger().setLevel("ERROR")


def dnn(n_in):
    capas = [keras.Input(shape=(n_in,))]
    for u in (256, 128, 64):
        capas += [layers.Dense(u, activation="relu"), layers.BatchNormalization(), layers.Dropout(0.5)]
    m = keras.Sequential(capas + [layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy", jit_compile=False)
    return m


def nuevo_modelo(nom, params, semilla):
    cw = "balanced" if PESOS else None
    if nom == "rf":
        m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=semilla, class_weight=cw)
    elif nom == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(objective="binary:logistic", tree_method="hist", n_jobs=-1, random_state=semilla,
                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
    elif nom == "svm":
        m = SVC(kernel="rbf", C=10, gamma="scale", class_weight=cw, cache_size=2000, random_state=semilla)
    else:
        raise ValueError(nom)
    return m.set_params(**params)


# ----------------------------- datos -----------------------------
def carga(path, feats):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for c in feats:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def matriz(df, feats, vmax, vmin):
    X = df[feats].to_numpy(np.float64)
    X = np.where(np.isposinf(X), vmax[None, :], np.where(np.isneginf(X), vmin[None, :], X))
    return np.nan_to_num(X, nan=0.0)


def predice(m, nom, X_raw, sc):
    if nom in ARBOLES:
        return np.asarray(m.predict(X_raw.astype(np.float32))).astype(int)
    Xe = np.asarray(sc.transform(X_raw), dtype=np.float32)
    if nom == "dnn":
        return (m.predict(Xe, batch_size=4096, verbose=0).ravel() >= 0.5).astype(int)
    return np.asarray(m.predict(Xe)).astype(int)


def cortes(m, nom, j):
    """Umbrales de los arboles sobre la variable j."""
    if nom == "rf":
        return np.concatenate([e.tree_.threshold[e.tree_.feature == j] for e in m.estimators_])
    if nom == "xgb":
        t = m.get_booster().trees_to_dataframe()
        return t.loc[t["Feature"] == f"f{j}", "Split"].to_numpy(float)
    return np.array([])


# ----------------------------- un X -----------------------------
def un_x(x):
    nx = f"X{x:g}"
    mdir, ddir = os.path.join(MODELOS_DIR, nx), os.path.join(DATOS, nx)
    if not os.path.exists(os.path.join(mdir, "indice_modelos.json")):
        log(f"\n!! {nx}: no hay modelos; se salta")
        return [], [], None
    indice = {e["modelo"]: e for e in json.load(open(os.path.join(mdir, "indice_modelos.json")))
              if e["tarea"] == "bin"}
    feats = json.load(open(os.path.join(mdir, "features_bin.json")))
    tr = carga(os.path.join(ddir, "train_bin.csv"), feats)
    te = carga(os.path.join(ddir, "test_bin.csv"), feats)
    ok = ~tr[feats].replace([np.inf, -np.inf], np.nan).isna().any(axis=1)
    tr = tr[ok].reset_index(drop=True)
    Xf = tr[feats].replace([np.inf, -np.inf], np.nan)
    vmax, vmin = Xf.max().fillna(0).to_numpy(float), Xf.min().fillna(0).to_numpy(float)

    X_tr = tr[feats].to_numpy(np.float64)
    y_tr = tr["label_bin"].astype(int).to_numpy()
    X_te = matriz(te, feats, vmax, vmin)
    y_te = te["label_bin"].astype(int).to_numpy()
    lab = te["Label"].to_numpy()
    es_syn, es_ben = lab == ATAQUE, y_te == 0
    sin_syn = ~es_syn
    j = feats.index(DOWNUP)

    # Down/Up de cada grupo y contrafactual
    proto = next((c for c in PROTO_COLS if c in feats), None)
    ben_tcp = (tr["label_bin"] == 0) & ((tr[proto] == 6) if proto else True)
    med = {"syn_train": float(tr.loc[tr["Label"] == ATAQUE, DOWNUP].median()),
           "syn_test": float(te.loc[es_syn, DOWNUP].median()),
           "benigno_tcp_train": float(tr.loc[ben_tcp, DOWNUP].median())}
    log(f"\n######## {nx} ########  train {len(tr):,} filas, test {len(te):,} ({int(es_syn.sum())} {ATAQUE})")
    log(f"Down/Up mediano: {ATAQUE} train {med['syn_train']:.3f}   {ATAQUE} test {med['syn_test']:.3f}   "
        f"benigno TCP train {med['benigno_tcp_train']:.3f}")
    X_cf = X_te.copy()
    X_cf[es_syn, j] = med["syn_train"]

    g = bloques_tiempo(tr)
    estr = tr["clase"].to_numpy()
    filas, filas_c = [], []
    for nom in MODELOS:
        if nom not in indice:
            log(f"  {nom}: no esta en el indice de {nx}; se salta")
            continue
        params = indice[nom].get("params") or {}
        for s in SEMILLAS:
            t0 = time.perf_counter()
            if g is not None:
                sgk = StratifiedGroupKFold(n_splits=max(2, int(round(1 / VAL))), shuffle=True, random_state=s)
                i_tr, i_va = next(sgk.split(np.zeros(len(tr)), estr, g))
            else:
                i_tr, i_va = train_test_split(np.arange(len(tr)), test_size=VAL, random_state=s, stratify=estr)
            sc = None
            if nom not in ARBOLES:
                sc = nuevo_scaler(feats).fit(X_tr[i_tr])
            if nom == "dnn":
                if tf is None:
                    importa_tf()
                keras.utils.set_random_seed(s)
                Xe = np.asarray(sc.transform(X_tr), dtype=np.float32)
                m = dnn(Xe.shape[1])
                cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(2), y=y_tr[i_tr]))) \
                    if PESOS else None
                cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                      keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=0)]
                m.fit(Xe[i_tr], y_tr[i_tr], validation_data=(Xe[i_va], y_tr[i_va]), epochs=EPOCAS,
                      batch_size=BATCH, callbacks=cb, class_weight=cw, verbose=0)
            else:
                m = nuevo_modelo(nom, params, s)
                Xa = X_tr.astype(np.float32) if nom in ARBOLES else np.asarray(sc.transform(X_tr), np.float32)
                if nom == "xgb" and PESOS:
                    m.fit(Xa[i_tr], y_tr[i_tr], sample_weight=compute_sample_weight("balanced", y_tr[i_tr]))
                else:
                    m.fit(Xa[i_tr], y_tr[i_tr])
            p = predice(m, nom, X_te, sc)
            p_cf = predice(m, nom, X_cf, sc)
            f = {"X": x, "modelo": nom, "semilla": s,
                 "f1": f1_score(y_te, p, zero_division=0),
                 "precision": precision_score(y_te, p, zero_division=0),
                 "recall": recall_score(y_te, p, zero_division=0),
                 "fpr": float(p[es_ben].mean()),
                 "f1_sin_syn": f1_score(y_te[sin_syn], p[sin_syn], zero_division=0),
                 "det_syn": float(p[es_syn].mean()),
                 "det_syn_contrafactual": float(p_cf[es_syn].mean())}
            for L in sorted(set(lab[~es_ben]) - {ATAQUE}):
                f[f"det_{L}"] = float(p[lab == L].mean())
            c = cortes(m, nom, j)
            if len(c):
                a, b, bb = med["syn_train"], med["syn_test"], med["benigno_tcp_train"]
                f["cortes_downup"] = len(c)
                f["cortes_entre_syn"] = float(((c > a) & (c <= b)).mean())   # entre el Syn del train y el del test
                f["cortes_seguros"] = float(((c > b) & (c <= bb)).mean())
                filas_c += [{"X": x, "modelo": nom, "semilla": s, "umbral": float(u)} for u in c]
            filas.append(f)
            log(f"  {nom} semilla {s}: F1 {f['f1']:.4f}  {ATAQUE} {f['det_syn']:.1%} -> con Down/Up del train "
                f"{f['det_syn_contrafactual']:.1%}   F1 sin {ATAQUE} {f['f1_sin_syn']:.4f}"
                + (f"   cortes Down/Up {f['cortes_downup']} ({f['cortes_entre_syn']:.0%} entre los dos Syn)"
                   if "cortes_downup" in f else "") + f"   ({time.perf_counter() - t0:.0f} s)")
    figura = (tr, te, es_syn, med) if x == X_FIG else None
    return filas, filas_c, figura


def dibuja(fig_datos, cortes_df, fichero):
    tr, te, es_syn, med = fig_datos
    proto = next((c for c in PROTO_COLS if c in tr.columns), None)
    grupos = [(f"{ATAQUE} (dia de train)", tr.loc[tr["Label"] == ATAQUE, DOWNUP], "#1f77b4"),
              (f"{ATAQUE} (dia de test)", te.loc[es_syn, DOWNUP], "#d62728"),
              ("Benigno TCP (dia de train)",
               tr.loc[(tr["label_bin"] == 0) & ((tr[proto] == 6) if proto else True), DOWNUP], "#7f7f7f")]
    bins = np.linspace(0, 1.5, 61)
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for nombre, v, col in grupos:
        v = v.clip(upper=1.5).dropna()
        ax[0].hist(v, bins=bins, color=col, alpha=0.55, density=True, label=f"{nombre} (n={len(v):,})")
    ax[0].set_ylabel("Densidad")
    ax[0].legend(fontsize=8, frameon=False)
    for nom, col in (("rf", "#2ca02c"), ("xgb", "#9467bd")):
        u = cortes_df.loc[cortes_df["modelo"] == nom, "umbral"].clip(upper=1.5) if len(cortes_df) else []
        if len(u):
            ax[1].hist(u, bins=bins, color=col, alpha=0.6, label=f"Cortes de {nom.upper()} (todas las semillas)")
    ax[1].axvspan(med["syn_train"], med["syn_test"], color="#d62728", alpha=0.12,
                  label=f"Zona que manda el {ATAQUE} del test a benigno")
    ax[1].set_xlabel(DOWNUP)
    ax[1].set_ylabel("N.º de cortes")
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fichero, dpi=200)
    plt.close(fig)


def tabla_tex(df, fichero):
    orden = [m for m in ["rf", "xgb", "svm", "dnn"] if m in df["modelo"].unique()]
    xs = sorted(df["X"].unique())
    nombre = {"rf": "RF", "xgb": "XGBoost", "svm": "SVM", "dnn": "DNN"}
    g = df.groupby(["modelo", "X"])

    def bloque(col, titulo, pct):
        lin = [f"\\multicolumn{{{len(xs) + 1}}}{{@{{}}l}}{{\\textit{{{titulo}}}}} \\\\"]
        for m in orden:
            cel = []
            for x in xs:
                if (m, x) not in g.groups:
                    cel.append("--")
                    continue
                v = g.get_group((m, x))[col]
                cel.append(f"{100 * v.mean():.0f}$\\pm${100 * v.std(ddof=0):.0f}" if pct
                           else f"{v.mean():.3f}$\\pm${v.std(ddof=0):.3f}")
            lin.append(f"{nombre[m]} & " + " & ".join(cel) + " \\\\")
        return lin

    cuerpo = bloque("f1", "F1 binario", False) + ["\\midrule"] + \
        bloque("det_syn", f"Detecci\\'on de {ATAQUE} (\\%)", True) + ["\\midrule"] + \
        bloque("f1_sin_syn", f"F1 binario sin {ATAQUE}", False)
    tex = [f"% {os.path.basename(fichero)} - pasoB4_estabilidad_syn.py v1.1 ({time.strftime('%Y-%m-%d')})",
           "\\begin{table}[!t]", "\\centering",
           f"\\caption{{Media $\\pm$ desviaci\\'on de {len(SEMILLAS)} entrenamientos con semillas distintas "
           f"(mismos hiperpar\\'ametros) en el d\\'ia de test, seg\\'un $X$.}}",
           "\\label{tab:semillas}", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}",
           "\\begin{tabular}{@{}l" + "c" * len(xs) + "@{}}", "\\toprule",
           " & " + " & ".join(f"{x:g}\\,s" for x in xs) + " \\\\", "\\midrule"] + cuerpo + \
          ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(fichero, "w").write("\n".join(tex) + "\n")


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "estabilidad_syn.txt"), "w", encoding="utf-8")
    log(f"pasoB4_estabilidad_syn.py v1.1  ({time.strftime('%Y-%m-%d %H:%M')})  XS={XS}  MODELOS={MODELOS}  "
        f"SEMILLAS={SEMILLAS}  ATAQUE={ATAQUE}")
    filas, filas_c, fig_datos = [], [], None
    for x in XS:
        f, c, fd = un_x(x)
        filas += f
        filas_c += c
        fig_datos = fd or fig_datos
        if filas:      # se guarda tras cada X
            pd.DataFrame(filas).to_csv(os.path.join(SALIDA, "semillas.csv"), index=False)
    if not filas:
        raise SystemExit("No se ha entrenado nada: revisa DATOS y MODELOS_DIR")
    df, dc = pd.DataFrame(filas), pd.DataFrame(filas_c)
    dc.to_csv(os.path.join(SALIDA, "cortes_downup.csv"), index=False)

    log("\n================ Resumen: media (desviacion) de las semillas ================")
    for col, tit in (("f1", "F1 binario"), ("det_syn", f"Deteccion de {ATAQUE}"),
                     ("det_syn_contrafactual", f"Deteccion de {ATAQUE} con el Down/Up del train"),
                     ("f1_sin_syn", f"F1 binario sin {ATAQUE}"), ("cortes_entre_syn",
                     "Fraccion de cortes Down/Up entre el Syn del train y el del test")):
        if col not in df:
            continue
        t = df.groupby(["modelo", "X"])[col].agg(["mean", "std"]).dropna(how="all")
        t = t.apply(lambda r: f"{r['mean']:.3f} ({r['std']:.3f})", axis=1).unstack("X")
        log(f"\n{tit}\n{t.reindex([m for m in MODELOS if m in t.index]).to_string()}")
    log("\nMinimo y maximo de la deteccion de Syn entre semillas")
    t = df.groupby(["modelo", "X"])["det_syn"].agg(["min", "max"])
    t = t.apply(lambda r: f"{r['min']:.0%}-{r['max']:.0%}", axis=1).unstack("X")
    log(t.reindex([m for m in MODELOS if m in t.index]).to_string())

    tabla_tex(df, os.path.join(SALIDA, "tabla_semillas.tex"))
    if fig_datos is not None:
        dibuja(fig_datos, dc[dc["X"] == X_FIG] if len(dc) else dc, os.path.join(SALIDA, f"downup_X{X_FIG:g}.png"))
    log(f"\n[+] Resultados en {SALIDA}")
    _LOG.close()


if __name__ == "__main__":
    main()
