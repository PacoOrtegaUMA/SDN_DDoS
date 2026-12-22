#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# paso4_evalua_test.py
# v1.4  (2026-12-22)
#
# Paso 4: evalua los modelos entrenados (paso3_entrena_modelos.py, carpeta
# modelos_v4_franjas) sobre el test del dia 1 (paso2_crea_dataset.py con
# DIA = "03_11", ataques etiquetados por franja), con flujos
# completos, como se evalua en la literatura. Para cada tarea (binario y
# multiclase) y cada modelo carga el test, quita las columnas que el modelo
# no usa, rellena los valores no finitos con los limites del train (+Inf ->
# maximo finito de esa columna en el train, -Inf -> minimo, NaN -> 0; lo
# mismo que se hizo al crear el train), aplica el escalado guardado si el
# modelo lo usa y predice. Calcula accuracy, accuracy balanceada, F1 macro,
# deteccion (% de flujos de ataque que no se clasifican como benignos) y FPR
# (% de benignos clasificados como ataque), y para cada etiqueta del test la
# deteccion y, en multiclase, el % que va a su clase correcta y la clase a la
# que va la mayoria. Las etiquetas de EXCLUIR no cuentan en las metricas
# globales, pero salen igual en la tabla por etiqueta. Dibuja la matriz de
# confusion de cada modelo. Mide tambien lo que tarda cada modelo: por fila
# (todo el test de golpe), por lote de LOTE filas en un hilo, como un sondeo
# con LOTE reglas (mediana y p99 de REPS repeticiones, preparacion incluida:
# relleno y escalado), y el tamano del fichero del modelo. EXCLUIR esta vacio
# porque el test etiquetado por franja no tiene PortMap ni UDPLag.
#
# Lee:     dataset_v4_franjas/test_bin.csv, test_multi.csv (y train_*.csv para
#          los limites), modelos_v4_franjas/ (indice_modelos.json, modelos, escalados)
# Escribe: SALIDA/resultados_test.txt (lo que sale por pantalla),
#          resultados_test.csv (una fila por tarea y modelo),
#          por_etiqueta_test.csv, tabla_paper_<tarea>.tex y cm_test_<modelo>_<tarea>.png
# Uso:     python3 paso4_evalua_test.py
# =============================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"     # portatil: una sola GPU ("2" en el servidor)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix)

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE        = AQUI                                    # carpeta de este script
DATOS       = f"{BASE}/dataset_v4_franjas"
MODELOS_DIR = f"{BASE}/modelos_v4_franjas"
SALIDA      = f"{BASE}/resultados_test_franjas"
TAREAS      = ["bin", "multi"]
MODELOS     = None          # None = todos los de indice_modelos.json; o p. ej. ["rf", "dnn"]
EXCLUIR     = []            # etiquetas del test fuera de las metricas globales, p. ej. ["Portmap"]
LOTE        = 100           # filas por lote para medir la latencia (como un sondeo con LOTE reglas)
REPS        = 50            # repeticiones de la medida por lote
MODELOS_TABLA = ["rf", "xgb", "svm", "dnn"]   # modelos (y orden) de la tabla del paper; los demas solo en el csv
# -----------------------------------------------------------------

_LOG = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def limites(tarea, feats):
    """Maximo y minimo finitos de cada feature en el train (para rellenar +Inf y -Inf)."""
    df = pd.read_csv(f"{DATOS}/train_{tarea}.csv", usecols=lambda c: c in set(feats), low_memory=False)
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X.max().fillna(0).to_numpy(float), X.min().fillna(0).to_numpy(float)


def carga_modelos():
    indice = json.load(open(os.path.join(MODELOS_DIR, "indice_modelos.json")))
    indice = [m for m in indice if m["tarea"] in TAREAS and (MODELOS is None or m["modelo"] in MODELOS)]
    keras = None
    if any(m["fichero"].endswith((".keras", ".h5")) for m in indice):
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        from tensorflow import keras as _k
        keras = _k
    lim, out = {}, []
    for m in indice:
        p = os.path.join(MODELOS_DIR, m["fichero"])
        feats = json.load(open(os.path.join(MODELOS_DIR, m["features"])))
        if m["tarea"] not in lim:
            lim[m["tarea"]] = limites(m["tarea"], feats)
        es_red = p.endswith((".keras", ".h5"))
        obj = keras.models.load_model(p, compile=False) if es_red else pickle.load(open(p, "rb"))
        out.append({**m, "obj": obj, "es_red": es_red, "feats": feats, "lim": lim[m["tarea"]],
                    "scaler_obj": pickle.load(open(os.path.join(MODELOS_DIR, m["scaler"]), "rb"))})
    return out


def prepara(m, df):
    """Lo que hace el controlador antes del modelo: rellena los no finitos y escala."""
    X = df[m["feats"]].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    vmax, vmin = m["lim"]
    X = np.where(np.isposinf(X), vmax[None, :], np.where(np.isneginf(X), vmin[None, :], X))
    X = np.nan_to_num(X, nan=0.0)
    if m["escalado"]:
        X = m["scaler_obj"].transform(X)
    X = np.asarray(X, dtype=np.float32)
    if m["es_red"] and m["secuencia"]:
        X = X.reshape(-1, X.shape[1], 1)
    return X


def clasifica(m, X, lote=False):
    if not m["es_red"]:
        return np.asarray(m["obj"].predict(X))
    p = m["obj"].predict_on_batch(X) if lote else m["obj"].predict(X, batch_size=8192, verbose=0)
    p = np.asarray(p)
    return (p.ravel() >= 0.5).astype(int) if len(m["clases"]) == 2 else p.argmax(axis=1)


def predice(m, df):
    return clasifica(m, prepara(m, df))


def tiempo_lote(m, df, n):
    """Milisegundos (mediana y p99 de REPS repeticiones) en clasificar n filas de golpe,
    preparacion incluida, como en un sondeo con n reglas vivas. Los modelos de
    sklearn/xgboost van en un hilo, como irian en el controlador."""
    n = max(1, int(n))
    sub = df.iloc[:n] if len(df) >= n else df.sample(n, replace=True, random_state=0)
    obj, nj = m["obj"], None
    if not m["es_red"] and hasattr(obj, "get_params") and "n_jobs" in obj.get_params():
        nj = obj.get_params()["n_jobs"]
        obj.set_params(n_jobs=1)
    rep = []
    for _ in range(REPS + 1):
        t0 = time.perf_counter()
        clasifica(m, prepara(m, sub), lote=True)
        rep.append(time.perf_counter() - t0)
    if nj is not None:
        obj.set_params(n_jobs=nj)
    rep = np.array(rep[1:]) * 1e3                      # la primera no cuenta (calentamiento)
    return float(np.median(rep)), float(np.percentile(rep, 99))


def cpu():
    try:
        nom = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        nom = "?"
    return f"{nom}, {os.cpu_count()} hilos"


NOMBRES = {"rf": "RF", "xgb": "XGBoost", "svm": "SVM", "dnn": "DNN", "knn": "KNN", "cnn": "CNN",
           "gru": "GRU", "lstm": "LSTM"}


def prf(y, p, t, presentes):
    """Precision, recall y F1 como en la tabla del paper: en binario, de la clase
    ataque (positiva = 1); en multiclase, la media macro de las clases del test."""
    if t == "bin":
        kw = dict(pos_label=1, average="binary", zero_division=0)
    else:
        kw = dict(labels=presentes, average="macro", zero_division=0)
    return (precision_score(y, p, **kw), recall_score(y, p, **kw), f1_score(y, p, **kw))


def tabla_paper(df, t, fichero, titulo, etiqueta, ms_col=None):
    """Tabla como la del paper (Accuracy, Precision, Recall, F1, FPR y, si hay,
    milisegundos por sondeo), con lo mejor de cada columna en negrita, en LaTeX
    (fichero) y en texto (lo devuelve para el log). Solo los modelos de
    MODELOS_TABLA que esten."""
    d = df[df["modelo"].isin(MODELOS_TABLA)].copy()
    if d.empty:
        return ""
    d["_o"] = d["modelo"].map({k: i for i, k in enumerate(MODELOS_TABLA)})
    d = d.sort_values("_o")
    cols = [("acc", "Accuracy", max, 4), ("precision", "Precision", max, 4), ("recall", "Recall", max, 4),
            ("f1", "F1-score", max, 4), ("fpr", "FPR", min, 4)]
    if ms_col and ms_col in d.columns:
        cols.append((ms_col, "Time (ms)", min, 2))
    mejor = {c: f(d[c].round(n)) for c, _, f, n in cols}
    lin = ["\\begin{table}[t]", f"\\caption{{{titulo}}}", f"\\label{{{etiqueta}}}", "\\centering",
           "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
           "\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
           "Model & " + " & ".join(n for _, n, _, _ in cols) + " \\\\", "\\midrule"]
    txt = [f"{'Model':10s}" + "".join(f"{n:>12s}" for _, n, _, _ in cols)]
    for r in d.itertuples():
        celdas, ct = [], []
        for c, _, _, n in cols:
            v = getattr(r, c)
            s = f"{v:.{n}f}"
            celdas.append(f"\\textbf{{{s}}}" if round(v, n) == mejor[c] else s)
            ct.append(f"{s + ('*' if round(v, n) == mejor[c] else ''):>12s}")
        nom = NOMBRES.get(r.modelo, r.modelo)
        lin.append(f"{nom} & " + " & ".join(celdas) + " \\\\")
        txt.append(f"{nom:10s}" + "".join(ct))
    lin += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(fichero, "w") as f:
        f.write("\n".join(lin) + "\n")
    return "\n".join(txt) + "\n  (* = mejor de la columna; en binario Precision/Recall/F1 de la clase ataque, en multiclase media macro)"


def dibuja_cm(y, p, clases, presentes, titulo, fichero):
    cm = confusion_matrix(y, p, labels=list(range(len(clases))))[presentes]
    with np.errstate(invalid="ignore", divide="ignore"):
        cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.1 * len(clases) + 2.5, 1.0 * len(presentes) + 2))
    im = ax.imshow(np.nan_to_num(cmn), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(clases)))
    ax.set_xticklabels(clases, rotation=45, ha="right")
    ax.set_yticks(range(len(presentes)))
    ax.set_yticklabels([clases[i] for i in presentes])
    for i in range(len(presentes)):
        for j in range(len(clases)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, fichero), dpi=150)
    plt.close(fig)


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "resultados_test.txt"), "w", encoding="utf-8")
    log(f"paso4_evalua_test.py v1.4  ({time.strftime('%Y-%m-%d %H:%M')})  CPU: {cpu()}")
    log(f"Modelos: {MODELOS_DIR}\nTest:    {DATOS}/test_<tarea>.csv\nFuera de las metricas globales: {EXCLUIR or 'ninguna'}")
    modelos = carga_modelos()
    tests = {t: pd.read_csv(f"{DATOS}/test_{t}.csv", low_memory=False) for t in TAREAS}
    glob_rows, etq_rows = [], []
    for m in modelos:
        t, nom, clases = m["tarea"], m["modelo"], m["clases"]
        te = tests[t]
        i_ben = clases.index("benigno")
        t0 = time.perf_counter()
        p = predice(m, te)
        us_fila = (time.perf_counter() - t0) / len(te) * 1e6
        ms_lote, ms_lote99 = tiempo_lote(m, te, LOTE)
        tam_kb = os.path.getsize(os.path.join(MODELOS_DIR, m["fichero"])) / 1024
        if t == "bin":
            y = te["label_bin"].astype(int).to_numpy()
        else:
            y = te["clase"].map({c: i for i, c in enumerate(clases)}).fillna(-1).astype(int).to_numpy()
        es_ata = (te["clase"] != "benigno").to_numpy()
        pred_ata = (p != i_ben)
        cuenta = ~te["Label"].isin(EXCLUIR).to_numpy()
        yc, pc = y[cuenta], p[cuenta]
        presentes = sorted(set(yc) - {-1})
        pre, rec, f1 = prf(yc, pc, t, presentes)
        glob_rows.append({
            "tarea": t, "modelo": nom, "flujos": int(cuenta.sum()),
            "acc": accuracy_score(yc, pc),
            "acc_bal": balanced_accuracy_score(yc, pc),
            "precision": pre, "recall": rec, "f1": f1,
            "f1_macro": f1_score(yc, pc, labels=presentes, average="macro", zero_division=0),
            "deteccion": float(pred_ata[cuenta & es_ata].mean()),
            "fpr": float(pred_ata[cuenta & ~es_ata].mean()),
            "us_fila": us_fila, f"ms_lote{LOTE}": ms_lote, f"ms_lote{LOTE}_p99": ms_lote99, "tam_KB": tam_kb})
        for lab, g in te.groupby("Label"):
            idx = g.index.to_numpy()
            fila = {"tarea": t, "modelo": nom, "Label": lab, "clase": g["clase"].iloc[0], "flujos": len(idx),
                    "como_ataque": float(pred_ata[idx].mean())}
            if t == "multi":
                fila["clase_correcta"] = float((p[idx] == y[idx]).mean())
                vc = pd.Series(np.array(clases)[p[idx]]).value_counts(normalize=True)
                fila["va_sobre_todo_a"] = f"{vc.index[0]} ({vc.iloc[0]:.0%})"
            etq_rows.append(fila)
        dibuja_cm(y[cuenta], p[cuenta], clases, presentes, f"{nom} {t} (test, dia 1)", f"cm_test_{nom}_{t}.png")
        print(f"    {t:5s} {nom}: hecho ({us_fila:.2f} us/fila, {ms_lote:.2f} ms/lote de {LOTE}, {tam_kb:,.0f} KB)",
              flush=True)

    g = pd.DataFrame(glob_rows)
    e = pd.DataFrame(etq_rows)
    g.to_csv(os.path.join(SALIDA, "resultados_test.csv"), index=False)
    e.to_csv(os.path.join(SALIDA, "por_etiqueta_test.csv"), index=False)
    orden = {k: i for i, k in enumerate(["rf", "xgb", "svm", "dnn", "knn", "cnn", "gru", "lstm"])}
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        for t in TAREAS:
            gt = g[g["tarea"] == t].sort_values("modelo", key=lambda s: s.map(orden))
            et = e[e["tarea"] == t]
            if gt.empty:
                continue
            titulo = ("Performance of the baseline models (CICFlowMeter features) on the test day, "
                      + ("binary classification." if t == "bin" else "multi-class classification."))
            tab = tabla_paper(gt, t, os.path.join(SALIDA, f"tabla_paper_{t}.tex"), titulo,
                              f"tab:baseline_{t}", f"ms_lote{LOTE}")
            if tab:
                log(f"\n================ {t}: TABLA DEL PAPER (test dia 1; Time = ms por lote de {LOTE}) "
                    f"-> tabla_paper_{t}.tex ================")
                log(tab)
            log(f"\n================ {t}: test dia 1 (flujos completos), todas las columnas ================")
            log(gt.drop(columns="tarea").to_string(index=False))
            log(f"  us_fila: todo el test de golpe con todos los nucleos, preparacion incluida; "
                f"ms_lote{LOTE}: {LOTE} filas en un hilo (mediana y p99 de {REPS}); tam_KB: fichero del modelo")
            log(f"\n--- {t}: % de flujos de cada etiqueta clasificados como ataque ---")
            log(et.pivot(index="Label", columns="modelo", values="como_ataque")[gt["modelo"]].to_string())
            if t == "multi":
                log("\n--- multi: % de flujos de cada etiqueta que van a su clase correcta ---")
                log(et.pivot(index="Label", columns="modelo", values="clase_correcta")[gt["modelo"]].to_string())
                log("\n--- multi: clase a la que van la mayoria de los flujos de cada etiqueta ---")
                log(et.pivot(index="Label", columns="modelo", values="va_sobre_todo_a")[gt["modelo"]].to_string())
    log(f"\n[+] Resultados en {SALIDA}/")
    _LOG.close()


if __name__ == "__main__":
    main()