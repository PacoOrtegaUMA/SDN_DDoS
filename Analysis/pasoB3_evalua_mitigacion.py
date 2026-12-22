#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# pasoB3_evalua_mitigacion.py
# v1.5  (2026-12-22)
#
# Paso B3 (tercer paso del metodo propuesto): evalua en el dia 1 (test) los
# modelos de pasoB2_entrena_modelos.py, para cada tiempo de muestreo X, de
# dos formas. Primero por filas, igual que paso4_evalua_test.py en el
# baseline (mismo relleno de no finitos con los limites del train, mismo
# escalado y mismas metricas: accuracy, accuracy balanceada, F1 macro,
# deteccion y FPR, y por etiqueta), sobre dataset_openflow/X<x>/test_*.csv,
# para la tabla comparativa. Despues simulando el controlador sobre todas las
# filas del dia 1 (dataset_openflow/X<x>/contadores_03_11.csv): cada arranque
# de ataque (regla real o simulada; una regla que pasa de un ataque a otro
# cuenta como un arranque por ataque) se recorre sondeo a sondeo, del 1 al K,
# y se mitiga en el primer sondeo en que el modelo dice ataque (en
# multiclase, cualquier clase que no sea benigno). De ahi salen el % de
# arranques mitigados en <= 1, 2 ... K sondeos, el sondeo y los segundos que
# tarda (desde que empieza el ataque en esa regla: el inicio de la franja o
# la instalacion de la regla, lo que sea mas tarde) y, en multiclase, si la
# clase del sondeo que mitiga es la correcta; los arranques reales van
# aparte de los simulados. Del lado benigno (reglas reales etiquetadas
# BENIGN, de cualquier edad) salen el % de sondeos que el modelo marca como
# ataque y las reglas buenas que se habrian bloqueado (alguna vez marcadas),
# en total y por hora de captura. Las filas AMBIGUO no cuentan. Tiempo: lo
# que tarda cada modelo en clasificar todas las reglas vivas de un sondeo (con
# la mediana y el maximo de reglas reales vivas por sondeo del dia 1, en un
# hilo, preparacion incluida, mediana y p99 de REPS repeticiones), los
# microsegundos por fila del dia entero y el tamano del modelo. Saca ademas,
# para cada X y tarea, la tabla del paper por filas (Accuracy, Precision,
# Recall, F1, FPR y ms por el sondeo mas cargado de MODELOS_TABLA, lo mejor en
# negrita) en el log y en tabla_paper_<tarea>_X<x>.tex. Al final, una
# tabla por tarea y modelo con todos los X para elegir X.
#
# Con METODO = "_ventana" evalua los modelos de modelos_openflow_ventana con
# dataset_openflow_ventana y escribe en resultados_openflow_ventana; METODO = ""
# (el metodo del paper) usa las variables acumuladas.
#
# Lee:     dataset_openflow/X<x>/test_*.csv, train_*.csv (limites) y contadores_03_11.csv;
#          modelos_openflow/X<x>/ (indice_modelos.json, modelos, escalados);
#          descripcion_ataques/ventanas.csv (inicio de cada franja)
# Escribe: SALIDA/filas_test.csv, filas_por_etiqueta.csv, mitigacion_por_ataque.csv,
#          mitigacion_resumen.csv, pasoB3.txt y X<x>/cm_test_<modelo>_<tarea>.png
# Uso:     python3 pasoB3_evalua_mitigacion.py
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
METODO      = ""                              # "_ventana" = variables del ultimo periodo; "" = acumuladas (el del paper)
DATOS       = f"{BASE}/dataset_openflow{METODO}"      # pasoB1: una carpeta X<x> por X
MODELOS_DIR = f"{BASE}/modelos_openflow{METODO}"      # pasoB2: una carpeta X<x> por X
VENTANAS    = f"{BASE}/descripcion_ataques/ventanas.csv"
SALIDA      = f"{BASE}/resultados_openflow{METODO}"
DIA_TEST    = "03_11"
XS          = [0.1, 0.5, 1, 1.5, 2, 3, 5]             # los que no tengan datos o modelos se saltan
TAREAS      = ["bin", "multi"]
MODELOS     = None          # None = todos los entrenados para cada X; o p. ej. ["rf", "dnn"]
K           = 5             # sondeos que tiene el controlador para mitigar
REPS        = 50            # repeticiones de la medida de tiempo por sondeo
MODELOS_TABLA = ["rf", "xgb", "svm", "dnn"]   # modelos (y orden) de las tablas del paper; los demas solo en los csv
# -----------------------------------------------------------------

_LOG = None
ORDEN = {k: i for i, k in enumerate(["rf", "xgb", "svm", "dnn", "knn", "cnn", "gru", "lstm"])}
NO_ATAQUE = {"BENIGN", "AMBIGUO"}


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def limites(datos, tarea, feats):
    """Maximo y minimo finitos de cada feature en el train (para rellenar +Inf y -Inf)."""
    df = pd.read_csv(f"{datos}/train_{tarea}.csv", usecols=lambda c: c in set(feats), low_memory=False)
    X = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return X.max().fillna(0).to_numpy(float), X.min().fillna(0).to_numpy(float)


def carga_modelos(datos, mdir):
    indice = json.load(open(os.path.join(mdir, "indice_modelos.json")))
    indice = [m for m in indice if m["tarea"] in TAREAS and (MODELOS is None or m["modelo"] in MODELOS)]
    keras = None
    if any(m["fichero"].endswith((".keras", ".h5")) for m in indice):
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        from tensorflow import keras as _k
        keras = _k
    lim, out = {}, []
    for m in sorted(indice, key=lambda z: (z["tarea"], ORDEN.get(z["modelo"], 99))):
        p = os.path.join(mdir, m["fichero"])
        feats = json.load(open(os.path.join(mdir, m["features"])))
        if m["tarea"] not in lim:
            lim[m["tarea"]] = limites(datos, m["tarea"], feats)
        es_red = p.endswith((".keras", ".h5"))
        obj = keras.models.load_model(p, compile=False) if es_red else pickle.load(open(p, "rb"))
        out.append({**m, "obj": obj, "es_red": es_red, "feats": feats, "lim": lim[m["tarea"]],
                    "tam_KB": os.path.getsize(p) / 1024,
                    "scaler_obj": pickle.load(open(os.path.join(mdir, m["scaler"]), "rb"))})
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
    fig.savefig(fichero, dpi=150)
    plt.close(fig)


def por_filas(x, m, te, carpeta):
    """Metricas por fila sobre test_<tarea>.csv (como paso4)."""
    t, nom, clases = m["tarea"], m["modelo"], m["clases"]
    i_ben = clases.index("benigno")
    p = predice(m, te)
    if t == "bin":
        y = te["label_bin"].astype(int).to_numpy()
    else:
        y = te["clase"].map({c: i for i, c in enumerate(clases)}).fillna(-1).astype(int).to_numpy()
    es_ata = (te["clase"] != "benigno").to_numpy()
    pred_ata = p != i_ben
    presentes = sorted(set(y) - {-1})
    pre, rec, f1 = prf(y, p, t, presentes)
    g = {"X": x, "tarea": t, "modelo": nom, "filas": len(te), "acc": accuracy_score(y, p),
         "acc_bal": balanced_accuracy_score(y, p), "precision": pre, "recall": rec, "f1": f1,
         "f1_macro": f1_score(y, p, labels=presentes, average="macro", zero_division=0),
         "deteccion": float(pred_ata[es_ata].mean()), "fpr": float(pred_ata[~es_ata].mean())}
    etq = []
    for lab, gg in te.groupby("Label"):
        idx = gg.index.to_numpy()
        f = {"X": x, "tarea": t, "modelo": nom, "Label": lab, "clase": gg["clase"].iloc[0], "filas": len(idx),
             "como_ataque": float(pred_ata[idx].mean())}
        if t == "multi":
            f["clase_correcta"] = float((p[idx] == y[idx]).mean())
            vc = pd.Series(np.array(clases)[p[idx]]).value_counts(normalize=True)
            f["va_sobre_todo_a"] = f"{vc.index[0]} ({vc.iloc[0]:.0%})"
        etq.append(f)
    dibuja_cm(y, p, clases, presentes, f"{nom} {t} X{x:g} (test, dia 1)",
              os.path.join(carpeta, f"cm_test_{nom}_{t}.png"))
    return g, etq


def simula(x, m, c, ini, horas, clase_de, rs_med, rs_max):
    """Controlador sondeo a sondeo sobre las filas del dia 1: mitigacion por arranque y bloqueos de reglas buenas."""
    t, nom, clases = m["tarea"], m["modelo"], m["clases"]
    i_ben = clases.index("benigno")
    t0 = time.perf_counter()
    p = predice(m, c)
    us_fila = (time.perf_counter() - t0) / len(c) * 1e6
    c = c.assign(pred_ata=(p != i_ben), pred_clase=np.array(clases)[p])
    # ---- ataque: K primeros sondeos de cada arranque ----
    a = c[~c["Label"].isin(NO_ATAQUE) & c["sondeo_ataque"].between(1, K)]
    det = []
    for (rid, lab), g in a.groupby(["regla_id", "Label"], sort=False):
        g = g.sort_values("sondeo_ataque")
        hit = g[g["pred_ata"]]
        t0 = max(ini.get(lab, -np.inf), float(g["t_instalada_utc"].iloc[0]))
        if len(hit):
            h = hit.iloc[0]
            det.append({"Label": lab, "arranque": g["arranque"].iloc[0], "sondeo": int(h["sondeo_ataque"]),
                        "seg": float(h["t_utc"]) - t0, "clase_ok": h["pred_clase"] == clase_de.get(lab)})
        else:
            det.append({"Label": lab, "arranque": g["arranque"].iloc[0], "sondeo": np.nan, "seg": np.nan,
                        "clase_ok": False})
    d = pd.DataFrame(det)
    por_ata = []
    for (lab, arr), g in d.groupby(["Label", "arranque"]):
        f = {"X": x, "tarea": t, "modelo": nom, "Label": lab, "arranque": arr, "arranques": len(g)}
        for k in range(1, K + 1):
            f[f"pct_k{k}"] = float((g["sondeo"] <= k).mean())
        f["sondeo_mediano"] = float(g["sondeo"].median())
        f["seg_mediano"] = float(g["seg"].median())
        if t == "multi":
            f["clase_ok"] = float(g["clase_ok"].mean())
        por_ata.append(f)
    # ---- benigno: reglas reales BENIGN de cualquier edad ----
    b = c[(c["Label"] == "BENIGN") & (c["arranque"] == "real")]
    bloq = b.loc[b["pred_ata"], "regla_id"].nunique()
    sim = d[d["arranque"] == "simulado"]
    rea = d[d["arranque"] == "real"]
    res = {"X": x, "tarea": t, "modelo": nom, "arranques_sim": len(sim)}
    for k in range(1, K + 1):
        res[f"sim_k{k}"] = float((sim["sondeo"] <= k).mean()) if len(sim) else np.nan
    peor = sim.groupby("Label")["sondeo"].apply(lambda s: (s <= K).mean()) if len(sim) else pd.Series(dtype=float)
    res["sim_peor_kK"] = float(peor.min()) if len(peor) else np.nan
    res["sim_peor_ataque"] = peor.idxmin() if len(peor) else ""
    res["sim_seg_mediano"] = float(sim["seg"].median()) if len(sim) else np.nan
    res["reales_mitigados"] = int((rea["sondeo"] <= K).sum())
    res["reales"] = len(rea)
    res["reales_sondeo"] = " ".join(f"{r.Label}:{'-' if np.isnan(r.sondeo) else int(r.sondeo)}"
                                    for r in rea.itertuples())
    if t == "multi":
        res["clase_ok_sim"] = float(sim["clase_ok"].mean()) if len(sim) else np.nan
    res["fpr_sondeo"] = float(b["pred_ata"].mean()) if len(b) else np.nan
    res["reglas_benignas"] = int(b["regla_id"].nunique())
    res["reglas_bloqueadas"] = int(bloq)
    res["bloqueos_por_hora"] = bloq / horas if horas else np.nan
    # ---- tiempo: clasificar todas las reglas vivas de un sondeo ----
    res["us_fila"] = us_fila
    res["reglas_sondeo_med"], res["reglas_sondeo_max"] = rs_med, rs_max
    res["ms_sondeo_med"], _ = tiempo_lote(m, c, rs_med)
    res["ms_sondeo_max"], res["ms_sondeo_max_p99"] = tiempo_lote(m, c, rs_max)
    res["tam_KB"] = m["tam_KB"]
    return res, por_ata


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "pasoB3.txt"), "w", encoding="utf-8")
    log(f"pasoB3_evalua_mitigacion.py v1.5 METODO='{METODO}'  ({time.strftime('%Y-%m-%d %H:%M')})  XS={XS}  TAREAS={TAREAS}  "
        f"MODELOS={MODELOS or 'todos'}  K={K}")
    v = pd.read_csv(VENTANAS, dtype={"dia": str})
    ini = {r.ataque: float(r.t_ini_utc) for r in v[v["dia"] == DIA_TEST].itertuples()}
    filas_g, filas_e, mit_res, mit_ata = [], [], [], []
    for x in XS:
        nx = f"X{x:g}"
        datos, mdir = os.path.join(DATOS, nx), os.path.join(MODELOS_DIR, nx)
        cont = os.path.join(datos, f"contadores_{DIA_TEST}.csv")
        if not os.path.exists(os.path.join(mdir, "indice_modelos.json")) or not os.path.exists(cont):
            log(f"\n!! {nx}: faltan modelos ({mdir}) o datos ({cont}); se salta")
            continue
        carpeta = os.path.join(SALIDA, nx)
        os.makedirs(carpeta, exist_ok=True)
        modelos = carga_modelos(datos, mdir)
        if not modelos:
            log(f"\n!! {nx}: ningun modelo de {MODELOS} para {TAREAS}; se salta")
            continue
        tests = {t: pd.read_csv(f"{datos}/test_{t}.csv", low_memory=False) for t in TAREAS}
        feats = sorted({f for m in modelos for f in m["feats"]})
        c = pd.read_csv(cont, usecols=["t_utc", "arranque", "regla_id", "sondeo_ataque", "t_instalada_utc", "Label"]
                        + feats, dtype={"Label": str, "arranque": str}, low_memory=False)
        c["Label"] = c["Label"].fillna("")
        horas = (c["t_utc"].max() - c["t_utc"].min()) / 3600
        vivas = c.loc[c["arranque"] == "real"].groupby("t_utc").size()      # reglas reales en cada sondeo
        rs_med, rs_max = int(round(vivas.median())), int(vivas.max())
        c = c[~c["Label"].isin(["AMBIGUO", ""])].reset_index(drop=True)
        clase_de = dict(zip(tests["multi"]["Label"], tests["multi"]["clase"])) if "multi" in tests else {}
        log(f"\n######## {nx}: {len(modelos)} modelos; contadores del dia 1: {len(c):,} filas sin AMBIGUO, "
            f"{horas:.2f} h de captura; reglas vivas por sondeo: mediana {rs_med}, maximo {rs_max} ########")
        for m in modelos:
            g, e = por_filas(x, m, tests[m["tarea"]], carpeta)
            filas_g.append(g)
            filas_e += e
            r, pa = simula(x, m, c, ini, horas, clase_de, rs_med, rs_max)
            mit_res.append(r)
            mit_ata += pa
            log(f"    {m['tarea']:5s} {m['modelo']:5s}: filas F1m={g['f1_macro']:.4f} FPR={g['fpr']:.4f} | "
                f"mitigados en <=1/<={K} sondeos {r['sim_k1']:.1%}/{r[f'sim_k{K}']:.1%} (peor {r['sim_peor_ataque']} "
                f"{r['sim_peor_kK']:.1%}), reales {r['reales_mitigados']}/{r['reales']} [{r['reales_sondeo']}], "
                f"reglas buenas bloqueadas {r['reglas_bloqueadas']} ({r['bloqueos_por_hora']:.1f}/h) | "
                f"sondeo de {rs_max} reglas {r['ms_sondeo_max']:.2f} ms")
    if not mit_res:
        raise SystemExit("ERROR: ningun X con datos y modelos")
    G, E, R, A = (pd.DataFrame(z) for z in (filas_g, filas_e, mit_res, mit_ata))
    G.to_csv(os.path.join(SALIDA, "filas_test.csv"), index=False)
    E.to_csv(os.path.join(SALIDA, "filas_por_etiqueta.csv"), index=False)
    R.to_csv(os.path.join(SALIDA, "mitigacion_resumen.csv"), index=False)
    A.to_csv(os.path.join(SALIDA, "mitigacion_por_ataque.csv"), index=False)

    pct = lambda s: s.map(lambda z: "" if pd.isna(z) else f"{100 * z:.1f}")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 80):
        for (t, nom), r in R.groupby(["tarea", "modelo"], sort=False):
            r = r.assign(X=r["X"].map(lambda z: f"X{z:g}")).set_index("X")
            tab = pd.DataFrame({f"<={k}": pct(r[f"sim_k{k}"]) for k in range(1, K + 1)})
            tab[f"peor <={K}"] = r["sim_peor_ataque"] + " " + pct(r["sim_peor_kK"])
            tab["seg med"] = r["sim_seg_mediano"].map(lambda z: f"{z:.1f}")
            tab["reales"] = r["reales_mitigados"].astype(str) + "/" + r["reales"].astype(str)
            if t == "multi":
                tab["clase ok"] = pct(r["clase_ok_sim"])
            tab["FPR sondeo"] = r["fpr_sondeo"].map(lambda z: f"{100 * z:.3f}")
            tab["bloq/h"] = r["bloqueos_por_hora"].map(lambda z: f"{z:.1f}")
            tab["bloq/reglas"] = r["reglas_bloqueadas"].astype(str) + "/" + r["reglas_benignas"].astype(str)
            log(f"\n================ {t} | {nom}: % de arranques simulados mitigados en <= k sondeos (dia 1) ================")
            log(tab.to_string())
            log("  reales (sondeo en que se mitiga, '-' = no en K): "
                + " | ".join(f"X{z.X:g} {z.reales_sondeo}" for z in R[(R["tarea"] == t) & (R["modelo"] == nom)].itertuples()))
        log(f"\n================ Tiempo de clasificacion por sondeo (todas las reglas vivas), CPU: {cpu()} ================")
        log("  ms por sondeo con la mediana y el maximo de reglas vivas del dia 1, en un hilo, preparacion incluida "
            f"(mediana de {REPS}; p99 del sondeo maximo); us/fila: todo el dia de golpe con todos los nucleos")
        T = R[["X", "tarea", "modelo", "reglas_sondeo_med", "ms_sondeo_med", "reglas_sondeo_max", "ms_sondeo_max",
               "ms_sondeo_max_p99", "us_fila", "tam_KB"]].copy()
        T["X"] = T["X"].map(lambda z: f"X{z:g}")
        log(T.to_string(index=False, float_format="{:.3f}".format))
        for x in R["X"].unique():
            nx = f"X{x:g}"
            for t in TAREAS:
                gx = G[(G["X"] == x) & (G["tarea"] == t)].merge(
                    R[(R["X"] == x) & (R["tarea"] == t)][["modelo", "ms_sondeo_max"]], on="modelo", how="left")
                titulo = (f"Performance of the proposed models (OpenFlow counters, $X = {x:g}$~s) on the test day, "
                          + ("binary classification." if t == "bin" else "multi-class classification."))
                tab = tabla_paper(gx, t, os.path.join(SALIDA, f"tabla_paper_{t}_{nx}.tex"), titulo,
                                  f"tab:openflow_{t}_{nx}", "ms_sondeo_max")
                if tab:
                    log(f"\n================ {nx} {t}: TABLA DEL PAPER por filas (test dia 1; Time = ms por el "
                        f"sondeo mas cargado) -> tabla_paper_{t}_{nx}.tex ================")
                    log(tab)
        log("\n================ Por filas (como paso4), test dia 1 ================")
        log(G.assign(X=G["X"].map(lambda z: f"X{z:g}")).to_string(index=False, float_format="{:.4f}".format))
        log(f"\n--- % de arranques de cada ataque mitigados en <= {K} sondeos (simulados | reales) ---")
        A2 = A.assign(X=A["X"].map(lambda z: f"X{z:g}"))
        for (t, nom), g in A2.groupby(["tarea", "modelo"], sort=False):
            pv = g.pivot_table(index="Label", columns=["arranque", "X"], values=f"pct_k{K}", sort=False)
            log(f"\n{t} | {nom}:")
            log(pv.map(lambda z: "" if pd.isna(z) else f"{100 * z:.0f}").to_string())
    log(f"\n[+] Resultados en {SALIDA}/")
    _LOG.close()


if __name__ == "__main__":
    main()
