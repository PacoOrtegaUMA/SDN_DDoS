#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# =============================================================
# diagnostico_syn.py
# v1.1  (2026-12-22)
#
# Diagnostico de por que los modelos entrenados con ataques lentos (pasoB2 con
# VARIANTE = "_dil") dejan de ver el ATAQUE (Syn) del dia 1 a su tasa real en
# algunos X, cuando los normales lo ven. Para cada X: (1) mediana de las 12
# variables en el sondeo SONDEO del ataque: dia 2 a tasa real, dia 2 diluido
# (los que entran en train_dil: MIN_PAQ_DIL y FRAC_ATAQUE), dia 1 a tasa real,
# dia 1 diluido, y reglas buenas TCP de los dos dias (de train_multi y
# test_multi), con cuantas filas hay de cada cosa; (2) importancia de cada
# variable en cada modelo (los de MODELOS que la tengan, como RF); (3) que
# predice cada modelo para las filas del dia 1 a tasa real; y (4) lo mismo
# cambiando solo su vuelta para que su Down/Up sea la mediana del dia 2: una
# vez cambiando solo la columna Down/Up Ratio y otra escalando los paquetes y
# bytes de vuelta y recalculando las variables que dependen de ellos. Si con
# la vuelta del dia 2 el modelo vuelve a detectarlo, lo que falla es la
# diferencia de Down/Up entre los dos dias de CIC, no la tasa. No cambia nada:
# solo lee y escribe el informe.
#
# Lee:     dataset_openflow/X<x>/contadores_<dia>.csv, diluidos_<dia>.csv, train_multi.csv,
#          test_multi.csv; modelos_openflow/X<x>/ y modelos_openflow_dil/X<x>/;
#          pasoB3_evalua_mitigacion.py (en la misma carpeta que este script)
# Escribe: SALIDA/diagnostico_syn.txt
# Uso:     python3 diagnostico_syn.py   (despues de pasoB1, pasoB2 normal y pasoB2 con "_dil")
# =============================================================

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"     # portatil: una sola GPU ("2" en el servidor)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import re
import time
import importlib.util
import numpy as np
import pandas as pd

# ------------------------- CONFIGURACION -------------------------
AQUI        = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()   # carpeta de este script
BASE        = AQUI                                    # carpeta de este script
DATOS       = f"{BASE}/dataset_openflow"
CONJUNTOS_MODELOS = {"": f"{BASE}/modelos_openflow",            # sufijo del nombre -> carpeta de modelos
                     "_dil": f"{BASE}/modelos_openflow_dil"}
SALIDA      = f"{BASE}/resultados_openflow"
DIA_TRAIN, DIA_TEST = "01_12", "03_11"
XS          = [0.5, 1, 1.5, 2, 3, 5]
TAREAS      = ["bin", "multi"]
MODELOS     = ["rf"]
ATAQUE      = "Syn"
SONDEO      = 1             # sondeo del ataque que se mira (el 1: el que importa para mitigar ya)
MIN_PAQ_DIL = 3             # como en pasoB1: diluidos del dia 2 que entran en train_dil
FRAC_ATAQUE = 0.5
TROZO       = 2_000_000     # filas por trozo al leer contadores (los de X0.5 son grandes)
# -----------------------------------------------------------------

FEATS = ["ip_proto", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
         "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s", "Flow Packets/s",
         "Fwd Packets/s", "Bwd Packets/s", "Average Packet Size", "Down/Up Ratio"]
DUR_MIN_S = 0.001           # como en pasoB1
_LOG = None


def log(txt=""):
    print(txt, flush=True)
    _LOG.write(txt + "\n")
    _LOG.flush()


def norm(lab):
    t = re.sub(r"[^a-z0-9]", "", str(lab).lower())
    return t[5:] if t.startswith("drdos") else t


def carga_b3():
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd(),
                        "pasoB3_evalua_mitigacion.py")
    if not os.path.exists(ruta):
        raise SystemExit(f"ERROR: no encuentro {ruta} (ponlo en la misma carpeta que este script)")
    spec = importlib.util.spec_from_file_location("pasoB3", ruta)
    b3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b3)
    b3.TAREAS, b3.MODELOS = TAREAS, MODELOS
    return b3


def filas_ataque(ruta):
    """Filas del ATAQUE en su sondeo SONDEO, leyendo por trozos."""
    cols = ["Label", "sondeo_ataque", "paq_atacante", "frac_atacante"] + FEATS
    hay = set(pd.read_csv(ruta, nrows=0).columns)
    usa = [c for c in cols + ["fraccion"] if c in hay]
    out = []
    for t in pd.read_csv(ruta, usecols=usa, chunksize=TROZO, dtype={"Label": str}, low_memory=False):
        t = t[(t["sondeo_ataque"] == SONDEO) & (t["Label"].map(norm) == norm(ATAQUE))]
        if len(t):
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=usa)


def vuelta_del_dia2(df, du, modo):
    """Copia de df con Down/Up = du; modo 'columna' solo cambia esa columna, 'vuelta' escala la vuelta."""
    z = df.copy()
    if modo == "columna":
        z["Down/Up Ratio"] = du
        return z
    fp, bp = z["Total Fwd Packets"].astype(float), z["Total Backward Packets"].astype(float)
    fb, bb = z["Total Length of Fwd Packets"].astype(float), z["Total Length of Bwd Packets"].astype(float)
    dd = z["Flow Duration"].astype(float).clip(lower=DUR_MIN_S)
    bp2 = du * fp.clip(lower=1)
    bb2 = np.where(bp > 0, bb * bp2 / bp.where(bp > 0, 1), bb)
    bp2 = np.where(bp > 0, bp2, bp)                     # sin vuelta no se puede escalar: se deja
    tot = fp + bp2
    z["Total Backward Packets"], z["Total Length of Bwd Packets"] = bp2, bb2
    z["Bwd Packets/s"] = bp2 / dd
    z["Flow Packets/s"] = tot / dd
    z["Flow Bytes/s"] = (fb + bb2) / dd
    z["Average Packet Size"] = np.where(tot > 0, (fb + bb2) / np.where(tot > 0, tot, 1), 0)
    z["Down/Up Ratio"] = bp2 / fp.clip(lower=1)
    return z


def fmt(v):
    if pd.isna(v):
        return "-"
    if isinstance(v, (int, np.integer)) or (abs(v) >= 1000):
        return f"{v:,.0f}"
    return f"{v:.3g}"


def nombre(m):
    return f"{m['modelo']}{m['suf']}_{m['tarea']}"


def main():
    global _LOG
    os.makedirs(SALIDA, exist_ok=True)
    _LOG = open(os.path.join(SALIDA, "diagnostico_syn.txt"), "w", encoding="utf-8")
    log(f"diagnostico_syn.py v1.1  ({time.strftime('%Y-%m-%d %H:%M')})  ATAQUE={ATAQUE}  SONDEO={SONDEO}  "
        f"XS={XS}  MODELOS={MODELOS}  TAREAS={TAREAS}")
    b3 = carga_b3()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for x in XS:
        nx = f"X{x:g}"
        datos = os.path.join(DATOS, nx)
        f_c2, f_c1 = os.path.join(datos, f"contadores_{DIA_TRAIN}.csv"), os.path.join(datos, f"contadores_{DIA_TEST}.csv")
        if not all(os.path.exists(f) for f in (f_c2, f_c1)):
            log(f"\n!! {nx}: faltan contadores; se salta")
            continue
        log(f"\n################################ {nx} ################################")
        # ---- (1) como es el ataque en cada dia ----
        grupos = {}
        grupos["d2 real"] = filas_ataque(f_c2)
        f_d2 = os.path.join(datos, f"diluidos_{DIA_TRAIN}.csv")
        if os.path.exists(f_d2):
            d2 = filas_ataque(f_d2)
            d2 = d2[(d2["paq_atacante"] >= MIN_PAQ_DIL) & (d2["frac_atacante"] >= FRAC_ATAQUE)]
            for f, g in sorted(d2.groupby("fraccion"), key=lambda z: -z[0]):
                grupos[f"d2 {f:g}"] = g
        grupos["d1 real"] = filas_ataque(f_c1)
        f_d1 = os.path.join(datos, f"diluidos_{DIA_TEST}.csv")
        if os.path.exists(f_d1):
            for f, g in sorted(filas_ataque(f_d1).groupby("fraccion"), key=lambda z: -z[0]):
                if f < 1:
                    grupos[f"d1 {f:g}"] = g
        for etq, f in (("d2 buenas TCP", "train_multi.csv"), ("d1 buenas TCP", "test_multi.csv")):
            ruta = os.path.join(datos, f)
            if os.path.exists(ruta):
                b = pd.read_csv(ruta, usecols=["clase"] + FEATS)
                grupos[etq] = b[(b["clase"] == "benigno") & (b["ip_proto"] == 6)]
        tab = pd.DataFrame({k: list(g[FEATS].apply(pd.to_numeric, errors="coerce").median()) + [len(g)]
                            for k, g in grupos.items()}, index=FEATS + ["filas"])
        log(f"\n  (1) Mediana de cada variable en el sondeo {SONDEO} de {ATAQUE} (d2 = dia 2, train; d1 = dia 1, test; "
            f"real = tasa real, 0.3... = fraccion diluida; d2 diluidos = los que entran en train_dil)")
        log("\n".join("    " + l for l in tab.map(fmt).to_string().splitlines()))
        # ---- modelos ----
        modelos = []
        for suf, base_m in CONJUNTOS_MODELOS.items():
            mdir = os.path.join(base_m, nx)
            if not os.path.exists(os.path.join(mdir, "indice_modelos.json")):
                log(f"   !! {nx}: no hay modelos en {mdir}")
                continue
            for m in b3.carga_modelos(datos, mdir):
                m["suf"] = suf
                modelos.append(m)
        if not modelos:
            continue
        # ---- (2) importancia de las variables ----
        imp = {}
        for m in modelos:
            fi = getattr(m["obj"], "feature_importances_", None)
            if fi is not None:
                imp[nombre(m)] = pd.Series(100 * np.asarray(fi), index=m["feats"])
        if imp:
            ti = pd.DataFrame(imp).reindex(FEATS)
            log("\n  (2) Importancia de cada variable (%) en cada modelo")
            log("\n".join("    " + l for l in ti.map(lambda v: "-" if pd.isna(v) else f"{v:.1f}").to_string().splitlines()))
        # ---- (3) y (4) que predicen para el dia 1 a tasa real, tal cual y con la vuelta del dia 2 ----
        d1 = grupos["d1 real"]
        if not len(d1) or not len(grupos["d2 real"]):
            log(f"\n  !! {nx}: no hay filas de {ATAQUE} a tasa real en los dos dias; no hay (3) ni (4)")
            continue
        du2 = float(grupos["d2 real"]["Down/Up Ratio"].median())
        du1 = float(d1["Down/Up Ratio"].median())
        variantes = {"tal cual": d1, f"Down/Up={du2:.3g} (columna)": vuelta_del_dia2(d1, du2, "columna"),
                     f"Down/Up={du2:.3g} (toda la vuelta)": vuelta_del_dia2(d1, du2, "vuelta")}
        lin, clases_txt = [], []
        for m in modelos:
            clases = list(m["clases"])
            ib = clases.index("benigno")
            fila = {"modelo": nombre(m)}
            for etq, df in variantes.items():
                p = np.asarray(b3.predice(m, df)).astype(int)
                fila[etq] = 100 * (p != ib).mean()
                if etq == "tal cual" and m["tarea"] == "multi":
                    vc = pd.Series([clases[i] for i in p]).value_counts(normalize=True).head(3)
                    clases_txt.append(f"    {nombre(m)}: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in vc.items()))
            lin.append(fila)
        log(f"\n  (3)-(4) % de las {len(d1):,} filas de {ATAQUE} del dia 1 (tasa real, sondeo {SONDEO}) que cada modelo "
            f"da como ataque; Down/Up mediano: dia 1 {du1:.3g}, dia 2 {du2:.3g}")
        t = pd.DataFrame(lin).set_index("modelo")
        log("\n".join("    " + l for l in t.map(lambda v: f"{v:.1f}").to_string().splitlines()))
        if clases_txt:
            log("\n    Clase que da la multiclase a esas filas, tal cual:")
            log("\n".join(clases_txt))
    log(f"\n[+] Informe en {os.path.join(SALIDA, 'diagnostico_syn.txt')}")
    _LOG.close()


if __name__ == "__main__":
    main()
