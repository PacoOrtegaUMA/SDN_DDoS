#!/usr/bin/env python3
"""
PreProcesarDatos.py

- Lee todos los CSV de 01-12.
- Construye un dataset balanceado con hasta 25k por clase.
- Genera:
  * balanced_25k_per_class_full.csv      (todas las columnas)
  * balanced_25k_per_class_12.csv        (12 columnas seleccionadas)
  * balanced_25k_processed_full.csv      (full procesado + Labelenc)
  * balanced_25k_processed_12.csv        (12 procesado + Labelenc)
- Mantiene EXACTAMENTE el mismo orden de filas en los cuatro CSV.
"""

import os
import glob
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sklearn.preprocessing import LabelEncoder

# ========= PARÁMETROS A EDITAR =========
FOLDER_PATH = "/home/fozamorano/SDN/CICDDoS2019_CSV/01-12"

MAX_PER_CLASS = 25000  # máximo 25k por clase

OUT_FULL   = "/home/fozamorano/SDN/CICDDoS2019_CSV/balanced_25k_per_class_full.csv"
OUT_12     = "/home/fozamorano/SDN/CICDDoS2019_CSV/balanced_25k_per_class_12.csv"
OUT_PROCESSED_FULL = "/home/fozamorano/SDN/CICDDoS2019_CSV/balanced_25k_processed_full.csv"
OUT_PROCESSED_12   = "/home/fozamorano/SDN/CICDDoS2019_CSV/balanced_25k_processed_12.csv"

# 12 atributos que usas en el notebook (ojo con Down/Up Ratio vs DownUp Ratio)
FEATURE_COLS_12 = [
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
LABEL_COL = "Label"
# ======================================

def valid_labels(chunk: pd.DataFrame, label_col: str = LABEL_COL) -> pd.DataFrame:
    """Quita filas con Label NaN o vacías."""
    chunk = chunk[chunk[label_col].notna()]
    labels = chunk[label_col].astype(str).str.strip()
    return chunk[labels.ne("")]

def build_balanced_dataset(folder_path: str,
                           max_per_class: int = MAX_PER_CLASS,
                           chunksize: int = 200000) -> pd.DataFrame:
    """Lee todos los CSV de folder_path y devuelve un DF balanceado
    con hasta max_per_class muestras por clase, barajado."""
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    if not csv_files:
        raise RuntimeError(f"No hay CSV en {folder_path}")

    parts = []
    total_rows = 0

    for f in csv_files:
        print(f"Leyendo {f} ...")
        chunk_idx = 0
        for chunk in pd.read_csv(f, chunksize=chunksize, low_memory=False):
            chunk_idx += 1
            chunk.columns = chunk.columns.str.strip()
            if LABEL_COL not in chunk.columns:
                continue
            chunk = valid_labels(chunk, LABEL_COL)
            if not len(chunk):
                continue

            parts.append(chunk)
            total_rows += len(chunk)

            if chunk_idx % 10 == 0:
                print(f"  {os.path.basename(f)}: {chunk_idx} chunks, "
                      f"{total_rows} filas acumuladas...")

    df_all = pd.concat(parts, ignore_index=True)
    print("Total filas leídas con Label válido:", len(df_all))

    # Conteo por clase
    counts = df_all[LABEL_COL].value_counts()
    print("Conteo original por etiqueta:")
    print(counts)

    # Para cada clase, muestrear hasta max_per_class
    balanced_parts = []
    for label, count in counts.items():
        use_n = min(max_per_class, count)
        print(f"Clase {label}: {count} disponibles, usando {use_n}.")
        df_label = df_all[df_all[LABEL_COL] == label]
        sample_label = resample(
            df_label,
            replace=False,
            n_samples=use_n,
            random_state=42
        )
        balanced_parts.append(sample_label)

    final = pd.concat(balanced_parts, ignore_index=True)
    # Barajar y resetear índices UNA sola vez
    final = final.sample(frac=1, random_state=42).reset_index(drop=True)
    print("Tamaño final del dataset balanceado:", final.shape)

    return final

def preprocess_numeric(df: pd.DataFrame,
                       numeric_cols: list,
                       label_col: str = LABEL_COL) -> pd.DataFrame:
    """Limpia infinitos, fuerza numéricos en numeric_cols
    y añade Labelenc multiclase."""
    df_proc = df.copy()

    # Infinitos a 0 en columnas de tasa
    for col in ["Flow Bytes/s", "Flow Packets/s"]:
        if col in df_proc.columns:
            df_proc[col] = df_proc[col].replace([np.inf, -np.inf], 0)

    # Forzar numérico en numeric_cols
    for col in numeric_cols:
        if col in df_proc.columns:
            df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce").fillna(0)

    # Codificar Label
    le = LabelEncoder()
    df_proc["Labelenc"] = le.fit_transform(
        df_proc[label_col].astype(str).str.strip()
    )
    print("Mapping de clases a códigos:")
    for cls, code in zip(le.classes_, le.transform(le.classes_)):
        print(f"  {cls}: {code}")

    return df_proc

def main():
    # 1) Construir dataset balanceado por clase (full, con todas las columnas)
    df_full = build_balanced_dataset(FOLDER_PATH, MAX_PER_CLASS)

    # 2) Guardar versión FULL (todas las columnas originales)
    df_full.to_csv(OUT_FULL, index=False)
    print(f"FULL guardado en {OUT_FULL} con shape {df_full.shape}")

    # 3) Construir versión REDUCIDA de 12 columnas + Label
    #    usando EXACTAMENTE el mismo df_full (mismo orden)
    cols_12 = [c for c in FEATURE_COLS_12 if c in df_full.columns] + [LABEL_COL]
    missing = set(FEATURE_COLS_12) - set(df_full.columns)
    if missing:
        print("OJO: Faltan columnas en el full:", missing)

    df_12 = df_full[cols_12].copy()
    df_12.to_csv(OUT_12, index=False)
    print(f"REDUCED (12) guardado en {OUT_12} con shape {df_12.shape}")

    # 4) Preprocesar (numéricos + Labelenc) para FULL y 12, manteniendo orden

    # FULL: usar todas las columnas numéricas salvo Label
    numeric_full = [
        c for c in df_full.columns
        if c != LABEL_COL and pd.api.types.is_numeric_dtype(df_full[c])
    ]
    df_proc_full = preprocess_numeric(df_full, numeric_full, LABEL_COL)
    df_proc_full.to_csv(OUT_PROCESSED_FULL, index=False)
    print(f"FULL procesado guardado en {OUT_PROCESSED_FULL} "
          f"con shape {df_proc_full.shape}")

    # 12: usar sólo las 12 columnas
    numeric_12 = [c for c in FEATURE_COLS_12 if c in df_12.columns]
    df_proc_12 = preprocess_numeric(df_12, numeric_12, LABEL_COL)
    df_proc_12.to_csv(OUT_PROCESSED_12, index=False)
    print(f"12 procesado guardado en {OUT_PROCESSED_12} "
          f"con shape {df_proc_12.shape}")

if __name__ == "__main__":
    main()