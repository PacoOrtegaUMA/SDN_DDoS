#!/usr/bin/env python3
"""
plot_from_logs.py

Lee:
  - summary_<suffix>.csv  (métricas y tiempos)
  - confmat_<Model>_<suffix>.csv (matrices normalizadas)
y dibuja:
  - gráfico de tiempos por muestra (ms)
  - matrices de confusión normalizadas
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR  = "/home/paco/Proyectos/SDN"
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
LOGS_DIR  = os.path.join(BASE_DIR, "logs")
os.makedirs(PLOTS_DIR, exist_ok=True)

def load_metrics_from_csv(suffix):
    csv_path = os.path.join(LOGS_DIR, f"summary_{suffix}.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"No existe {csv_path}")
    df = pd.read_csv(csv_path, index_col="Model")
    return df

def load_confusions_from_csv(suffix):
    """
    Devuelve dict {Model: {'cm': np.array}} leyendo confmat_<Model>_<suffix>.csv
    """
    confs = {}
    model_names = ["RF","KNN","SVM","DNN","GRU","CNN"]
    for name in model_names:
        csv_path = os.path.join(LOGS_DIR, f"confmat_{name}_{suffix}.csv")
        if os.path.isfile(csv_path):
            cm_df = pd.read_csv(csv_path, index_col=0)
            confs[name] = {
                "cm": cm_df.values,
                "index": cm_df.index.tolist(),   # nombres filas/cols
            }
    if not confs:
        print("No hay CSV de confusión para este sufijo.")
    return confs

def plot_times(df_metrics, methods=None, suffix="", n_test=None):
    if methods is not None:
        available = [m for m in methods if m in df_metrics.index]
        missing   = [m for m in methods if m not in df_metrics.index]
        if missing:
            print("Aviso, no están en df y se omiten en el plot:", missing)
        if not available:
            print("No hay modelos disponibles para dibujar tiempos.")
            return
        df = df_metrics.loc[available]
    else:
        df = df_metrics.copy()

    methods = df.index.tolist()
    times_total = df["time_s"].astype(float).values  # en segundos

    if n_test is None or n_test == 0:
        times = times_total
        ylabel = "Inference Time (ms)"
    else:
        times_sec = times_total / n_test
        times = times_sec * 1000.0
        ylabel = "Time per sample (ms)"

  
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.bar(methods, times, color=plt.cm.Blues(0.6))

    ax.set_ylabel(ylabel, fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=10)
    ax.tick_params(axis="y", labelsize=10)

    ymax = times.max() * 1.10
    ymax=0.25
    ax.set_ylim(0, ymax)

    for bar, v in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + ymax * 0.02,
            f"{v:.5f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    pdf_path = os.path.join(PLOTS_DIR, f"Times_{suffix}.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.show()

def plot_all_confusions_from_csv(confs, mode, suffix):
    # En los CSV ya guardaste la matriz normalizada con índices = etiquetas.
    # Recuperamos esas etiquetas en el mismo orden:
    for name, info in confs.items():
        cm = info["cm"]
        class_labels = info["index"]  # ['BENIGN','DNS',...]
        if "bin" in suffix:
            fig, ax = plt.subplots(figsize=(3.5, 2.5))
        else:
            fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        cbar = plt.colorbar(im, ax=ax)
        cbar.ax.tick_params(labelsize=9)

        ax.set_xticks(np.arange(len(class_labels)))
        ax.set_yticks(np.arange(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=10)
        ax.set_yticklabels(class_labels, fontsize=10)

        # Texto como .xyz
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                text = f"{val:.3f}"[1:]
                color = "white" if val > 0.6 else "black"
                ax.text(j, i, text, ha="center", va="center",fontsize=10, color=color)

        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Real",      fontsize=10)
        #ax.set_title(f"Confusion Matrix – {name.upper()} ({suffix})", fontsize=11)
        plt.tight_layout()

        pdf_path = os.path.join(PLOTS_DIR, f"confmat_{name}_{suffix}.pdf")
        plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
        plt.show()

def main_from_logs(mode, size, n_test=None):
    """
    mode: 'bin' o 'mul'
    size: 'full' o '12'
    """
    if mode == "bin":
        suffix = "full_bin" if size == "full" else "12_bin"
    else:
        suffix = "full_mul" if size == "full" else "12_mul"

    print(f"Usando suffix={suffix}")

    df_metrics = load_metrics_from_csv(suffix)
    plot_times(df_metrics, methods=["GRU","DNN","CNN","SVM","RF","KNN"],
               suffix=suffix, n_test=n_test)

    confs = load_confusions_from_csv(suffix)
    if confs:
        plot_all_confusions_from_csv(confs, mode, suffix)

if __name__ == "__main__":
    # ejemplo: multiclase full
    mode = "bin"   # 'bin' o 'mul'
    size = "12"    # 'full' o '12'
    main_from_logs(mode, size, n_test=81031)