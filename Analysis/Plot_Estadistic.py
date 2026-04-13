import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
def generar_grafica_cpu_pdf(csv_path, output_folder='plots'):
    """
    Lee un archivo CSV con estadísticas de red y genera una gráfica 
    de uso de CPU por arquitectura Tree guardándola en PDF.
    """
    # 1. Cargar datos del CSV
    if not os.path.exists(csv_path):
        print(f"Error: El archivo '{csv_path}' no existe.")
        return

    df = pd.read_csv(csv_path)
    
    # 2. Asegurar que la carpeta existe
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 3. Configurar dimensiones del gráfico (6x3)
    plt.figure(figsize=(6, 3))

    # 4. Dibujar líneas por arquitectura (Topo)
    for topo_val in sorted(df['Topo'].unique()):
        # Filtrar por arquitectura y ordenar por el eje X (Intervalo)
        topo_subset = df[df['Topo'] == topo_val].sort_values(by='Intervalo')
        
        plt.plot(topo_subset['Intervalo'], topo_subset['%'], 
                 marker='o', linestyle='-', linewidth=2.1, 
                 label=f'tree,{topo_val}')

    # 5. Eje X: Solo valores presentes en el dataset
    x_ticks = sorted(df['Intervalo'].unique())
    plt.xticks(x_ticks, fontsize=12)

    # 6. Eje Y: Escala normal (automática)
    plt.yticks(fontsize=12)

    # 7. Etiquetas de los ejes (Sin Título)
    plt.xlabel('Stats Interval (s)', fontsize=12)
    plt.ylabel('CPU usage (%)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Leyenda
    plt.legend(title='Architecture', title_fontsize=10, loc='upper right', fontsize=10)

    # 8. Guardar resultado en PDF
    plt.tight_layout()
    output_file = os.path.join(output_folder, 'grafico_cpu_v3.pdf')
    plt.savefig(output_file)
    
    print(f"Gráfico generado correctamente en: {output_file}")


def generar_grafica_deteccion_pdf(csv_path, output_folder='plots'):
    """
    Lee un archivo CSV con estadísticas de red y genera una gráfica 
    de tiempo de detección en función del intervalo, guardándola en PDF.
    """
    # 1. Cargar datos del CSV
    if not os.path.exists(csv_path):
        print(f"Error: El archivo '{csv_path}' no existe.")
        return

    df = pd.read_csv(csv_path)
    
    # 2. Preprocesar columna 't Det.' (convertir a numérico, manejando vacíos)
    df['t Det.'] = pd.to_numeric(df['t Det.'], errors='coerce')
    
    # 3. Asegurar que la carpeta existe
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 4. Configurar dimensiones del gráfico (6x3)
    plt.figure(figsize=(6, 3))

    # 5. Dibujar líneas por arquitectura (Topo)
    for topo_val in sorted(df['Topo'].unique()):
        # Filtrar por arquitectura, eliminar nulos y ordenar por Intervalo
        topo_subset = df[df['Topo'] == topo_val].copy()
        topo_subset = topo_subset.dropna(subset=['t Det.'])
        topo_subset = topo_subset.sort_values(by='Intervalo')
        
        if not topo_subset.empty:
            plt.plot(topo_subset['Intervalo'], topo_subset['t Det.'], 
                     marker='o', linestyle='-', linewidth=2.1, 
                     label=f'tree,{topo_val}')

    # 6. Eje X: Solo valores presentes en el dataset
    x_ticks = sorted(df['Intervalo'].unique())
    plt.xticks(x_ticks, fontsize=12)

    # 7. Eje Y: Escala normal (automática)
    plt.ylim(0.5, 6.5)
    y_ticks = np.arange(0.5, 6.5, 2)
    plt.yticks(fontsize=12)

    # 8. Etiquetas de los ejes (Sin Título)
    plt.xlabel('Stats Interval (s)', fontsize=12)
    plt.ylabel('Blocking time (s)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Leyenda
    plt.legend(title='Architecture', title_fontsize=10, loc='best', fontsize=10)

    # 9. Guardar resultado en PDF
    plt.tight_layout()
    output_file = os.path.join(output_folder, 'grafico_deteccion_v3.pdf')
    plt.savefig(output_file)
    
    print(f"Gráfico de detección generado correctamente en: {output_file}")

# --- Ejecución de la función ---
generar_grafica_deteccion_pdf('estadisticas.csv')

# --- Ejecución de la función ---
generar_grafica_cpu_pdf('estadisticas.csv')