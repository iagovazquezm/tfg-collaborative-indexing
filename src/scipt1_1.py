import pandas as pd
import numpy as np
import random
import os
import argparse
from gensim.models import Word2Vec
import warnings

warnings.filterwarnings("ignore")

print("=== FASE 1.1: APRENDIZAJE DE EMBEDDINGS COLABORATIVOS (PREFS2VEC) ===")

# 0. SELECCIÓN DINÁMICA DEL DATASET (Vía argumentos o interactiva)
# Configuramos el lector de argumentos de la terminal
parser = argparse.ArgumentParser(description="Ejecutar Fase 1.1 de embeddings colaborativos.")
parser.add_argument(
    "dataset",
    nargs="?",
    type=str,
    help="Nombre del dataset a procesar ('MovieLens' o 'LibraryThing')"
)
args = parser.parse_args()

DATASET_ELEGIDO = None

# 1. Comprobamos si el usuario pasó el argumento al ejecutar (ej: python script.py movielens)
if args.dataset:
    opcion_arg = args.dataset.strip().lower()
    if opcion_arg in ['movielens', 'librarything']:
        DATASET_ELEGIDO = "MovieLens" if opcion_arg == 'movielens' else "LibraryThing"
    else:
        print(f"❌ Argumento '{args.dataset}' no válido. Ignorando...")

# 2. Si no pasó argumento o escribió algo mal, activamos el bucle interactivo de seguridad
while DATASET_ELEGIDO is None:
    opcion_input = input("¿Sobre qué dataset deseas ejecutar la Fase 1.1? (Escribe 'MovieLens' o 'LibraryThing'): ").strip().lower()

    if opcion_input in ['movielens', 'librarything']:
        DATASET_ELEGIDO = "MovieLens" if opcion_input == 'movielens' else "LibraryThing"
    else:
        print("❌ Opción no válida. Por favor, escribe exactamente 'MovieLens' o 'LibraryThing'.")

nombre_base = DATASET_ELEGIDO.lower()
print(f"\n-> Iniciando procesamiento para: {DATASET_ELEGIDO}")

# Directorios
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_dir = os.path.join(project_dir, "datasets_procesados")
output_dir = os.path.join(project_dir, "embeddings_output")
os.makedirs(output_dir, exist_ok=True)

# Hiperparámetros de Word2Vec (se ajustan automáticamente según la elección)
d_dimensions = 300
n_negative = 10
min_count_items = 5
window_size = 50 if DATASET_ELEGIDO == "MovieLens" else 20
n_epochs = 100 if DATASET_ELEGIDO == "MovieLens" else 50

# =====================================================================
# 1. CARGA DE DATOS PREPROCESADOS
# =====================================================================
ruta_datos = os.path.join(input_dir, f"interactions_{nombre_base}.csv")
print(f"-> Cargando set de datos unificado desde: {ruta_datos}")

if not os.path.exists(ruta_datos):
    raise FileNotFoundError(f"¡Falta el archivo de datos! Ejecuta el Script de Preprocesado (Fase 0) para {DATASET_ELEGIDO} primero.")

df_datos = pd.read_csv(ruta_datos)

# Aseguramos que los IDs se traten como texto para Word2Vec
df_datos['movieId'] = df_datos['movieId'].astype(str)
df_datos['userId'] = df_datos['userId'].astype(str)

# =====================================================================
# 2. TRANSFORMACIÓN A "FRASES" (METODOLOGÍA PREFS2VEC)
# =====================================================================
print("-> Preparando los documentos (historiales ponderados por valoración)...")

# Redondeamos el rating para saber cuántas veces multiplicar el ítem
df_datos['rating_int'] = df_datos['rating'].apply(lambda x: int(round(x))).clip(lower=1)

# Multiplicamos el ID de la película por su nota
df_datos['weighted_item'] = df_datos.apply(
    lambda row: [row['movieId']] * row['rating_int'], axis=1
)

# Parche de Memoria RAM: Aplanamiento eficiente O(N)
documentos_base = [
    [item for sublista in grupo for item in sublista]
    for _, grupo in df_datos.groupby('userId')['weighted_item']
]

# Clase para el Dropout (Barajar en cada iteración)
class GeneradorPerfilesDropout:
    def __init__(self, documentos):
        self.documentos = documentos
    def __iter__(self):
        for doc in self.documentos:
            random.shuffle(doc)
            yield doc

generador_documentos = GeneradorPerfilesDropout(documentos_base)

# =====================================================================
# 3. ENTRENAMIENTO DEL MODELO CBOW
# =====================================================================
print(f"-> Entrenando Word2Vec/CBOW (Ventana: {window_size}, Epochs: {n_epochs})...")

model = Word2Vec(
    sentences=generador_documentos,
    vector_size=d_dimensions,
    window=window_size,
    sg=0,  # CBOW activado
    negative=n_negative,
    epochs=n_epochs,
    min_count=min_count_items,
    workers=4
)

# =====================================================================
# 4. EXTRACCIÓN Y GUARDADO
# =====================================================================
vocabulario_items = list(model.wv.index_to_key)
print(f"-> Total de ítems únicos con embedding aprendido: {len(vocabulario_items)}")

matriz_embeddings = np.array([model.wv[item_id] for item_id in vocabulario_items])

archivo_npy = f"item_embeddings_{nombre_base}.npy"
archivo_txt = f"item_ids_{nombre_base}.txt"

np.save(os.path.join(output_dir, archivo_npy), matriz_embeddings)

with open(os.path.join(output_dir, archivo_txt), "w") as f:
    for item_id in vocabulario_items:
        f.write(f"{item_id}\n")

print(f"✅ ¡Fase 1.1 completada! Matriz y vocabulario guardados en: {output_dir}")