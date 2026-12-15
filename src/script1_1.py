import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec


MAX_TOKENS_GENSIM = 10000  # Límite interno de sentencia en kernels Cython de Gensim Word2Vec
COLUMNAS_REQUERIDAS = ["user_id", "item_id", "rating"]


def seleccionar_dataset(dataset_arg: str | None) -> str:
    """Resuelve el dataset desde argumento CLI o de forma interactiva."""
    if dataset_arg:
        opcion = dataset_arg.strip().lower()
        if opcion in {"movielens", "librarything"}:
            return "MovieLens" if opcion == "movielens" else "LibraryThing"
        print(f"Argumento '{dataset_arg}' no válido. Ignorando...")

    while True:
        opcion = input(
            "¿Sobre qué dataset deseas ejecutar la Fase 1.1? "
            "(Escribe 'MovieLens' o 'LibraryThing'): "
        ).strip().lower()
        if opcion in {"movielens", "librarything"}:
            return "MovieLens" if opcion == "movielens" else "LibraryThing"
        print("Opción no válida. Por favor, escribe exactamente 'MovieLens' o 'LibraryThing'.")


def redondeo_aritmetico_rating(ratings: np.ndarray) -> np.ndarray:
    """
    Convierte valoraciones (incluidas medias estrellas 0.5..5.0) a pesos enteros 1..5
    mediante redondeo aritmético estándar (half-up) evitando el redondeo bancario de Python.
    """
    pesos = np.floor(ratings.astype(np.float64) + 0.5).astype(np.int64)
    return np.clip(pesos, 1, None)


def construir_documentos_ponderados(df_datos: pd.DataFrame) -> list[list[str]]:
    """
    Construye el corpus de perfiles de usuario ponderados por valoración (prefs2vec)
    de forma vectorizada con NumPy para evitar crear millones de listas en DataFrame.
    """
    if df_datos.empty:
        raise ValueError("El DataFrame de entrenamiento está vacío.")

    df_ordenado = df_datos.sort_values(by="user_id", kind="mergesort")
    pesos = redondeo_aritmetico_rating(df_ordenado["rating"].to_numpy())
    items_repetidos = np.repeat(df_ordenado["item_id"].to_numpy(), pesos)

    longitudes_usuario = (
        pd.Series(pesos)
        .groupby(df_ordenado["user_id"].to_numpy(), sort=False)
        .sum()
        .to_numpy()
    )
    cortes = np.cumsum(longitudes_usuario)[:-1]
    documentos = [bloque.tolist() for bloque in np.split(items_repetidos, cortes)]
    return documentos


class GeneradorPerfilesDropout:
    """
    Emula el dropout de entrada de prefs2vec barajando una copia de cada perfil
    en cada época (sin mutar los documentos originales) y troceando perfiles que
    superen MAX_TOKENS_GENSIM para evitar truncamientos silenciosos en Word2Vec.
    """

    def __init__(
        self,
        documentos: list[list[str]],
        seed: int = 42,
        max_tokens: int = MAX_TOKENS_GENSIM,
    ) -> None:
        self.documentos = documentos
        self.seed = seed
        self.max_tokens = max_tokens
        self._iteracion = 0

    def __iter__(self):
        rng = random.Random(self.seed + self._iteracion)
        self._iteracion += 1

        for doc in self.documentos:
            doc_barajado = list(doc)
            rng.shuffle(doc_barajado)

            if len(doc_barajado) <= self.max_tokens:
                yield doc_barajado
            else:
                for inicio in range(0, len(doc_barajado), self.max_tokens):
                    yield doc_barajado[inicio : inicio + self.max_tokens]


def normalizar_l2(matriz: np.ndarray) -> np.ndarray:
    """Aplica normalización L2 por fila (norma unitaria) para alinear con similitud coseno y RQ-VAE."""
    matriz_f32 = matriz.astype(np.float32, copy=False)
    normas = np.linalg.norm(matriz_f32, axis=1, keepdims=True)
    return matriz_f32 / np.maximum(normas, 1e-12)


def main() -> None:
    print("=== FASE 1.1: APRENDIZAJE DE EMBEDDINGS COLABORATIVOS (PREFS2VEC) ===")

    parser = argparse.ArgumentParser(
        description="Ejecutar Fase 1.1 de embeddings colaborativos (prefs2vec) sobre el split train."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=str,
        help="Nombre del dataset a procesar ('MovieLens' o 'LibraryThing')",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla para reproducibilidad (por defecto: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Número de hilos de entrenamiento para Word2Vec (usar 1 para determinismo exacto).",
    )
    parser.add_argument(
        "--sample",
        type=float,
        default=1e-3,
        help="Umbral de subsampling de ítems frecuentes en Word2Vec (por defecto: 1e-3).",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_elegido = seleccionar_dataset(args.dataset)
    nombre_base = dataset_elegido.lower()
    print(f"\n-> Iniciando procesamiento para: {dataset_elegido}")

    project_dir = Path(__file__).resolve().parent.parent
    input_dir = project_dir / "datasets_procesados"
    output_dir = project_dir / "embeddings_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Hiperparámetros de prefs2vec-IB (Tabla 2 de Valcarce et al., 2019)
    d_dimensions = 300
    n_negative = 10
    min_count_items = 1  # El filtrado 5-core ya se realiza en Fase 0; evita perder ítems de train
    window_size = 50 if dataset_elegido == "MovieLens" else 20
    n_epochs = 100 if dataset_elegido == "MovieLens" else 50

    # =====================================================================
    # 1. CARGA DEL SPLIT DE ENTRENAMIENTO (SIN DATA LEAKAGE)
    # =====================================================================
    ruta_datos = input_dir / f"interactions_{nombre_base}_train.csv"
    print(f"-> Cargando split de entrenamiento desde: {ruta_datos}")

    if not ruta_datos.exists():
        raise FileNotFoundError(
            f"Falta el archivo de entrenamiento '{ruta_datos}'. "
            f"Ejecuta primero src/preprocesado.py para {dataset_elegido}."
        )

    df_datos = pd.read_csv(ruta_datos, dtype={"user_id": str, "item_id": str})
    faltantes = [col for col in COLUMNAS_REQUERIDAS if col not in df_datos.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas requeridas en {ruta_datos}: {faltantes}. "
            "Vuelve a ejecutar src/preprocesado.py."
        )

    df_datos["user_id"] = df_datos["user_id"].astype(str).str.strip()
    df_datos["item_id"] = df_datos["item_id"].astype(str).str.strip()
    df_datos["rating"] = pd.to_numeric(df_datos["rating"], errors="coerce")
    df_datos = df_datos.dropna(subset=COLUMNAS_REQUERIDAS)

    items_esperados = df_datos["item_id"].nunique()
    print(
        f"-> Interacciones train: {len(df_datos)} | "
        f"Usuarios: {df_datos['user_id'].nunique()} | Ítems únicos: {items_esperados}"
    )

    # =====================================================================
    # 2. TRANSFORMACIÓN A "DOCUMENTOS" PONDERADOS (METODOLOGÍA PREFS2VEC)
    # =====================================================================
    print("-> Preparando documentos (historiales ponderados con redondeo aritmético)...")
    documentos_base = construir_documentos_ponderados(df_datos)
    perfiles_largos = sum(1 for doc in documentos_base if len(doc) > MAX_TOKENS_GENSIM)
    if perfiles_largos > 0:
        print(
            f"   [i] {perfiles_largos} perfiles superan {MAX_TOKENS_GENSIM} tokens; "
            "se trocearán tras barajar en cada época para evitar truncamiento en Gensim."
        )

    generador_documentos = GeneradorPerfilesDropout(
        documentos_base, seed=args.seed, max_tokens=MAX_TOKENS_GENSIM
    )

    # =====================================================================
    # 3. ENTRENAMIENTO DEL MODELO CBOW (WORD2VEC)
    # =====================================================================
    print(
        f"-> Entrenando Word2Vec/CBOW (d={d_dimensions}, window={window_size}, "
        f"epochs={n_epochs}, negative={n_negative}, min_count={min_count_items}, "
        f"sample={args.sample}, seed={args.seed}, workers={args.workers})..."
    )

    # sample=1e-3 (default de Gensim / estándar en Item2Vec) se fija explícitamente
    # para controlar el sesgo de popularidad de forma documentada.
    model = Word2Vec(
        sentences=generador_documentos,
        vector_size=d_dimensions,
        window=window_size,
        sg=0,  # CBOW activado
        negative=n_negative,
        epochs=n_epochs,
        min_count=min_count_items,
        sample=args.sample,
        seed=args.seed,
        workers=args.workers,
    )

    # =====================================================================
    # 4. EXTRACCIÓN, NORMALIZACIÓN L2 Y GUARDADO
    # =====================================================================
    vocabulario_items = list(model.wv.index_to_key)
    print(f"-> Total de ítems únicos con embedding aprendido: {len(vocabulario_items)}")
    assert len(vocabulario_items) == items_esperados, (
        f"Desajuste de vocabulario: se esperaban {items_esperados} ítems de train "
        f"pero Word2Vec aprendió {len(vocabulario_items)}."
    )

    matriz_cruda = np.array([model.wv[item_id] for item_id in vocabulario_items], dtype=np.float32)
    matriz_embeddings = normalizar_l2(matriz_cruda)

    if not np.isfinite(matriz_embeddings).all():
        raise ValueError("Se detectaron valores NaN o Inf en los embeddings generados.")

    normas_finales = np.linalg.norm(matriz_embeddings, axis=1)
    print(
        f"-> Embeddings normalizados L2 (norma min={normas_finales.min():.4f}, "
        f"media={normas_finales.mean():.4f}, max={normas_finales.max():.4f})"
    )

    archivo_npy = output_dir / f"item_embeddings_{nombre_base}.npy"
    archivo_txt = output_dir / f"item_ids_{nombre_base}.txt"

    np.save(archivo_npy, matriz_embeddings)
    with open(archivo_txt, "w", encoding="utf-8") as f:
        for item_id in vocabulario_items:
            f.write(f"{item_id}\n")

    print(f"✅ ¡Fase 1.1 completada! Matriz y vocabulario guardados en: {output_dir}")


if __name__ == "__main__":
    main()
