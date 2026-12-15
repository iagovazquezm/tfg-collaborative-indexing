import argparse
import ast
from pathlib import Path

import pandas as pd


COLUMNAS_ESTANDAR = ["user_id", "item_id", "rating", "timestamp"]


def seleccionar_dataset(dataset_arg: str | None) -> str:
    """Resuelve el dataset desde argumento CLI o de forma interactiva."""
    if dataset_arg:
        opcion = dataset_arg.strip().lower()
        if opcion in {"movielens", "librarything"}:
            return "MovieLens" if opcion == "movielens" else "LibraryThing"
        print(f"Argumento '{dataset_arg}' no válido. Ignorando...")

    while True:
        opcion = input(
            "¿Sobre qué dataset deseas ejecutar la Fase 0? "
            "(Escribe 'MovieLens' o 'LibraryThing'): "
        ).strip().lower()
        if opcion in {"movielens", "librarything"}:
            return "MovieLens" if opcion == "movielens" else "LibraryThing"
        print("Opción no válida. Por favor, escribe exactamente 'MovieLens' o 'LibraryThing'.")


def cargar_movielens(dataset_path: Path) -> pd.DataFrame:
    """Carga ratings.csv de MovieLens con esquema unificado."""
    print(f"-> Cargando MovieLens desde: {dataset_path}")
    df = pd.read_csv(dataset_path)
    df = df.rename(
        columns={
            "userId": "user_id",
            "movieId": "item_id",
        }
    )
    faltantes = [col for col in COLUMNAS_ESTANDAR if col not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas esperadas en MovieLens: {faltantes}")
    return df[COLUMNAS_ESTANDAR].copy()


def cargar_librarything(dataset_path: Path) -> pd.DataFrame:
    """Parsea reviews.txt de LibraryThing extrayendo user_id, item_id, rating y timestamp."""
    print(f"-> Cargando LibraryThing desde: {dataset_path}")
    interacciones = []
    lineas_review = 0
    descartadas_campos = 0
    errores_parseo = 0

    with open(dataset_path, "r", encoding="utf-8") as f:
        for linea in f:
            if not (linea.startswith("reviews[") and " = {" in linea):
                continue

            lineas_review += 1
            try:
                diccionario_str = linea.split(" = ", 1)[1].strip()
                datos = ast.literal_eval(diccionario_str)
                if not isinstance(datos, dict):
                    errores_parseo += 1
                    continue
            except (SyntaxError, ValueError):
                errores_parseo += 1
                continue

            usuario = datos.get("user")
            item = datos.get("work")
            valoracion = datos.get("stars")
            unixtime = datos.get("unixtime")

            usuario_valido = usuario is not None and str(usuario).strip() != ""
            item_valido = item is not None and str(item).strip() != ""

            if usuario_valido and item_valido and valoracion is not None and unixtime is not None:
                interacciones.append(
                    {
                        "user_id": str(usuario).strip(),
                        "item_id": str(item).strip(),
                        "rating": valoracion,
                        "timestamp": unixtime,
                    }
                )
            else:
                descartadas_campos += 1

    print(
        f"   [i] Líneas de reseña procesadas: {lineas_review} | "
        f"Válidas: {len(interacciones)} | "
        f"Sin campos requeridos (p. ej. sin stars/unixtime): {descartadas_campos} | "
        f"Errores de parseo: {errores_parseo}"
    )

    if not interacciones:
        raise ValueError(f"No se pudieron extraer interacciones válidas de {dataset_path}.")

    return pd.DataFrame(interacciones, columns=COLUMNAS_ESTANDAR)


def limpiar_y_deduplicar(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza tipos, elimina nulos y deduplica pares (user_id, item_id)."""
    print("-> Limpiando datos, formateando columnas y eliminando duplicados...")
    df = df[COLUMNAS_ESTANDAR].copy()

    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["item_id"] = df["item_id"].astype(str).str.strip()
    df = df[(df["user_id"] != "") & (df["item_id"] != "")]

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")

    antes_nulos = len(df)
    df = df.dropna(subset=COLUMNAS_ESTANDAR)
    df = df[df["rating"] > 0].copy()
    eliminadas_nulos = antes_nulos - len(df)

    df["timestamp"] = df["timestamp"].astype("int64")

    # Orden determinista antes de deduplicar para conservar siempre la interacción más reciente
    df = df.sort_values(by=["user_id", "timestamp", "item_id"], kind="mergesort")
    antes_dup = len(df)
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last").reset_index(drop=True)
    eliminadas_dup = antes_dup - len(df)

    print(
        f"   [i] Filas eliminadas por nulos/inválidos: {eliminadas_nulos} | "
        f"Duplicados (user_id, item_id) eliminados: {eliminadas_dup}"
    )
    return df


def filtrar_k_core(df: pd.DataFrame, min_interacciones: int = 5) -> pd.DataFrame:
    """Aplica filtrado k-core iterativo hasta convergencia para usuarios e ítems."""
    print(f"-> Aplicando filtro {min_interacciones}-core iterativo...")
    df_actual = df.copy()
    iteracion = 0

    while True:
        iteracion += 1
        tamano_previo = len(df_actual)

        user_counts = df_actual["user_id"].value_counts()
        usuarios_validos = user_counts[user_counts >= min_interacciones].index
        df_actual = df_actual[df_actual["user_id"].isin(usuarios_validos)]

        item_counts = df_actual["item_id"].value_counts()
        items_validos = item_counts[item_counts >= min_interacciones].index
        df_actual = df_actual[df_actual["item_id"].isin(items_validos)]

        if len(df_actual) == tamano_previo:
            break

    df_actual = df_actual.reset_index(drop=True)
    if df_actual.empty:
        raise ValueError(
            f"El dataset quedó vacío tras aplicar el filtrado {min_interacciones}-core."
        )

    min_u = int(df_actual["user_id"].value_counts().min())
    min_i = int(df_actual["item_id"].value_counts().min())
    assert min_u >= min_interacciones and min_i >= min_interacciones, (
        f"Fallo en convergencia {min_interacciones}-core: min_u={min_u}, min_i={min_i}"
    )

    print(
        f"   [i] Convergencia en {iteracion} iteraciones -> "
        f"{len(df_actual)} interacciones | "
        f"{df_actual['user_id'].nunique()} usuarios (min={min_u}) | "
        f"{df_actual['item_id'].nunique()} ítems (min={min_i})"
    )
    return df_actual


def dividir_leave_one_out_cronologico(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide cada usuario cronológicamente en train/val/test (leave-one-out):
      - Última interacción -> test
      - Penúltima interacción -> val
      - Resto de interacciones -> train
    Filtra de val y test cualquier ítem que no aparezca en train (cold-start).
    """
    print("-> Generando partición cronológica leave-one-out (train / val / test)...")
    df_ordenado = df.sort_values(
        by=["user_id", "timestamp", "item_id"], kind="mergesort"
    ).reset_index(drop=True)

    # 0 = última interacción del usuario (test), 1 = penúltima (val), >=2 = resto (train)
    orden_inverso = df_ordenado.groupby("user_id", sort=False).cumcount(ascending=False)

    df_test = df_ordenado[orden_inverso == 0].copy()
    df_val = df_ordenado[orden_inverso == 1].copy()
    df_train = df_ordenado[orden_inverso >= 2].copy()

    items_train = set(df_train["item_id"].unique())

    val_antes = len(df_val)
    test_antes = len(df_test)
    df_val = df_val[df_val["item_id"].isin(items_train)].reset_index(drop=True)
    df_test = df_test[df_test["item_id"].isin(items_train)].reset_index(drop=True)
    df_train = df_train.reset_index(drop=True)

    print(
        f"   [i] Ítems cold-start filtrados -> "
        f"val: {val_antes - len(df_val)} | test: {test_antes - len(df_test)}"
    )
    print(
        f"   [i] Train: {len(df_train)} filas ({df_train['user_id'].nunique()} usuarios, "
        f"{df_train['item_id'].nunique()} ítems)"
    )
    print(
        f"   [i] Val:   {len(df_val)} filas ({df_val['user_id'].nunique()} usuarios, "
        f"{df_val['item_id'].nunique()} ítems)"
    )
    print(
        f"   [i] Test:  {len(df_test)} filas ({df_test['user_id'].nunique()} usuarios, "
        f"{df_test['item_id'].nunique()} ítems)"
    )

    return df_train, df_val, df_test


def main() -> None:
    print("=== FASE 0: PREPROCESADO, 5-CORE Y SPLIT CRONOLÓGICO ===")

    parser = argparse.ArgumentParser(
        description="Ejecutar Fase 0 de preprocesado y partición train/val/test."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=str,
        help="Nombre del dataset a procesar ('MovieLens' o 'LibraryThing')",
    )
    parser.add_argument(
        "--min-interactions",
        type=int,
        default=5,
        help="Mínimo de interacciones por usuario e ítem para el filtrado k-core (por defecto: 5).",
    )
    args = parser.parse_args()

    if args.min_interactions < 3:
        raise ValueError(
            "--min-interactions debe ser al menos 3 para poder hacer leave-one-out (train/val/test)."
        )

    dataset_elegido = seleccionar_dataset(args.dataset)
    nombre_base = dataset_elegido.lower()

    project_dir = Path(__file__).resolve().parent.parent
    datasets_dir = project_dir / "datasets"
    output_dir = project_dir / "datasets_procesados"
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_elegido == "MovieLens":
        df = cargar_movielens(datasets_dir / "ratings.csv")
    else:
        df = cargar_librarything(datasets_dir / "reviews.txt")

    df_limpio = limpiar_y_deduplicar(df)
    df_kcore = filtrar_k_core(df_limpio, min_interacciones=args.min_interactions)
    df_train, df_val, df_test = dividir_leave_one_out_cronologico(df_kcore)

    print("-> Guardando particiones preprocesadas en disco...")
    rutas = {
        "train": output_dir / f"interactions_{nombre_base}_train.csv",
        "val": output_dir / f"interactions_{nombre_base}_val.csv",
        "test": output_dir / f"interactions_{nombre_base}_test.csv",
    }

    df_train.to_csv(rutas["train"], index=False, encoding="utf-8")
    df_val.to_csv(rutas["val"], index=False, encoding="utf-8")
    df_test.to_csv(rutas["test"], index=False, encoding="utf-8")

    print("\n✅ PREPROCESADO COMPLETADO CON ÉXITO")
    for split, ruta in rutas.items():
        print(f"   -> {split.upper():5s}: {ruta}")


if __name__ == "__main__":
    main()
