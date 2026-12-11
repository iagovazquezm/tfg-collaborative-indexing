import pandas as pd
import os
import ast

print("=== FASE 0: PREPROCESADO Y LIMPIEZA DE DATOS ===")


# Seleccionamos qué dataset vamos a procesar.
DATASET_ELEGIDO = "LibraryThing"  # Opciones: "MovieLens" o "LibraryThing"
nombre_base = DATASET_ELEGIDO.lower()

# Usamos rutas relativas al proyecto para que el script funcione desde cualquier directorio.
project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(project_dir, "datasets_procesados")
os.makedirs(output_dir, exist_ok=True) # exist_ok=True evita errores si la carpeta ya existe

# =====================================================================
# 1. CARGA DE DATOS EN BRUTO
# =====================================================================
if DATASET_ELEGIDO == "MovieLens":
    # MovieLens viene en un formato tabular limpio (CSV), por lo que Pandas
    # lo puede leer directamente
    dataset_path = os.path.join(project_dir, "datasets", "ratings.csv")
    print(f"-> Cargando {DATASET_ELEGIDO} desde: {dataset_path}")
    df = pd.read_csv(dataset_path)

elif DATASET_ELEGIDO == "LibraryThing":
    # LibraryThing esta distribuido en un formato de texto estructurado, no en CSV.
    # Por ello, tenemos que leer el archivo línea a línea y extraer la información .
    dataset_path = os.path.join(project_dir, "datasets", "reviews.txt")
    print(f"-> Cargando {DATASET_ELEGIDO} desde: {dataset_path}")
    interacciones = []

    with open(dataset_path, "r", encoding="utf-8") as f:
        for linea in f:
            # Buscamos las líneas que contengan la definición del diccionario
            if " = {" in linea:
                try:
                    # Recortamos la línea para quedarnos solo con el diccionario en formato string (ej: "{'user': '...', ...}")
                    diccionario_str = linea.split(" = ", 1)[1].strip()
                    # ast.literal_eval convierte ese string en un diccionario
                    datos = ast.literal_eval(diccionario_str)

                    # Extraemos: Usuario, Ítem y Valoración
                    usuario = datos.get('user')
                    item = datos.get('work')
                    valoracion = datos.get('stars')

                    # Si la fila tiene los tres datos (no falta ninguno), lo guardamos en la memoria
                    if usuario and item and valoracion is not None:
                        interacciones.append({
                            'userId': str(usuario),
                            'movieId': str(item),
                            'rating': float(valoracion)
                        })
                except Exception:
                    # Si alguna línea está mal formateada o corrupta, la ignoramos y seguimos
                    continue

    # Transformamos nuestra lista de diccionarios en un DataFrame de Pandas para poder manipularlo
    df = pd.DataFrame(interacciones)
else:
    raise ValueError("Dataset no reconocido.")

#Limpieza
print("-> Limpiando datos y formateando columnas...")

# Transformamos los IDs a texto
df['movieId'] = df['movieId'].astype(str)
df['userId'] = df['userId'].astype(str)

# Forzamos que la columna rating sea numérica. errors='coerce' convierte textos raros o inválidos en valores nulos (NaN)
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

# Eliminamos cualquier fila que haya quedado con valores nulos
df = df.dropna()

#FILTRADO

# # A. Quedarnos solo con las valoraciones positivas (>= 3.0)

# print("-> Filtrando valoraciones negativas (< 3.0)...")
# df_positivo = df[df['rating'] >= 3.0].copy()

# B. Filtrar usuarios e ítems con menos de 5 interacciones

print("-> Aplicando filtro de popularidad (mínimo 5 interacciones)...")
user_counts = df['userId'].value_counts()
item_counts = df['movieId'].value_counts()

# Sobrescribimos el dataset quedándonos únicamente con los usuarios y películas que superan el umbral
df_filtrado = df[
    (df['userId'].isin(user_counts[user_counts >= 5].index)) &
    (df['movieId'].isin(item_counts[item_counts >= 5].index))
].copy()

print(f"   [!] Dataset limpio final: {len(df_filtrado)} interacciones útiles.")

# =====================================================================
# 4. GUARDADO EN DISCO (Dataset Unificado)
# =====================================================================
print("-> Guardando el dataset preprocesado unificado...")

ruta_datos = os.path.join(output_dir, f"interactions_{nombre_base}.csv")

# Exportamos a CSV. index=False es importante para no guardar la columna numérica automática que añade Pandas.
df_filtrado.to_csv(ruta_datos, index=False)

print("\n✅ PREPROCESADO COMPLETADO CON ÉXITO")
print(f"   -> Datos guardados en: {ruta_datos} ({len(df_filtrado)} filas)")