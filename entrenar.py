import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Leer archivo probando codificaciones de México (UTF-8 y Latin-1)
archivo = "combustibles_2025.csv"
df = None

for enc in ["utf-8", "latin-1", "cp1252"]:
    try:
        # Buscar en qué línea está el encabezado real ('Precio')
        with open(archivo, "r", encoding=enc) as f:
            lineas = [f.readline() for _ in range(10)]
        
        fila_header = 0
        for idx, linea in enumerate(lineas):
            if "precio" in linea.lower():
                fila_header = idx
                break
        
        df = pd.read_csv(archivo, sep=None, engine="python", encoding=enc, skiprows=fila_header)
        df.columns = [str(c).strip() for c in df.columns]
        if any("precio" in c.lower() for c in df.columns):
            break
    except Exception:
        continue

if df is None:
    raise ValueError("No se pudo leer el archivo CSV. Verifica que se llame 'combustibles_2025.csv'.")

# Detectar nombres exactos de las columnas sin importar acentos o mayúsculas
col_precio = next(c for c in df.columns if "precio" in c.lower())
col_sub = next(c for c in df.columns if "subproducto" in c.lower())
col_fecha = next(c for c in df.columns if "fecha" in c.lower())
col_permiso = next(c for c in df.columns if "permiso" in c.lower())

# 2. Limpiar datos y convertir Precio a número
df = df[pd.to_numeric(df[col_precio], errors="coerce").notnull()].copy()
df["Precio"] = df[col_precio].astype(float)
df["Subproducto"] = df[col_sub].astype(str).str.strip()

# 3. Extraer características numéricas reales
meses = {
    "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "ago": 8, "sep": 9, "oct": 10, "nov": 11, "dic": 12
}
def extraer_mes(fecha_str):
    texto = str(fecha_str).lower()
    for nombre, num in meses.items():
        if nombre in texto:
            return num
    match = re.search(r"-(\d{2})-", texto)
    return int(match.group(1)) if match else 1

df["mes"] = df[col_fecha].apply(extraer_mes)
df["id_permiso"] = df[col_permiso].astype(str).str.extract(r"(\d+)").fillna(1000).astype(int)

subproductos_unicos = sorted(df["Subproducto"].unique())
mapa_subproductos = {nombre: idx for idx, nombre in enumerate(subproductos_unicos)}
df["subproducto_cod"] = df["Subproducto"].map(mapa_subproductos)

# 4. Crear variable objetivo 'nivel_precio' (0: Bajo, 1: Promedio, 2: Alto)
def clasificar_precio(grupo):
    q1 = grupo["Precio"].quantile(0.33)
    q2 = grupo["Precio"].quantile(0.66)
    return pd.cut(grupo["Precio"], bins=[-float("inf"), q1, q2, float("inf")], labels=[0, 1, 2]).astype(int)

df["nivel_precio"] = df.groupby("Subproducto", group_keys=False).apply(clasificar_precio)

# Tomar muestra de 50,000 registros si es muy grande
if len(df) > 50000:
    df = df.sample(n=50000, random_state=42)

# 5. Entrenar modelo RandomForestClassifier
X = df[["subproducto_cod", "mes", "id_permiso", "Precio"]]
y = df["nivel_precio"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 6. Evaluar y exportar
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"📊 Registros procesados: {len(df)}")
print(f"⛽ Combustibles detectados: {mapa_subproductos}")
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

artefacto = {
    "modelo": modelo,
    "mapa_subproductos": mapa_subproductos,
    "precio_min": float(df["Precio"].min()),
    "precio_max": float(df["Precio"].max()),
    "precio_prom": float(df["Precio"].mean())
}
joblib.dump(artefacto, "modelo_energia.pkl")
print("✅ Modelo exportado como 'modelo_energia.pkl'")
