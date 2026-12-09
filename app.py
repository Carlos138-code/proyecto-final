import streamlit as st
import pandas as pd
import joblib
from groq import Groq

st.set_page_config(page_title="Monitor Energético IA - México", page_icon="⛽", layout="wide")

@st.cache_resource
def cargar_artefacto():
    return joblib.load("modelo_energia.pkl")

try:
    artefacto = cargar_artefacto()
    modelo = artefacto["modelo"]
    mapa_subproductos = artefacto["mapa_subproductos"]
except Exception as e:
    st.error(f"No se pudo cargar 'modelo_energia.pkl': {e}")
    st.stop()

st.title("⛽ Sistema Predictivo de Precios de Combustibles (datos.gob.mx)")
st.markdown("Análisis de competitividad tarifaria en hidrocarburos y recomendaciones estratégicas con IA.")

# Controles en la barra lateral
st.sidebar.header("🎛️ Parámetros de Consulta")
combustible_sel = st.sidebar.selectbox("Tipo de Combustible", list(mapa_subproductos.keys()))
mes_sel = st.sidebar.slider("Mes del Año (1 = Ene, 12 = Dic)", min_value=1, max_value=12, value=6)
permiso_sel = st.sidebar.number_input("ID Permiso Estación (CRE)", min_value=1, max_value=99999, value=1000, step=10)
precio_sel = st.sidebar.slider(
    "Precio Reportado ($ MXN / Litro)",
    min_value=15.0,
    max_value=35.0,
    value=round(artefacto["precio_prom"], 2),
    step=0.05
)

# Métricas principales
st.subheader("📊 Indicadores de Mercado")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Combustible", combustible_sel)
c2.metric("Precio Evaluado", f"${precio_sel:.2f} MXN")
c3.metric("Mes Evaluado", f"Mes {mes_sel}")
c4.metric("Estación CRE", f"PL/{permiso_sel}")

# Predicción con Scikit-Learn
cod_comb = mapa_subproductos[combustible_sel]
entrada = pd.DataFrame(
    [[cod_comb, mes_sel, permiso_sel, precio_sel]],
    columns=["subproducto_cod", "mes", "id_permiso", "Precio"]
)

pred = int(modelo.predict(entrada)[0])
probs = modelo.predict_proba(entrada)[0]
confianza = probs[pred] * 100

st.divider()
st.subheader("🔍 Clasificación del Nivel Tarifario")

if pred == 0:
    st.success(f"**Nivel 0: Tarifa Competitiva / Precio Bajo** — Confianza: **{confianza:.1f}%**")
elif pred == 1:
    st.warning(f"**Nivel 1: Tarifa Estándar / Rango Promedio Nacional** — Confianza: **{confianza:.1f}%**")
else:
    st.error(f"**Nivel 2: Tarifa Elevada / Alerta de Sobreprecio** — Confianza: **{confianza:.1f}%**")

st.divider()
st.subheader("🤖 Análisis del Especialista Energético (Groq IA)")

try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
    modelos_activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
    ]
    modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

    etiquetas_nivel = {
        0: "Precio Bajo / Altamente Competitivo",
        1: "Precio Promedio de Mercado",
        2: "Precio Alto / Alerta de Sobrecosto"
    }

    prompt = (
        f"Analiza el siguiente escenario energético en México (datos abiertos CRE 2025):\n"
        f"- Combustible: {combustible_sel}\n"
        f"- Precio por litro: ${precio_sel:.2f} MXN\n"
        f"- Mes: {mes_sel} | Estación Permiso: PL/{permiso_sel}\n"
        f"- Clasificación del modelo ML: {etiquetas_nivel[pred]}\n\n"
        f"Genera un informe ejecutivo breve en Markdown con:\n"
        f"1. **Evaluación de Impacto Económico** (para transporte y consumidores).\n"
        f"2. **3 Recomendaciones Prácticas** de eficiencia energética o gestión de flotillas.\n"
        f"3. **Conclusión de Mercado**."
    )

    with st.spinner("Generando análisis energético con IA..."):
        resp = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Eres un Analista Senior del Sector Energético en México."},
                {"role": "user", "content": prompt}
            ],
            model=modelo_groq,
            temperature=0.3
        )
        st.markdown(resp.choices[0].message.content)

except Exception as e:
    st.warning(f"⚠️ No se pudo generar el reporte de IA ({e}). El modelo predictivo sigue activo.")
