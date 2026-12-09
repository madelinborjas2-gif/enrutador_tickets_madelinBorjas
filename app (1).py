import os
import re
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Análisis de Sentimientos (NLP)", layout="centered"
)
st.title(
    "Análisis de sentimientos - Madelin Borjas - UTH - Computación en la nube"
)


def limpiar_texto(texto: str) -> str:
  texto = str(texto).lower()
  texto = re.sub(r"<.*?>", " ", texto)
  texto = re.sub(r"http\S+|www\S+", " ", texto)
  texto = re.sub(r"[^a-z0-9\sáéíóúñ]", " ", texto)
  texto = re.sub(r"\s+", " ", texto).strip()
  return texto


@st.cache_resource
def cargar_modelo():
  ruta_modelo = (
      "modelo_sentimientos.joblib"
      if os.path.exists("modelo_sentimientos.joblib")
      else "modelo_sentimientos(2).joblib"
  )
  return joblib.load(ruta_modelo)


modelo = cargar_modelo()

st.info(
    "Nota: El modelo fue entrenado con reseñas en inglés, por lo que se recomienda escribir el texto en inglés para mejores resultados."
)

resena = st.text_area(
    "Reseña o comentario del cliente",
    height=150,
    placeholder="Escribe o pega aquí una reseña para analizar su sentimiento...",
)

if st.button("Analizar Sentimiento"):
  if not resena.strip():
    st.warning("Por favor, escribe o pega una reseña antes de analizar.")
  else:
    texto_limpio = limpiar_texto(resena)
    prediccion = str(modelo.predict([texto_limpio])[0])
    probabilidades = modelo.predict_proba([texto_limpio])[0]
    confianza = float(np.max(probabilidades)) * 100

    st.subheader(f"Sentimiento predicho: {prediccion}")
    st.write(f"**Porcentaje de confianza:** {confianza:.2f}%")

    clases = modelo.classes_
    st.divider()
    st.write("Probabilidades por clase:")
    for clase, prob in zip(clases, probabilidades):
      st.write(f"- **{clase}:** {prob * 100:.2f}%")
