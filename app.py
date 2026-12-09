import json
import re
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="HelpDesk AI - Enrutador de Tickets",
    layout="centered",
)
st.title(
    "Enrutador de Tickets - Examen - Madelin Borjas - UTH -"
    " Computación en la nube"
)

def limpiar_texto(texto: str) -> str:
  texto = str(texto).lower()
  texto = re.sub(r"http\S+|www\.\S+", " ", texto)
  texto = re.sub(r"\{.*?\}", " ", texto)
  texto = re.sub(r"[^a-z0-9\s\.\,\!\?]", " ", texto)
  texto = re.sub(r"\s+", " ", texto).strip()
  return texto


@st.cache_resource
def cargar_recursos():
  modelo = tf.keras.models.load_model("modelo_tickets.keras")
  with open("vocabulario.json", "r", encoding="utf-8") as f:
    vocabulario = json.load(f)
  with open("etiquetas.json", "r", encoding="utf-8") as f:
    meta = json.load(f)

  vectorizer = tf.keras.layers.TextVectorization(
      max_tokens=len(vocabulario),
      output_mode="int",
      output_sequence_length=meta["max_length"],
  )
  vectorizer.set_vocabulary(vocabulario)
  return modelo, vectorizer, meta["id_to_label"]


def respuesta_sugerida(categoria: str) -> str:
  respuestas = {
      "Billing inquiry": (
          "Hola, gracias por contactarnos. Hemos recibido tu consulta de"
          " facturación y nuestro equipo está revisando tu estado de cuenta para"
          " enviarte una respuesta a la brevedad."
      ),
      "Cancellation request": (
          "Hola, lamentamos que consideres cancelar tu servicio. Hemos"
          " registrado tu solicitud de cancelación y un agente confirmará los"
          " pasos correspondientes."
      ),
      "Product inquiry": (
          "Hola, gracias por escribirnos. Un especialista revisará tu consulta"
          " sobre el producto para brindarte la información que necesitas."
      ),
      "Refund request": (
          "Hola, hemos recibido tu solicitud de reembolso. Nuestro equipo ya"
          " está validando los detalles de tu orden para indicarte el estado de"
          " tu trámite."
      ),
      "Technical issue": (
          "Hola, sentimos el inconveniente técnico. Tu ticket ha sido asignado a"
          " Soporte Técnico para revisar la falla y ayudarte lo antes posible."
      ),
  }
  return respuestas.get(
      categoria,
      (
          "Hola, hemos recibido tu ticket y lo estamos canalizando al área"
          " correspondiente para atenderlo pronto."
      ),
  )


st.title("HelpDesk AI — Enrutador Inteligente de Tickets")
st.caption(
    "Clasificación automática de tickets y sugerencia de respuesta"
)
st.info(
    "El modelo fue entrenado con el dataset Customer Support Ticket Dataset en"
    " inglés; se recomienda ingresar el ticket en inglés para mejores"
    " resultados."
)

modelo, vectorizer, id_to_label = cargar_recursos()

ticket_input = st.text_area(
    "Escribe el asunto o descripción del ticket",
    height=140,
    placeholder=(
        "Example: My invoice was charged twice this week and I need help..."
    ),
)

if st.button("Clasificar Ticket"):
  texto_limpio = limpiar_texto(ticket_input)
  if not texto_limpio:
    st.warning("Por favor, ingresa el texto de un ticket antes de clasificar.")
  else:
    secuencia = vectorizer([texto_limpio])
    probs = modelo.predict(secuencia, verbose=0)[0]
    idx_pred = int(np.argmax(probs))
    categoria_pred = id_to_label[str(idx_pred)]
    confianza = float(probs[idx_pred]) * 100

    st.subheader(f"Departamento / Categoría: {categoria_pred}")
    st.write(f"Confianza: {confianza:.2f}%")

    st.subheader("Respuesta sugerida")
    st.code(respuesta_sugerida(categoria_pred), language="text")

    st.subheader("Probabilidades por categoría")
    for i, prob in enumerate(probs):
      st.write(f"- {id_to_label[str(i)]}: {float(prob) * 100:.2f}%")
