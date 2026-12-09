# Servicio Web de Análisis de Sentimientos (NLP)

**Estudiante:** Madelin Yorleny Borjas Zuniga  
**Asignatura:** Computación en la Nube - Universidad Tecnológica de Honduras (UTH)

## Descripción del Servicio
Aplicación web desarrollada en Streamlit que analiza reseñas o comentarios de clientes y los clasifica en **Positivo**, **Neutral** o **Negativo** junto con el porcentaje de confianza del modelo, utilizando un pipeline de `TfidfVectorizer` y `LogisticRegression` entrenado en Google Colab.

* **Idioma del modelo:** Se seleccionó el dataset *Amazon Fine Food Reviews* por ser el que mejor resultado ofreció en las pruebas, y su contenido está en **inglés**. Por ello, para que el modelo prediga con mayor precisión, las reseñas ingresadas deben escribirse en **inglés**.
  
## Enlaces del Proyecto
* **Dataset en Kaggle:** Amazon Fine Food Reviews - (https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
* **Notebook en Google Colab:** (https://colab.research.google.com/drive/1qG-Lf9aAQDGa0TmHWiNGc6AHGWKBt50f#scrollTo=c9TWsu1YiVEn)
* **Aplicación en Streamlit:** (https://2j2z9hvnwmtrf7vsx4eh8d.streamlit.app/)

## Métricas y Evidencias
* **Exactitud (Accuracy) en prueba:** `0.7157` (71.57%) sobre una muestra balanceada de 15,000 reseñas (5,000 por clase).
* **Captura de evaluación en Colab:**

![Metricas en colab](metricas_colab.png)

* **Captura de la app en Streamlit:**

![App en streamlit](app_streamlit(1).png)
