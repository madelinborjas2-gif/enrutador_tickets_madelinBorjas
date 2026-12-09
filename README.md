# HelpDesk AI — Enrutador Inteligente de Tickets (NLP)

**Estudiante:** Madelin Yorleny Borjas Zuniga  
**Asignatura:** Computación en la Nube - Universidad Tecnológica de Honduras (UTH)

## Descripción del Servicio
EXAMEN: -- Aplicación web desarrollada en Streamlit que clasifica tickets de soporte al cliente en cinco departamentos (**Billing inquiry**, **Cancellation request**, **Product inquiry**, **Refund request** y **Technical issue**) junto con el porcentaje de confianza y una respuesta sugerida lista para enviar, utilizando una red neuronal entrenada con TensorFlow/Keras (`TextVectorization` + `Embedding` + `GlobalAveragePooling1D` + `Dense`) en Google Colab.

* **Idioma del modelo:** El modelo fue entrenado con el *Customer Support Ticket Dataset* en **inglés**, por lo que se recomienda ingresar el asunto o descripción del ticket en **inglés** para obtener mejores resultados.

## Enlaces del Proyecto
* **Dataset en Kaggle:** [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset)
* **Aplicación en Streamlit:** [Abrir HelpDesk AI en Streamlit](https://enrutadorticketsmadelinborjas-dco4psjiqk9sd9cjhartqq.streamlit.app/)

## Estructura del Repositorio
* `app.py`: Interfaz web desarrollada en Streamlit.
* `notebook_examen.ipynb`: Cuaderno de Google Colab con el preprocesamiento, entrenamiento, evaluación (`Accuracy`, `F1-Score` y matriz de confusión), pruebas con 3 tickets manuales y exportación del modelo.
* `modelo_tickets.keras`: Modelo de red neuronal entrenado en Keras.
* `vocabulario.json` y `etiquetas.json`: Artefactos de vectorización y mapeo de clases para inferencia.
* `requirements.txt`: Dependencias necesarias para el despliegue en la nube.
