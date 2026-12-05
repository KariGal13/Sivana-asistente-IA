# Proyecto Final SIVANA Studio

Proyecto de la materia **Desarrollo de aplicaciones con inteligencia artificial** (Maestría en IA - Tecmilenio).

Es una aplicación web para **SIVANA Studio** que junta dos partes:
1. **Chatbot de atención (`entrenar_nlp.py`):** Responde dudas de precios, horarios, ubicación y clases usando TF-IDF y Naive Bayes / SVM sobre `dataset_intenciones.csv`.
2. **Clasificador visual (`entrenar_visual.py`):** Identifica 23 ejercicios con ResNet50.

Ambos módulos se conectan con un agente híbrido (`agente_sivana.py`), una API en Flask (`api_sivana.py`) y la interfaz web en Streamlit (`app_sivana.py`).

## Cómo correrlo en local
1. Instalar librerías: `pip install -r requirements.txt`
2. Iniciar la API: `python api_sivana.py`
3. Iniciar la web: `streamlit run app_sivana.py`
