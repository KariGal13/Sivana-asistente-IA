# ==============================================================================
# ARCHIVO: entrenar_nlp.py
# DESCRIPCIÓN: Entrena y evalúa el clasificador de intenciones del chatbot SIVANA
#              usando TF-IDF + Naive Bayes y SVM (como vimos en Clase 3).
#              Además guarda el mejor modelo y genera las 5 métricas pedidas.
# ==============================================================================

# Importamos librerías básicas para manejar rutas, tablas y guardar modelos
from pathlib import Path
import json
import re
import unicodedata
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Importamos las herramientas de scikit-learn para texto, modelos y métricas
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS Y SEMILLA
# ==============================================================================
# Esta línea obtiene la carpeta donde está guardado este archivo .py
BASE_DIR = Path(__file__).resolve().parent

# Aquí definimos dónde está nuestro archivo CSV con las frases etiquetadas
RUTA_DATASET = BASE_DIR / "dataset_intenciones.csv"

# Aquí definimos dónde se guardarán el vectorizador, el modelo y los resultados
CARPETA_MODELOS = BASE_DIR / "modelos"
CARPETA_RESULTADOS = BASE_DIR / "resultados"
CARPETA_MODELOS.mkdir(exist_ok=True)
CARPETA_RESULTADOS.mkdir(exist_ok=True)

RUTA_VECTORIZADOR = CARPETA_MODELOS / "vectorizador_tfidf.pkl"
RUTA_MODELO_NLP = CARPETA_MODELOS / "modelo_intenciones.pkl"
RUTA_METRICAS_NLP = CARPETA_RESULTADOS / "metricas_nlp.json"
RUTA_MATRIZ_NLP = CARPETA_RESULTADOS / "matriz_confusion_nlp.png"

# Fijamos una semilla para que la división entrenamiento/prueba siempre sea igual
SEMILLA = 42


# ==============================================================================
# 2. FUNCIÓN DE PREPROCESAMIENTO DE TEXTO (LIMPIEZA)
# ==============================================================================
def limpiar_texto(texto):
    """
    Limpia una frase antes de convertirla a números con TF-IDF.
    Esta función será llamada tanto al entrenar como en la API cuando escriba una clienta.
    """
    # Convertimos todo a minúsculas para que "Hola" y "hola" sean iguales
    texto = str(texto).lower().strip()

    # Quitamos acentos usando unicodedata (NFKD separa la letra de su acento)
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join([c for c in texto if not unicodedata.combining(c)])

    # Quitamos letras repetidas seguidas (ej. "holaaaa" -> "hola")
    texto = re.sub(r"(.)\1+", r"\1", texto)

    # Dejamos solo letras, números y espacios (quitamos signos ¿?¡!.,)
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)

    # Quitamos espacios dobles o extras
    texto = re.sub(r"\s+", " ", texto).strip()

    return texto


# ==============================================================================
# 3. BLOQUE PRINCIPAL DE ENTRENAMIENTO Y EVALUACIÓN
# ==============================================================================
def main():
    print("=== INICIANDO ENTRENAMIENTO NLP DE SIVANA ===")

    # Paso 1: Cargamos el archivo CSV con nuestras frases etiquetadas
    # Esta línea lee el archivo dataset_intenciones.csv usando pandas
    df = pd.read_csv(RUTA_DATASET)
    print(f"Total de frases cargadas: {len(df)}")
    print(f"Total de intenciones distintas: {df['intencion'].nunique()}")

    # Paso 2: Aplicamos la función limpiar_texto() definida en la línea 53 a toda la columna 'texto'
    df["texto_limpio"] = df["texto"].apply(limpiar_texto)

    # Paso 3: Dividimos los datos en entrenamiento (75%) y prueba (25%)
    # Usamos stratify=df["intencion"] para que todas las intenciones tengan ejemplos en ambos grupos
    X_train, X_test, y_train, y_test = train_test_split(
        df["texto_limpio"],
        df["intencion"],
        test_size=0.25,
        random_state=SEMILLA,
        stratify=df["intencion"],
    )
    print(f"Frases para entrenamiento: {len(X_train)} | Frases para prueba: {len(X_test)}")

    # Paso 4: Vectorización con TF-IDF (1 y 2 palabras juntas: ngram_range=(1, 2))
    # IMPORTANTE: Hacemos fit_transform solo en X_train para evitar fuga de datos
    vectorizador = TfidfVectorizer(ngram_range=(1, 2))
    X_train_vec = vectorizador.fit_transform(X_train)
    X_test_vec = vectorizador.transform(X_test)
    print(f"Tamaño del vocabulario TF-IDF: {len(vectorizador.vocabulary_)} términos")

    # Paso 5: Entrenamos y comparamos dos modelos vistos en clase: Naive Bayes y SVM
    modelos = {
        "Naive Bayes (MultinomialNB)": MultinomialNB(),
        "SVM Lineal (LinearSVC)": LinearSVC(random_state=SEMILLA),
    }

    mejor_nombre = None
    mejor_modelo = None
    mejor_f1 = -1.0
    comparacion = {}

    for nombre, modelo in modelos.items():
        # Esta línea entrena el modelo con los textos vectorizados de entrenamiento
        modelo.fit(X_train_vec, y_train)

        # Esta línea predice las intenciones sobre el conjunto de prueba que nunca vio
        y_pred = modelo.predict(X_test_vec)

        # Calculamos las métricas principales (promedio weighted por si alguna clase varía)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        comparacion[nombre] = {
            "accuracy": round(float(acc), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
        }

        print(f"\n--- Resultados de {nombre} ---")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-Score : {f1:.4f}")

        # Guardamos el modelo que obtenga mayor F1-Score
        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_nombre = nombre
            mejor_modelo = modelo

    print(f"\n>>> Mejor modelo seleccionado: {mejor_nombre} (F1 = {mejor_f1:.4f})")

    # Paso 6: Reporte detallado y Matriz de Confusión del mejor modelo
    y_pred_mejor = mejor_modelo.predict(X_test_vec)
    etiquetas = sorted(df["intencion"].unique())
    matriz = confusion_matrix(y_test, y_pred_mejor, labels=etiquetas)

    print("\nReporte por intención:")
    print(classification_report(y_test, y_pred_mejor, zero_division=0))

    # Dibujamos y guardamos la matriz de confusión como imagen PNG
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=etiquetas,
        yticklabels=etiquetas,
    )
    plt.title(f"Matriz de Confusión - Chatbot SIVANA ({mejor_nombre})")
    plt.xlabel("Intención Predicha")
    plt.ylabel("Intención Real")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(RUTA_MATRIZ_NLP, dpi=200)
    plt.close()
    print(f"Gráfica guardada en: {RUTA_MATRIZ_NLP}")

    # Paso 7: Guardamos el vectorizador y el mejor modelo para que la API Flask los use
    # Esta acción guarda los archivos .pkl que luego cargará agente_sivana.py
    joblib.dump(vectorizador, RUTA_VECTORIZADOR)
    joblib.dump(mejor_modelo, RUTA_MODELO_NLP)

    resumen = {
        "total_frases": int(len(df)),
        "total_intenciones": int(len(etiquetas)),
        "intenciones": etiquetas,
        "mejor_modelo": mejor_nombre,
        "comparacion_modelos": comparacion,
    }
    with open(RUTA_METRICAS_NLP, "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=4)

    print(f"Modelo guardado en: {RUTA_MODELO_NLP}")
    print(f"Métricas guardadas en: {RUTA_METRICAS_NLP}")


if __name__ == "__main__":
    # Esta línea ejecuta la función main() definida en la línea 76 cuando corremos el archivo
    main()
