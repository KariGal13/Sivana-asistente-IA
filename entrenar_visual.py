# ==============================================================================
# ARCHIVO: entrenar_visual.py
# DESCRIPCIÓN: Entrena el clasificador visual de SIVANA usando ResNet50
#              (Transfer Learning) y calcula las 5 métricas solicitadas:
#              Accuracy, Precision, Recall, F1-Score y Matriz de Confusión.
# ==============================================================================

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Importamos las métricas de evaluación desde scikit-learn (como vimos en Clase 4)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ==============================================================================
# 1. CONFIGURACIÓN DE RUTAS Y PARÁMETROS
# ==============================================================================
# Esta línea obtiene la carpeta donde está guardado este script
BASE_DIR = Path(__file__).resolve().parent

# Carpeta donde deben estar las 23 subcarpetas de ejercicios de SIVANA
DATASET_DIR = BASE_DIR / "dataset_sivana"

# Carpetas para guardar el modelo entrenado y las gráficas de métricas
CARPETA_MODELOS = BASE_DIR / "modelos"
CARPETA_RESULTADOS = BASE_DIR / "resultados"
CARPETA_MODELOS.mkdir(exist_ok=True)
CARPETA_RESULTADOS.mkdir(exist_ok=True)

MODEL_PATH = CARPETA_MODELOS / "modelo_sivana_resnet50.keras"
CLASSES_PATH = CARPETA_MODELOS / "clases_sivana.json"
METRICAS_PATH = CARPETA_RESULTADOS / "metricas_visual.json"
MATRIZ_PATH = CARPETA_RESULTADOS / "matriz_confusion_visual.png"

# Tamaño estándar que espera ResNet50 (224x224 píxeles a color RGB)
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
SEED = 42

# Fijamos la semilla para que los resultados sean reproducibles
tf.keras.utils.set_random_seed(SEED)


def main():
    print("=== INICIANDO ENTRENAMIENTO VISUAL CON RESNET50 ===")

    # Verificamos que exista la carpeta dataset_sivana antes de intentar cargarla
    if not DATASET_DIR.exists():
        print(f"ERROR: No se encontró la carpeta {DATASET_DIR}")
        print("Coloca tu carpeta 'dataset_sivana' junto a este script antes de ejecutar.")
        return

    # ==========================================================================
    # 2. CARGAR Y DIVIDIR DATASET (PRIMERO DIVIDIR PARA EVITAR FUGA DE DATOS)
    # ==========================================================================
    # Cargamos 80% para entrenamiento
    train_ds = keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    # Cargamos 20% para validación/evaluación (datos que el modelo no memoriza)
    val_ds = keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Total de clases detectadas: {num_classes}")

    # Guardamos los nombres exactos de las clases en un JSON para que la API los lea
    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=4)

    # Optimizamos la lectura de imágenes en memoria
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds_opt = train_ds.prefetch(AUTOTUNE)
    val_ds_opt = val_ds.prefetch(AUTOTUNE)

    # ==========================================================================
    # 3. AUMENTO DE DATOS (DATA AUGMENTATION - SOLO EN ENTRENAMIENTO)
    # ==========================================================================
    # Como vimos en Clase 4 (Tema 8), las capas Random* de Keras solo se activan
    # cuando training=True (durante el entrenamiento) y se apagan al evaluar.
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    # ==========================================================================
    # 4. ARQUITECTURA CON RESNET50 (TRANSFER LEARNING)
    # ==========================================================================
    # Cargamos ResNet50 preentrenada con ImageNet sin su capa final de 1000 clases
    base_model = keras.applications.ResNet50(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    # Congelamos sus pesos para conservar lo que ya sabe detectar (bordes y formas)
    base_model.trainable = False

    # Construimos el modelo completo conectando entrada -> aumento -> preprocesamiento -> ResNet50 -> salida
    inputs = keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)

    # Esta función aplica el preprocesamiento oficial que espera ResNet50 (BGR y centrado)
    x = keras.applications.resnet50.preprocess_input(x)

    # Pasamos las imágenes por ResNet50 en modo inferencia (training=False)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs)

    # Compilamos el modelo con optimizador Adam
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # ==========================================================================
    # 5. CALLBACKS Y ENTRENAMIENTO
    # ==========================================================================
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=0.00001,
            verbose=1,
        ),
    ]

    print("\nIniciando entrenamiento con ResNet50...")
    model.fit(
        train_ds_opt,
        validation_data=val_ds_opt,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # ==========================================================================
    # 6. EVALUACIÓN CON LAS 5 MÉTRICAS SOLICITADAS
    # ==========================================================================
    print("\nCargando mejor modelo guardado para calcular las 5 métricas...")
    best_model = keras.models.load_model(MODEL_PATH)

    # Recolectación de todas las etiquetas reales y las predicciones del conjunto de validación
    y_true = []
    y_pred = []

    for imagenes, etiquetas_one_hot in val_ds_opt:
        predicciones = best_model.predict(imagenes, verbose=0)
        y_true.extend(np.argmax(etiquetas_one_hot.numpy(), axis=1))
        y_pred.extend(np.argmax(predicciones, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    #Aquí calculamos las métricas usando scikit-learn
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    matriz = confusion_matrix(y_true, y_pred)

    print("\n=== MÉTRICAS FINALES DEL CLASIFICADOR VISUAL (RESNET50) ===")
    print(f"1. Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"2. Precision: {prec:.4f}")
    print(f"3. Recall   : {rec:.4f}")
    print(f"4. F1-Score : {f1:.4f}")
    print("\nReporte detallado por clase:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    #Se guardan las métricas en un archivo JSON
    resumen = {
        "arquitectura": "ResNet50",
        "num_clases": num_classes,
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
    }
    with open(METRICAS_PATH, "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=4)

    # 5. Dibujamos y guardamos la Matriz de Confusión
    plt.figure(figsize=(14, 12))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    #Puras etiquetas
    plt.title("Matriz de Confusión - Clasificador Visual SIVANA (ResNet50)")
    plt.xlabel("Ejercicio Predicho")
    plt.ylabel("Ejercicio Real")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(MATRIZ_PATH, dpi=200)
    plt.close()

    print(f"\nModelo guardado en: {MODEL_PATH}")
    print(f"Matriz de confusión guardada en: {MATRIZ_PATH}")
    print(f"Métricas guardadas en: {METRICAS_PATH}")


if __name__ == "__main__":
    # Esta línea ejecuta la función main() definida en la línea 53
    main()
