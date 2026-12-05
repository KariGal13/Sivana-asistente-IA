# ==============================================================================
# ARCHIVO: api_sivana.py
# DESCRIPCIÓN: API REST hecha con Flask para comunicar los servicios de inferencia
#              (Chatbot NLP, Clasificador Visual y Agente Híbrido) con la app web
#              en Streamlit. Incluye monitoreo y manejo de errores.
# ==============================================================================

import json
import logging
import time
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image

# Importamos nuestro Agente Híbrido desde agente_sivana.py
from agente_sivana import AgenteHibridoSIVANA

# ==============================================================================
# 1. INICIALIZACIÓN DE FLASK, LOGS Y AGENTE
# ==============================================================================
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
CARPETA_LOGS = BASE_DIR / "logs"
CARPETA_LOGS.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(CARPETA_LOGS / "api_flask.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("API_SIVANA")

# Instanciamos el agente una sola vez al arrancar el servidor para que sea rápido
agente = AgenteHibridoSIVANA()

# Contadores simples para monitoreo básico del servicio
ESTADISTICAS = {
    "inicio_servidor": time.strftime("%Y-%m-%d %H:%M:%S"),
    "peticiones_totales": 0,
    "errores_totales": 0,
}


# ==============================================================================
# 2. ENDPOINT DE MONITOREO Y SALUD (/health)
# ==============================================================================
@app.route("/health", methods=["GET"])
def health():
    """Devuelve el estado actual de la API y si los modelos están cargados."""
    return jsonify(
        {
            "estado": "activo",
            "nlp_listo": agente.modelo_nlp is not None,
            "visual_listo": agente.modelo_visual is not None,
            "clases_visuales": len(agente.clases_visuales),
            "estadisticas": ESTADISTICAS,
        }
    ), 200


# ==============================================================================
# 3. ENDPOINT DEL CHATBOT NLP (/chat)
# ==============================================================================
@app.route("/chat", methods=["POST"])
def chat():
    """Recibe un JSON con {'mensaje': '...'} y devuelve la intención y respuesta."""
    ESTADISTICAS["peticiones_totales"] += 1
    try:
        datos = request.get_json(silent=True) or {}
        mensaje = datos.get("mensaje", "")

        if not mensaje.strip():
            return jsonify({"error": "El campo 'mensaje' es obligatorio."}), 400

        # Esta línea llama al método decidir_y_responder() de agente_sivana.py
        respuesta = agente.decidir_y_responder(mensaje=mensaje)
        return jsonify(respuesta), 200

    except Exception as error:
        ESTADISTICAS["errores_totales"] += 1
        logger.error(f"Error en /chat: {error}")
        return jsonify({"error": "Error interno al procesar el mensaje."}), 500


# ==============================================================================
# 4. ENDPOINT DEL CLASIFICADOR VISUAL (/clasificar)
# ==============================================================================
@app.route("/clasificar", methods=["POST"])
def clasificar():
    """Recibe un archivo de imagen ('imagen') y devuelve el ejercicio detectado."""
    ESTADISTICAS["peticiones_totales"] += 1
    try:
        if "imagen" not in request.files:
            return jsonify({"error": "No se envió ningún archivo en el campo 'imagen'."}), 400

        archivo = request.files["imagen"]
        imagen_pil = Image.open(archivo.stream)

        # Esta línea llama al agente en modo visual
        respuesta = agente.decidir_y_responder(imagen_pil=imagen_pil)
        return jsonify(respuesta), 200

    except Exception as error:
        ESTADISTICAS["errores_totales"] += 1
        logger.error(f"Error en /clasificar: {error}")
        return jsonify({"error": f"No se pudo procesar la imagen: {error}"}), 500


# ==============================================================================
# 5. ENDPOINT INTEGRADO DEL AGENTE MULTIMODAL (/agente)
# ==============================================================================
@app.route("/agente", methods=["POST"])
def endpoint_agente():
    """
    Endpoint principal unificado: acepta texto (form-data 'mensaje'),
    imagen (form-data 'imagen') o ambos al mismo tiempo.
    """
    ESTADISTICAS["peticiones_totales"] += 1
    try:
        mensaje = request.form.get("mensaje", "")
        imagen_pil = None

        if "imagen" in request.files and request.files["imagen"].filename != "":
            imagen_pil = Image.open(request.files["imagen"].stream)

        if not mensaje.strip() and imagen_pil is None:
            return jsonify({"error": "Debes enviar al menos un mensaje o una imagen."}), 400

        respuesta = agente.decidir_y_responder(mensaje=mensaje, imagen_pil=imagen_pil)
        return jsonify(respuesta), 200

    except Exception as error:
        ESTADISTICAS["errores_totales"] += 1
        logger.error(f"Error en /agente: {error}")
        return jsonify({"error": f"Error en el agente multimodal: {error}"}), 500


# ==============================================================================
# 6. ENDPOINT DE MÉTRICAS GUARDADAS (/metricas)
# ==============================================================================
@app.route("/metricas", methods=["GET"])
def metricas():
    """Devuelve las métricas JSON generadas por entrenar_nlp.py y entrenar_visual.py."""
    res_dir = BASE_DIR / "resultados"
    salida = {}

    for nombre, archivo in [("nlp", "metricas_nlp.json"), ("visual", "metricas_visual.json")]:
        ruta = res_dir / archivo
        if ruta.exists():
            with open(ruta, "r", encoding="utf-8") as f:
                salida[nombre] = json.load(f)
        else:
            salida[nombre] = None

    return jsonify(salida), 200


if __name__ == "__main__":
    # Ejecutamos el servidor Flask en el puerto 5000 (listo para Cloudflare Tunnel)
    logger.info("Iniciando API REST de SIVANA en http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
