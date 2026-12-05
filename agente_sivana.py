# ==============================================================================
# ARCHIVO: agente_sivana.py
# DESCRIPCIÓN: Implementa el Agente Inteligente Híbrido de SIVANA.
#              Combina reglas reactivas (validación de seguridad, políticas del
#              estudio y detección de doble/múltiple intención) con modelos
#              entrenados (NLP TF-IDF + SVM/Naive Bayes y Visión ResNet50).
# ==============================================================================

import json
import logging
import random
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

# Importamos la misma función limpiar_texto() de entrenar_nlp.py para no repetir código
from entrenar_nlp import limpiar_texto

# ==============================================================================
# 1. CONFIGURACIÓN DE LOGGING (MONITOREO BÁSICO)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
CARPETA_LOGS = BASE_DIR / "logs"
CARPETA_LOGS.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(CARPETA_LOGS / "sivana_agente.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("AgenteSIVANA")


# ==============================================================================
# 2. BASE DE CONOCIMIENTO DE SIVANA (DATOS OFICIALES DEL ESTUDIO)
# ==============================================================================
TABLA_PAQUETES = pd.DataFrame(
    {
        "Paquete": [
            "Clase prueba",
            "Clase personalizada",
            "5 clases",
            "10 clases",
            "15 clases",
            "20 clases",
            "25 clases",
        ],
        "Precio": ["$190", "$320", "$1,450", "$2,500", "$3,450", "$4,200", "$4,750"],
        "Por clase": ["$190", "$320", "$290", "$250", "$230", "$210", "$190"],
        "Vigencia": [
            "12 días",
            "Sin vigencia",
            "30 días",
            "30 días",
            "30 días",
            "45 días",
            "60 días",
        ],
    }
)

# Diccionario con las respuestas exactas para cada intención del chatbot
RESPUESTAS_ESTUDIO = {
    "saludo": [
        "¡Hola! Bienvenida a SIVANA Studio. ¿En qué te puedo ayudar hoy?",
        "¡Qué gusto saludarte! Soy el asistente de SIVANA, ¿qué duda tienes?",
    ],
    "despedida": [
        "¡Nos vemos pronto en SIVANA Studio! Ten un excelente día.",
        "Estoy para servirte. ¡Que disfrutes mucho tu entrenamiento!",
    ],
    "informacion": (
        "Claro, manejamos paquetes grupales y clases personalizadas:\n\n"
        "| Paquete | Precio | Vigencia |\n"
        "| :--- | :---: | :---: |\n"
        "| Clase prueba | $190 | 12 días |\n"
        "| Clase personalizada | $320 | Sin vigencia |\n"
        "| 5 clases | $1,450 | 30 días |\n"
        "| 10 clases | $2,500 | 30 días |\n"
        "| 15 clases | $3,450 | 30 días |\n"
        "| 20 clases | $4,200 | 45 días |\n"
        "| 25 clases | $4,750 | 60 días |"
    ),
    "horarios": (
        "Los horarios que manejamos van por bloques (cada clase dura 1 hora):\n"
        "- Mañana: 7:00 a.m. a 10:00 a.m.\n"
        "- Mediodía: 11:00 a.m. a 1:00 p.m.\n"
        "- Tarde: 6:00 p.m. a 8:00 p.m."
    ),
    "ubicacion": (
        "Nos encontramos en:\n"
        "Av. de Las Fuentes 680, Jardines del Pedregal, Álvaro Obregón, 01900 Ciudad de México, CDMX."
    ),
    "bano": "Contamos con baño propio dentro del establecimiento para nuestras clientas.",
    "ducha": "Por el momento no contamos con regaderas en el establecimiento, una disculpa.",
    "estacionamiento": (
        "Contamos con estacionamiento dentro del establecimiento y, a partir de las 9:00 a.m., "
        "tenemos servicio de valet parking."
    ),
    "tipo": (
        "Las clases con las que contamos en SIVANA son:\n"
        "- Booty lab\n- Sculpt body\n- Power beat\n- Upper, core & sweat\n- Flow & core\n- Mom & baby"
    ),
    "intensidad": (
        "Todas nuestras clases cuentan con adaptación de los ejercicios en intensidad alta o baja, "
        "por lo que puedes asistir aunque seas principiante."
    ),
    "booty": (
        "Booty lab es una clase enfocada en piernas y glúteos que combina fuerza, resistencia "
        "y técnicas de activación muscular para desafiar todo el tren inferior."
    ),
    "sculpt": (
        "Sculpt body es una clase de cuerpo completo que combina ejercicios de resistencia con pesos ligeros, "
        "movimientos dinámicos e intervalos explosivos para fortalecer todos los grupos musculares."
    ),
    "power": (
        "Power beat es una clase de alta energía con intervalos de cardio, movimientos explosivos "
        "y ejercicios funcionales al ritmo de la música."
    ),
    "flow": (
        "Flow & Core es una clase de menor impacto que combina movilidad, estabilidad, control corporal "
        "y fortalecimiento abdominal para mejorar la postura."
    ),
    "upper": (
        "Upper, core & sweat es una clase dinámica que combina resistencia con pesos ligeros, "
        "abdomen e intervalos de cardio para fortalecer el tren superior."
    ),
    "mom": (
        "Mom & baby es una clase funcional postparto que incorpora el peso de tu bebé de forma segura "
        "(apta para bebés de hasta 18 meses usando fular o portabebé ergonómico)."
    ),
    "cancelacion": (
        "Puedes cancelar o reagendar tu clase sin costo respetando nuestra ventana de cancelación "
        "previa al inicio de la sesión; si tienes un imprevisto, avísanos por este medio o en recepción."
    ),
}

# Palabras clave de respaldo (recuperadas de SIVANA1.py) para asegurar la doble intención
PALABRAS_RESPALDO = {
    "saludo": ["hola", "buenos dias", "buenas tardes", "buenas noches", "holi", "saludos"],
    "informacion": ["precio", "costo", "paquete", "vale", "cuesta", "mensual", "promocion", "personalizada", "personalizado"],
    "horarios": ["hora", "horario", "manana", "tarde", "abren", "cierran", "sabado"],
    "ubicacion": ["ubicacion", "direccion", "calle", "pedregal", "donde estan", "donde queda", "donde se encuentran", "como llego"],
    "bano": ["bano", "sanitario", "wc", "lavabo", "tocador"],
    "ducha": ["ducha", "regadera", "banar", "vestidor"],
    "estacionamiento": ["estacionamiento", "parking", "valet", "coche", "aparcamiento"],
    "cancelacion": ["cancelacion", "cancelar", "cancelo", "reagendar"],
    "tipo": ["tipo", "variedad", "disciplina", "cuales clases", "que clases", "hay clases"],
    "intensidad": ["intensidad", "principiante", "experiencia", "pesada", "nivel"],
    "booty": ["booty", "gluteo", "pierna", "inferior"],
    "sculpt": ["sculpt", "body", "cuerpo completo", "todo el cuerpo"],
    "power": ["power", "beat", "cardio"],
    "flow": ["flow", "abdomen", "movilidad", "postura", "core"],
    "upper": ["upper", "sweat", "hombro", "espalda", "brazo", "superior", "superior", "arriba", "bicep", "tricep", "pecho"],
    "mom": ["mom", "baby", "bebe", "mama", "postparto", "bby"],
}

# Diccionario de recomendaciones del agente según el ejercicio detectado en la foto
RECOMENDACIONES_EJERCICIO = {
    "Desplante búlgara": "Ideal para fuerza unilateral de pierna y glúteo. Complementa muy bien con la clase Booty lab.",
    "Desplantes": "Excelente ejercicio base para tren inferior. Lo trabajamos en Booty lab y Sculpt body.",
    "Patada con liga": "Enfocado en activación de glúteo mayor. Muy presente en nuestras sesiones de Booty lab.",
    "Patada lateral con liga": "Trabaja glúteo medio y estabilidad de cadera. Lo encuentras en Booty lab y Flow & core.",
    "Puentes": "Fortalece glúteos e isquiotibiales sin impacto lumbar. Clave en Booty lab y Mom & baby.",
    "Sentadilla": "Movimiento fundamental de fuerza para pierna y core. Presente en Booty lab y Sculpt body.",
    "Sentadilla isométrica": "Trabaja resistencia muscular sostenida. Frecuente en Booty lab y Power beat.",
    "Sentadilla lateral": "Mejora movilidad de cadera y aductores. Ideal para Flow & core y Sculpt body.",
    "Sentadilla sumo": "Enfatiza aductores y glúteos. Muy utilizada en Booty lab.",
    "Step up": "Trabaja potencia y equilibrio unilateral. Lo practicamos en Power beat y Booty lab.",
    "Bicep curl alternado": "Aísla bíceps con control postural. Parte de Upper, core & sweat y Sculpt body.",
    "Copa tricep": "Enfocado en la parte posterior del brazo. Lo trabajamos en Upper, core & sweat.",
    "Fly": "Fortalece pecho y estabilidad de hombros. Se incluye en Upper, core & sweat.",
    "Frontales": "Trabaja deltoides anterior con pesos ligeros. Común en Sculpt body y Upper, core & sweat.",
    "Laterales": "Define hombros trabajando deltoides medio. Presente en Upper, core & sweat.",
    "Martillo bilateral": "Fortalece bíceps y antebrazo manteniendo muñeca neutra. En Upper, core & sweat.",
    "Patadas tricep": "Enfocado en tríceps; cuida mantener el torso firme y el codo pegado al cuerpo.",
    "Press hombro": "Movimiento de empuje vertical para tren superior. Clave en Upper, core & sweat.",
    "Push ups": "Ejercicio compuesto para pecho, hombro y core. Adaptable en intensidad en Power beat.",
    "Remo con banco": "Fortalece espalda alta con apoyo estable. Lo ves en Upper, core & sweat.",
    "Remo sin banco": "Trabaja espalda y exige mayor control abdominal. Presente en Sculpt body.",
    "Abs Talones": "Enfocado en oblicuos y control de zona media. Lo practicamos en Flow & core.",
    "Abs crunches": "Fortalece recto abdominal. Base de nuestras rutinas de Flow & core y Upper, core & sweat.",
}


# ==============================================================================
# 3. CLASE DEL AGENTE INTELIGENTE HÍBRIDO
# ==============================================================================
class AgenteHibridoSIVANA:
    """
    Agente Híbrido que coordina:
    - Capa Reactiva: validaciones rápidas, detección de salud/lesiones y reglas de doble intención.
    - Capa Deliberativa: decide si usar el modelo NLP, el modelo Visual (ResNet50)
      o combinar ambos cuando la usuaria envía texto + imagen.
    """

    def __init__(self):
        self.CARPETA_MODELOS = BASE_DIR / "modelos"
        self.vectorizador = None
        self.modelo_nlp = None
        self.modelo_visual = None
        self.clases_visuales = []

        # Llamamos a la función cargar_modelos() para tener todo listo en memoria
        self.cargar_modelos()

    def cargar_modelos(self):
        """Carga los modelos guardados en la carpeta modelos/ si existen."""
        ruta_vec = self.CARPETA_MODELOS / "vectorizador_tfidf.pkl"
        ruta_nlp = self.CARPETA_MODELOS / "modelo_intenciones.pkl"
        ruta_vis = self.CARPETA_MODELOS / "modelo_sivana_resnet50.keras"
        ruta_cls = self.CARPETA_MODELOS / "clases_sivana.json"

        # Fallback por si todavía existe el modelo anterior en la raíz
        if not ruta_vis.exists() and (BASE_DIR / "modelo_sivana.keras").exists():
            ruta_vis = BASE_DIR / "modelo_sivana.keras"

        # 1. Cargar módulo NLP (TF-IDF + Naive Bayes/SVM)
        if ruta_vec.exists() and ruta_nlp.exists():
            self.vectorizador = joblib.load(ruta_vec)
            self.modelo_nlp = joblib.load(ruta_nlp)
            logger.info("Módulo NLP cargado correctamente.")
        else:
            logger.warning("No se encontraron los archivos del modelo NLP. Ejecuta entrenar_nlp.py primero.")

        # 2. Cargar módulo Visual (ResNet50)
        if ruta_vis.exists() and ruta_cls.exists():
            try:
                from tensorflow import keras
                self.modelo_visual = keras.models.load_model(ruta_vis)
                with open(ruta_cls, "r", encoding="utf-8") as f:
                    self.clases_visuales = json.load(f)
                logger.info(f"Módulo Visual cargado ({len(self.clases_visuales)} clases).")
            except Exception as e:
                logger.error(f"Error al cargar el modelo visual: {e}")
        else:
            logger.warning("No se encontró el modelo visual o clases_sivana.json. Ejecuta entrenar_visual.py.")

    # --------------------------------------------------------------------------
    # CAPA REACTIVA: Reglas rápidas y seguridad
    # --------------------------------------------------------------------------
    def regla_reactiva_seguridad(self, texto):
        """Si la usuaria menciona dolor agudo o lesión, responde de inmediato con precaución."""
        palabras_alerta = ["dolor", "lesion", "lastime", "embarazo", "cirugia", "mareo"]
        texto_limpio = limpiar_texto(texto)
        for palabra in palabras_alerta:
            if palabra in texto_limpio:
                return (
                    "Nota de seguridad SIVANA: Si presentas dolor, una lesión reciente o estás en "
                    "embarazo/postparto, te recomendamos consultarlo con tu médico antes de entrenar "
                    "y avisar a tu coach al llegar para adaptar cada ejercicio."
                )
        return None

    # --------------------------------------------------------------------------
    # SUBMÓDULO NLP HÍBRIDO: Soporta doble o múltiple intención
    # --------------------------------------------------------------------------
    def procesar_texto(self, mensaje):
        """
        Limpia el mensaje, lo divide si trae múltiples preguntas (ej. 'precio y horario'),
        predice con TF-IDF + SVM/Naive Bayes y refuerza con reglas de respaldo.
        """
        if not mensaje or not mensaje.strip():
            return {"intencion": "vacio", "respuesta": "Por favor escribe una pregunta para poder ayudarte."}

        # Paso 1: Revisamos primero las reglas reactivas de seguridad
        alerta = self.regla_reactiva_seguridad(mensaje)

        # Paso 2: Si el modelo NLP está cargado, predecimos las intenciones
        if self.vectorizador is None or self.modelo_nlp is None:
            return {
                "intencion": "sin_modelo",
                "respuesta": "El modelo de lenguaje aún no está entrenado. Ejecuta entrenar_nlp.py.",
            }

        # Esta línea llama a limpiar_texto() importada en la línea 20
        texto_limpio = limpiar_texto(mensaje)
        if not texto_limpio:
            return {
                "intencion": "no_entendido",
                "respuesta": "No logré entender tu mensaje, ¿podrías escribirlo con otras palabras?",
            }

        # Dividimos la frase si trae conectores como "y", "e", "ademas", "tambien" o comas/signos
        fragmentos = re.split(r"\s+(?:y|e|ademas|tambien)\s+|[?¿,]+", mensaje.lower())
        fragmentos = [limpiar_texto(f) for f in fragmentos if limpiar_texto(f)]
        if not fragmentos:
            fragmentos = [texto_limpio]

        # Guardamos todas las intenciones detectadas sin repetir
        intenciones_detectadas = []

        # 2A. Primero revisamos coincidencias explícitas en PALABRAS_RESPALDO (capa reactiva)
        palabras_msg = texto_limpio.split()
        for intencion_clave, lista_palabras in PALABRAS_RESPALDO.items():
            for p in lista_palabras:
                if p in texto_limpio or any(pal.startswith(p) for pal in palabras_msg):
                    if intencion_clave not in intenciones_detectadas:
                        intenciones_detectadas.append(intencion_clave)
                    break

        # 2B. Si no hubo coincidencia explícita o hay varios fragmentos, usamos el modelo TF-IDF + SVM/NB
        if not intenciones_detectadas:
            for frag in fragmentos:
                vector = self.vectorizador.transform([frag])
                pred = self.modelo_nlp.predict(vector)[0]
                if pred not in intenciones_detectadas:
                    intenciones_detectadas.append(pred)

        # Si se detectó saludo, lo ponemos siempre al principio de la lista
        if "saludo" in intenciones_detectadas:
            intenciones_detectadas.remove("saludo")
            intenciones_detectadas.insert(0, "saludo")

        # Construimos la respuesta uniendo todos los bloques detectados en orden
        bloques_respuesta = []
        for intencion in intenciones_detectadas:
            texto_resp = RESPUESTAS_ESTUDIO.get(intencion)
            if isinstance(texto_resp, list):
                texto_resp = random.choice(texto_resp)
            if texto_resp:
                bloques_respuesta.append(texto_resp)

        respuesta_final = "\n\n".join(bloques_respuesta) if bloques_respuesta else (
            "Puedo ayudarte con horarios, precios, ubicación y clases."
        )

        if alerta:
            respuesta_final = f"{alerta}\n\n{respuesta_final}"

        return {
            "intencion": ", ".join(intenciones_detectadas),
            "texto_limpio": texto_limpio,
            "respuesta": respuesta_final,
        }

    # --------------------------------------------------------------------------
    # SUBMÓDULO VISUAL: Clasificar imagen de ejercicio
    # --------------------------------------------------------------------------
    def procesar_imagen(self, imagen_pil):
        """Recibe una imagen PIL, la ajusta a 224x224 y devuelve el ejercicio predicho."""
        if self.modelo_visual is None or not self.clases_visuales:
            return {
                "error": "El modelo visual no está cargado. Asegúrate de tener modelo_sivana_resnet50.keras y clases_sivana.json."
            }

        # Corregimos orientación EXIF y convertimos a RGB 224x224
        imagen = ImageOps.exif_transpose(imagen_pil).convert("RGB").resize((224, 224))
        arreglo = np.asarray(imagen, dtype=np.float32)
        arreglo = np.expand_dims(arreglo, axis=0)

        # El modelo ya incluye su capa de preprocesamiento interno (ResNet50 o Rescaling)
        predicciones = self.modelo_visual.predict(arreglo, verbose=0)[0]
        indice_ganador = int(np.argmax(predicciones))
        ejercicio = self.clases_visuales[indice_ganador]
        confianza = round(float(predicciones[indice_ganador]) * 100, 2)

        # Top 3 ejercicios más probables para dar mayor transparencia a la usuaria
        top_indices = np.argsort(predicciones)[::-1][:3]
        top_3 = [
            {"ejercicio": self.clases_visuales[i], "confianza": round(float(predicciones[i]) * 100, 2)}
            for i in top_indices
        ]

        # Buscamos la recomendación del agente para ese ejercicio
        recomendacion = RECOMENDACIONES_EJERCICIO.get(
            ejercicio,
            "Ejercicio identificado. Recuerda mantener una postura controlada y consultar a tu coach si tienes dudas.",
        )

        # Capa reactiva: si la confianza es baja (< 60%), advertimos que puede haber confusión visual
        advertencia = None
        if confianza < 60.0:
            advertencia = (
                "La confianza de la imagen es moderada. Te sugiero tomar la foto de perfil o con "
                "mejor iluminación para distinguir posturas similares (ej. remo vs. patada de tríceps)."
            )

        return {
            "ejercicio": ejercicio,
            "confianza": confianza,
            "top_3": top_3,
            "recomendacion_agente": recomendacion,
            "advertencia": advertencia,
        }

    # --------------------------------------------------------------------------
    # CAPA DELIBERATIVA: Coordinador multimodal (Texto + Imagen)
    # --------------------------------------------------------------------------
    def decidir_y_responder(self, mensaje=None, imagen_pil=None):
        """
        Esta función es el cerebro del Agente Híbrido:
        decide qué módulos activar según lo que envíe la usuaria y combina la respuesta.
        """
        inicio = time.time()
        resultado = {"modo": "", "latencia_ms": 0}

        tiene_texto = bool(mensaje and mensaje.strip())
        tiene_imagen = imagen_pil is not None

        if tiene_texto and tiene_imagen:
            # Modo Multimodal: combina respuesta del chatbot + análisis visual
            resultado["modo"] = "multimodal"
            res_texto = self.procesar_texto(mensaje)
            res_imagen = self.procesar_imagen(imagen_pil)
            resultado["nlp"] = res_texto
            resultado["visual"] = res_imagen
            if "error" not in res_imagen:
                resultado["respuesta_integrada"] = (
                    f"**Sobre tu pregunta:**\n{res_texto['respuesta']}\n\n"
                    f"**Sobre tu imagen:** Detecté **{res_imagen['ejercicio']}** "
                    f"({res_imagen['confianza']}% de confianza). {res_imagen['recomendacion_agente']}"
                )
            else:
                resultado["respuesta_integrada"] = res_texto["respuesta"]

        elif tiene_imagen:
            # Modo Solo Visual
            resultado["modo"] = "visual"
            res_imagen = self.procesar_imagen(imagen_pil)
            resultado["visual"] = res_imagen
            if "error" not in res_imagen:
                resultado["respuesta_integrada"] = (
                    f"Ejercicio identificado: **{res_imagen['ejercicio']}** "
                    f"({res_imagen['confianza']}% de confianza).\n{res_imagen['recomendacion_agente']}"
                )
            else:
                resultado["respuesta_integrada"] = res_imagen["error"]

        elif tiene_texto:
            # Modo Solo Texto (Chatbot)
            resultado["modo"] = "texto"
            res_texto = self.procesar_texto(mensaje)
            resultado["nlp"] = res_texto
            resultado["respuesta_integrada"] = res_texto["respuesta"]

        else:
            resultado["modo"] = "vacio"
            resultado["respuesta_integrada"] = "Envía un mensaje de texto, una imagen de ejercicio o ambos."

        resultado["latencia_ms"] = round((time.time() - inicio) * 1000, 2)
        logger.info(f"Agente ejecutado | modo={resultado['modo']} | latencia={resultado['latencia_ms']} ms")
        return resultado