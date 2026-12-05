# ==============================================================================
# ARCHIVO: app_sivana.py
# DESCRIPCIÓN: Interfaz web desarrollada en Streamlit para SIVANA Studio.
#              Se comunica con la API REST de Flask (local o vía Cloudflare Tunnel)
#              para ofrecer el chatbot, el clasificador visual y monitoreo.
# ==============================================================================

import os
import requests
import streamlit as st
from PIL import Image

# ==============================================================================
# 1. CONFIGURACIÓN DE LA PÁGINA Y ESTILO (UX PARA SIVANA STUDIO)
# ==============================================================================
st.set_page_config(
    page_title="SIVANA Studio | Asistente Inteligente",
    page_icon="✨",
    layout="wide",
)

# Definimos la URL de la API Flask: primero busca en Secrets de Streamlit Cloud,
# si no existe, debo usar localhost:5000 para pruebas en nuestra computadora.
try:
    API_URL_DEFAULT = st.secrets["API_URL"]
except Exception:
    API_URL_DEFAULT = os.getenv("API_URL", "http://127.0.0.1:5000")

#============================================================================
# 2. BARRA LATERAL: CONEXIÓN Y MONITOREO DEL SISTEMA
# ==============================================================================
with st.sidebar:
    if os.path.exists("logo_sivana.jpg"):
        st.image("logo_sivana.jpg", width=160)
    st.title("SIVANA Studio")
    st.caption("Asistente Multimodal de IA")
    st.divider()
    st.info(
        "✨ *SIVANA nace del lazo, la fuerza y la complicidad de tres mujeres: una madre y dos hijas "
        "que creamos un refugio de luz y transformación, es el espacio donde el movimiento, el ritmo "
        "y el entrenamiento físico de alta, media o baja intensidad se convierte en un ritual de "
        "reconexión profunda.*"
    )

    # Permitimos cambiar la URL de la API (útil para pegar el enlace de Cloudflare Tunnel)
    api_url = st.text_input("URL de la API Flask:", value=API_URL_DEFAULT).rstrip("/")

    st.subheader("Estado del sistema")
    try:
        # Esta línea consulta el endpoint /health de api_sivana.py
        resp_health = requests.get(f"{api_url}/health", timeout=4)
        if resp_health.status_code == 200:
            datos_salud = resp_health.json()
            st.success("API conectada")
            st.write(f"- Módulo NLP: {'Listo' if datos_salud.get('nlp_listo') else 'Pendiente'}")
            st.write(f"- Módulo Visual: {'Listo' if datos_salud.get('visual_listo') else 'Pendiente'}")
            stats = datos_salud.get("estadisticas", {})
            st.write(f"- Peticiones atendidas: {stats.get('peticiones_totales', 0)}")
            st.write(f"- Errores registrados: {stats.get('errores_totales', 0)}")
        else:
            st.warning(f"API respondió con código {resp_health.status_code}")
    except Exception:
        st.error("Sin conexión con la API Flask")
        st.info("Inicia `python api_sivana.py` o verifica tu URL de Cloudflare Tunnel.")


# ==============================================================================
# 3. ENCABEZADO Y PESTAÑAS PRINCIPALES
# ==============================================================================
st.title("SIVANA Studio — Asistente Inteligente")
st.write(
    "Resuelve dudas sobre clases, paquetes y horarios, o sube una fotografía de ejercicio "
    "para identificar la postura y recibir recomendaciones personalizadas."
)

tab_chat, tab_visual, tab_multi = st.tabs(
    ["Chatbot de Atención", "Clasificador de Ejercicios", "Consulta Multimodal (Agente)"]
)

# ==============================================================================
# PESTAÑA 1: CHATBOT DE ATENCIÓN (NLP)
# ==============================================================================
with tab_chat:
    st.subheader("Pregúntale a SIVANA")

    # Guardamos el historial del chat en la sesión de Streamlit
    if "mensajes" not in st.session_state:
        st.session_state.mensajes = [
            {
                "role": "assistant",
                "content": "¡Hola! Soy el asistente de SIVANA. Pregúntame sobre paquetes, horarios, ubicación o tipos de clase.",
            }
        ]

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pregunta = st.chat_input("Escribe tu duda aquí (ej. ¿Cuál es el precio de 10 clases?)")
    if pregunta:
        st.session_state.mensajes.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            try:
                # Esta línea llama al endpoint /chat de nuestra API en Flask
                res = requests.post(f"{api_url}/chat", json={"mensaje": pregunta}, timeout=10)
                if res.status_code == 200:
                    data = res.json()
                    texto_resp = data.get("respuesta_integrada", "Sin respuesta.")
                    intencion = data.get("nlp", {}).get("intencion", "desconocida")
                    latencia = data.get("latencia_ms", 0)

                    st.markdown(texto_resp)
                    st.caption(f"Intención detectada: `{intencion}` | Latencia: {latencia} ms")
                    st.session_state.mensajes.append({"role": "assistant", "content": texto_resp})
                else:
                    st.error("Ocurrió un error al consultar el chatbot.")
            except Exception as e:
                st.error(f"No se pudo conectar con la API: {e}")


# ==============================================================================
# PESTAÑA 2: CLASIFICADOR VISUAL DE EJERCICIOS (RESNET50)
# ==============================================================================
with tab_visual:
    st.subheader("Identificador Visual de Ejercicios")
    archivo_img = st.file_uploader(
        "Sube una fotografía del ejercicio",
        type=["jpg", "jpeg", "png", "webp"],
        key="uploader_visual",
    )

    if archivo_img is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            imagen_vista = Image.open(archivo_img)
            st.image(imagen_vista, caption="Imagen cargada", use_container_width=True)

        with col2:
            if st.button("Analizar ejercicio", type="primary"):
                with st.spinner("Analizando postura con ResNet50..."):
                    try:
                        # Reiniciamos el puntero del archivo y lo enviamos a /clasificar
                        archivo_img.seek(0)
                        files = {"imagen": (archivo_img.name, archivo_img.getvalue(), archivo_img.type)}
                        res = requests.post(f"{api_url}/clasificar", files=files, timeout=20)

                        if res.status_code == 200:
                            data = res.json()
                            vis = data.get("visual", {})
                            if "error" in vis:
                                st.error(vis["error"])
                            else:
                                st.success(f"Ejercicio: **{vis['ejercicio']}**")
                                st.metric("Confianza del modelo", f"{vis['confianza']}%")
                                st.write("**Recomendación del Agente:**", vis["recomendacion_agente"])

                                if vis.get("advertencia"):
                                    st.warning(vis["advertencia"])

                                st.write("**Top 3 probabilidades:**")
                                for item in vis.get("top_3", []):
                                    st.progress(min(int(item["confianza"]), 100), text=f"{item['ejercicio']}: {item['confianza']}%")
                        else:
                            st.error("Error al clasificar la imagen en la API.")
                    except Exception as e:
                        st.error(f"Error de conexión: {e}")


# ==============================================================================
# PESTAÑA 3: CONSULTA MULTIMODAL INTEGRADA (/agente)
# ==============================================================================
with tab_multi:
    st.subheader("Agente Híbrido (Texto + Imagen al mismo tiempo)")
    st.write("Puedes escribir una duda y adjuntar una foto en la misma consulta.")

    msg_multi = st.text_input("Tu pregunta (opcional):", placeholder="Ej. ¿En qué clase hacen este ejercicio y cuánto cuesta?")
    img_multi = st.file_uploader("Tu imagen (opcional):", type=["jpg", "jpeg", "png", "webp"], key="uploader_multi")

    if st.button("Enviar al Agente SIVANA"):
        if not msg_multi.strip() and img_multi is None:
            st.warning("Escribe una pregunta o sube una imagen para continuar.")
        else:
            with st.spinner("Coordinando módulos del Agente Híbrido..."):
                try:
                    data_form = {"mensaje": msg_multi}
                    files_form = {}
                    if img_multi is not None:
                        img_multi.seek(0)
                        files_form["imagen"] = (img_multi.name, img_multi.getvalue(), img_multi.type)

                    # Esta línea llama al endpoint unificado /agente de api_sivana.py
                    res = requests.post(f"{api_url}/agente", data=data_form, files=files_form, timeout=20)
                    if res.status_code == 200:
                        data = res.json()
                        st.markdown(data.get("respuesta_integrada", ""))
                        st.caption(f"Modo activado: `{data.get('modo')}` | Tiempo de respuesta: {data.get('latencia_ms')} ms")
                    else:
                        st.error("La API devolvió un error al procesar la consulta multimodal.")
                except Exception as e:
                    st.error(f"No se pudo conectar con la API: {e}")
