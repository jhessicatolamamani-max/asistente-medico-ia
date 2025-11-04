import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import cargar_datos, generar_pacientes
from segmentador import segmentar
from clasificador import entrenar_clasificador
from faq import cargar_faq, responder_pregunta

st.set_page_config(page_title="Asistente Médico IA", layout="wide")
st.title("🩺 Asistente Inteligente para Centros de Salud")

menu = st.sidebar.radio("Selecciona una función", [
    "📁 Cargar datos",
    "🧪 Simular pacientes",
    "🔍 Segmentar pacientes",
    "📈 Visualización gráfica",
    "🧬 Clasificar pacientes",
    "❓ Preguntas médicas"
])

# 1. Cargar datos
if menu == "📁 Cargar datos":
    archivo = st.file_uploader("Sube tu archivo CSV", type=["csv"])
    if archivo:
        df = cargar_datos(archivo)
        st.session_state["df"] = df
        st.success("Datos cargados correctamente")
        st.write(df.head())

# 2. Simular pacientes
elif menu == "🧪 Simular pacientes":
    if st.button("Generar pacientes simulados"):
        df = generar_pacientes()
        st.session_state["df"] = df
        st.success("Pacientes simulados generados")
        st.write(df.head())

# 3. Segmentar pacientes
elif menu == "🔍 Segmentar pacientes":
    if "df" in st.session_state:
        df = st.session_state["df"]
        columnas = st.multiselect("Selecciona columnas para segmentar", df.select_dtypes('number').columns)
        if st.button("Segmentar"):
            df_seg, modelo = segmentar(df, columnas)
            st.session_state["df_seg"] = df_seg
            st.success("Segmentación completada")
            st.write(df_seg)
            csv = df_seg.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Descargar segmentación", csv, "segmentacion.csv", "text/csv")
    else:
        st.warning("Primero debes cargar o simular datos")

# 4. Visualización gráfica
elif menu == "📈 Visualización gráfica":
    if "df_seg" in st.session_state:
        df_seg = st.session_state["df_seg"]
        if 'grupo' in df_seg.columns and 'edad' in df_seg.columns and 'glucosa' in df_seg.columns:
            fig, ax = plt.subplots()
            sns.scatterplot(data=df_seg, x="edad", y="glucosa", hue="grupo", palette="Set2", s=100)
            ax.set_title("Segmentación por edad y glucosa")
            st.pyplot(fig)
        else:
            st.warning("Faltan columnas necesarias para graficar")
    else:
        st.warning("Primero debes segmentar los datos")

# 5. Clasificar pacientes
elif menu == "🧬 Clasificar pacientes":
    if "df" in st.session_state:
        df = st.session_state["df"]
        columnas = st.multiselect("Selecciona columnas para entrenar", df.select_dtypes('number').columns)
        etiqueta = st.selectbox("Selecciona la columna objetivo", df.columns)
        if st.button("Entrenar clasificador"):
            modelo = entrenar_clasificador(df, columnas, etiqueta)
            st.success("Clasificador entrenado correctamente")
    else:
        st.warning("Primero debes cargar o simular datos")

# 6. Preguntas médicas
elif menu == "❓ Preguntas médicas":
    base, preguntas, embeddings = cargar_faq()
    if "historial_preguntas" not in st.session_state:
        st.session_state["historial_preguntas"] = []

    pregunta = st.text_input("Escribe tu pregunta médica:")
    if st.button("Preguntar"):
        if pregunta:
            respuesta = responder_pregunta(pregunta, base, preguntas, embeddings)
            st.session_state["historial_preguntas"].append((pregunta, respuesta))

    for i, (preg, resp) in enumerate(reversed(st.session_state["historial_preguntas"])):
        st.write(f"**Pregunta {len(st.session_state['historial_preguntas']) - i}:** {preg}")
        st.write(f"🧠 {resp}")
