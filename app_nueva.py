import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(page_title="Andes Retail: Explorador & Clasificador", layout="wide")

# Diccionario global de Perfiles de Negocio
perfiles_negocio = {
    0: {
        "Etiqueta": "VIP / Champions",
        "Descripción": "Clientes con la mayor antigüedad, bajo tiempo de inactividad (recencia muy baja), máxima frecuencia de compra y el ticket de gasto promedio más alto del portafolio. Además, registran niveles sobresalientes de satisfacción.",
        "Estrategia": "Programa de fidelización exclusivo (Tier Platinum), invitaciones a eventos VIP, adelanto de colecciones de su categoría favorita y atención prioritaria para asegurar su retención absoluta."
    },
    1: {
        "Etiqueta": "En Riesgo de Churn",
        "Descripción": "Clientes que llevan inactivos mucho tiempo (recencia promedio alta > 190 días), con satisfacción promedio baja y un gasto/frecuencia moderados. Representan una clara señal de desconexión con la marca.",
        "Estrategia": "Campaña agresiva de reactivación vía email/SMS con cupones de descuento personalizados del 20-30% para su categoría favorita, encuestas cortas para identificar la causa de su insatisfacción y canales directos de soporte."
    },
    2: {
        "Etiqueta": "Nuevos Prospectos",
        "Descripción": "Clientes con muy baja antigüedad en la plataforma (< 5 meses), bajo gasto y baja frecuencia, pero que reportan una satisfacción saludable. Están en fase de exploración de la marca.",
        "Estrategia": "Campañas de onboarding digital. Oferta de segunda compra (cross-selling) con incentivos acumulables, guías de uso o recomendaciones personalizadas basadas en su canal principal de contacto."
    },
    3: {
        "Etiqueta": "Clientes Fieles en Crecimiento",
        "Descripción": "Segmento más grande de la base de datos. Clientes consolidados, con buena frecuencia, gasto intermedio-alto y excelente nivel de satisfacción. Son consistentes en sus visitas y compras.",
        "Estrategia": "Incentivos de recompra recurrentes a través de programas de puntos acumulables (cashback), venta cruzada inteligente y ofertas exclusivas de 'compras recurrentes' para incrementar progresivamente su ticket promedio."
    }
}

# Cargar los componentes del modelo
@st.cache_resource
def load_model_assets():
    try:
        modelo = joblib.load('modelo.joblib')
        encoder = joblib.load('encoder.joblib')
        imputer = joblib.load('imputer.joblib')
        return modelo, encoder, imputer
    except Exception as e:
        st.error(f"Error al cargar los componentes .joblib del modelo: {e}")
        return None, None, None

# Cargar los datos históricos segmentados
@st.cache_data
def load_historical_data():
    try:
        df = pd.read_csv('andes_retail_segmentado.csv')
        return df
    except Exception as e:
        st.warning("No se encontró el dataset segmentado localmente. Generando datos simulados para la visualización...")
        # Generación de datos simulados estructurados
        dummy_data = pd.DataFrame({
            'CustomerID': [f'CLI-{10000+i}' for i in range(200)],
            'Pais': np.random.choice(['Perú', 'Chile', 'Colombia', 'México', 'Argentina'], size=200),
            'Categoria_Favorita': np.random.choice(['Salud y Belleza', 'Hogar y Decoración', 'Moda y Accesorios', 'Deportes', 'Tecnología'], size=200),
            'Canal_Principal': np.random.choice(['App Móvil', 'Web Desktop', 'Social Commerce'], size=200),
            'Antiguedad_Meses': np.random.randint(1, 60, size=200),
            'Recencia_Dias': np.random.randint(0, 365, size=200),
            'Frecuencia_Compras': np.random.randint(1, 50, size=200),
            'Gasto_Total_USD': np.random.uniform(10.0, 5000.0, size=200),
            'Articulos_Por_Orden': np.random.uniform(1.0, 10.0, size=200),
            'Descuento_Promedio_Pct': np.random.uniform(0.0, 35.0, size=200),
            'Puntaje_Satisfaccion': np.random.randint(1, 6, size=200),
            'Segmento': np.random.randint(0, 4, size=200)
        })
        return dummy_data

modelo, encoder, imputer = load_model_assets()
df_historico = load_historical_data()

# Asegurar que el perfil comercial esté mapeado en el DataFrame
if 'Perfil_Cliente' not in df_historico.columns:
    df_historico['Perfil_Cliente'] = df_historico['Segmento'].map(lambda x: perfiles_negocio.get(x, perfiles_negocio[3])['Etiqueta'])

# Título General de la App
st.title("🎯 Aplicación Ejecutiva: Análisis de Clientes Andes")
st.write("Esta herramienta interactiva permite realizar análisis de clústeres mediante visualizaciones personalizadas y clasificar nuevos clientes usando Machine Learning.")

st.markdown("--- ")

# ========================================== 
# REQUERIMIENTO 1: EXPLORACIÓN VISUAL CON EJES DINÁMICOS
# ==========================================
st.header("📈 1. Exploración Dinámica e Interactiva de Clústeres")
st.write("Selecciona las variables que deseas asignar a los ejes del gráfico para analizar de forma personalizada la separación espacial de los perfiles comerciales.")

# Columnas disponibles para graficar
num_cols_visualizacion = [
    'Antiguedad_Meses',
    'Recencia_Dias',
    'Frecuencia_Compras',
    'Gasto_Total_USD',
    'Articulos_Por_Orden',
    'Descuento_Promedio_Pct',
    'Puntaje_Satisfaccion'
]

col_visual1, col_visual2, col_visual3 = st.columns(3)
with col_visual1:
    eje_x = st.selectbox("Variable para el Eje X (Horizontal):", num_cols_visualizacion, index=3) # Por defecto: Gasto_Total_USD
with col_visual2:
    eje_y = st.selectbox("Variable para el Eje Y (Vertical):", num_cols_visualizacion, index=2) # Por defecto: Frecuencia_Compras
with col_visual3:
    tipo_grafico = st.radio("Estilo de Gráfico:", ["Dispersión 2D", "Dispersión 3D"], horizontal=True)

if tipo_grafico == "Dispersión 2D":
    fig = px.scatter(
        df_historico,
        x=eje_x,
        y=eje_y,
        color='Perfil_Cliente',
        hover_data=['CustomerID', 'Pais', 'Canal_Principal', 'Puntaje_Satisfaccion'],
        title=f"Gráfico 2D: {eje_x} vs. {eje_y}",
        labels={eje_x: eje_x.replace('_', ' '), eje_y: eje_y.replace('_', ' '), 'Perfil_Cliente': 'Perfil comercial'},
        opacity=0.85,
        height=600
    )
else:
    # Eje Z predeterminado en caso de visualización en 3D (ej. Antigüedad)
    eje_z = 'Antiguedad_Meses'
    fig = px.scatter_3d(
        df_historico,
        x=eje_x,
        y=eje_y,
        z=eje_z,
        color='Perfil_Cliente',
        hover_data=['CustomerID', 'Pais', 'Canal_Principal', 'Puntaje_Satisfaccion'],
        title=f"Gráfico 3D: {eje_x} vs. {eje_y} vs. {eje_z}",
        labels={eje_x: eje_x.replace('_', ' '), eje_y: eje_y.replace('_', ' '), eje_z: eje_z.replace('_', ' '), 'Perfil_Cliente': 'Perfil comercial'},
        opacity=0.85,
        height=700
    )

st.plotly_chart(fig, use_container_width=True)

st.markdown("--- ")

# ========================================== 
# REQUERIMIENTO 2: FORMULARIO DE CLASIFICACIÓN
# ==========================================
st.header("🔮 2. Clasificador en Tiempo Real de Nuevos Clientes")
st.write("Rellena el formulario interactivo con el perfil comercial o biométrico de un nuevo prospecto para predecir de forma inmediata a qué segmento pertenece.")

num_features = [
    'Antiguedad_Meses',
    'Recencia_Dias',
    'Frecuencia_Compras',
    'Gasto_Total_USD',
    'Articulos_Por_Orden',
    'Descuento_Promedio_Pct',
    'Puntaje_Satisfaccion'
]
cat_features = ['Pais', 'Categoria_Favorita', 'Canal_Principal']

if modelo is None:
    st.error("Los archivos serializados (.joblib) del modelo de Machine Learning no están disponibles localmente. Sube 'modelo.joblib', 'encoder.joblib' e 'imputer.joblib' al servidor para activar el formulario.")
else:
    with st.form("nuevo_cliente_form"):
        st.markdown("### Variables Numéricas de Comportamiento")
        col_form1, col_form2 = st.columns(2)
        with col_form1:
            input_antiguedad = st.slider("Antigüedad en la plataforma (Meses):", 1, 60, 12)
            input_recencia = st.slider("Recencia (Días inactivo desde su última compra):", 0, 365, 30)
            input_frecuencia = st.slider("Frecuencia de compra anual:", 1, 50, 6)
            input_gasto = st.number_input("Gasto Total acumulado del cliente (USD):", min_value=1.0, max_value=10000.0, value=550.0)
        with col_form2:
            input_articulos = st.slider("Artículos promedio adquiridos por orden:", 1.0, 15.0, 3.5, step=0.1)
            input_descuento = st.slider("Descuento Promedio recibido (%):", 0.0, 50.0, 12.0, step=0.5)
            input_satisfaccion = st.select_slider("Puntaje de Satisfacción reportado (1 al 5):", options=[1, 2, 3, 4, 5], value=4)
        
        st.markdown("### Variables Demográficas e Interacción")
        col_form3, col_form4, col_form5 = st.columns(3)
        with col_form3:
            input_pais = st.selectbox("País de residencia:", ["Perú", "Chile", "Colombia", "México", "Argentina"])
        with col_form4:
            input_categoria = st.selectbox("Categoría Favorita de compras:", ["Salud y Belleza", "Hogar y Decoración", "Moda y Accesorios", "Deportes", "Tecnología"])
        with col_form5:
            input_canal = st.selectbox("Canal principal de contacto:", ["App Móvil", "Web Desktop", "Social Commerce"])
        
        submit_button = st.form_submit_button(label="⚡ Clasificar y Generar Estrategia")
    
    if submit_button:
        try:
            # Construir DataFrame con una sola fila para predicción
            datos_nuevos = pd.DataFrame([{
                'Antiguedad_Meses': float(input_antiguedad),
                'Recencia_Dias': float(input_recencia),
                'Frecuencia_Compras': float(input_frecuencia),
                'Gasto_Total_USD': float(input_gasto),
                'Articulos_Por_Orden': float(input_articulos),
                'Descuento_Promedio_Pct': float(input_descuento),
                'Puntaje_Satisfaccion': float(input_satisfaccion),
                'Pais': input_pais,
                'Categoria_Favorita': input_categoria,
                'Canal_Principal': input_canal
            }])

            # 1. Imputación para control de errores robusto
            datos_nuevos[num_features] = imputer.transform(datos_nuevos[num_features])

            # 2. Escalamiento utilizando parámetros poblacionales originales para consistencia espacial
            means_dict = {
                'Antiguedad_Meses': 19.3, 'Recencia_Dias': 64.2, 'Frecuencia_Compras': 8.2,
                'Gasto_Total_USD': 853.4, 'Articulos_Por_Orden': 4.1, 'Descuento_Promedio_Pct': 12.8,
                'Puntaje_Satisfaccion': 3.9
            }
            stds_dict = {
                'Antiguedad_Meses': 11.2, 'Recencia_Dias': 58.1, 'Frecuencia_Compras': 6.4,
                'Gasto_Total_USD': 920.2, 'Articulos_Por_Orden': 2.3, 'Descuento_Promedio_Pct': 8.9,
                'Puntaje_Satisfaccion': 1.1
            }

            df_num_scaled = pd.DataFrame()
            for col in num_features:
                df_num_scaled[f"{col}_scaled"] = (datos_nuevos[col] - means_dict[col]) / stds_dict[col]

            # 3. Codificación One-Hot para las categóricas
            X_cat_encoded = encoder.transform(datos_nuevos[cat_features])
            columnas_categoricas_encoded = list(encoder.get_feature_names_out(cat_features))
            df_cat_encoded = pd.DataFrame(X_cat_encoded, columns=columnas_categoricas_encoded)

            # 4. Concatenación final alineada con el modelo
            df_input = pd.concat([df_num_scaled, df_cat_encoded], axis=1)
            columnas_modelo = [f"{c}_scaled" for c in num_features] + columnas_categoricas_encoded
            df_input = df_input[columnas_modelo]

            # 5. Ejecutar predicción con el clasificador K-Means
            cluster_predicho = modelo.predict(df_input.values)[0]
            info_cluster = perfiles_negocio[cluster_predicho]

            # 6. Mostrar Resultados de Negocio de manera elegante
            st.success(f"### Resultado: ¡Cliente Clasificado en el Clúster {cluster_predicho}!")
            
            col_res1, col_res2 = st.columns([1, 2])
            with col_res1:
                st.metric(label="Perfil Identificado", value=info_cluster['Etiqueta'])
            with col_res2:
                st.write(f"**Descripción del Perfil:** {info_cluster['Descripción']}")
            
            st.markdown("#### 🎯 Propuesta de Acción Comercial:")
            st.info(info_cluster['Estrategia'])
            
        except Exception as e:
            st.error(f"Ha ocurrido un error en el procesamiento de la simulación: {e}")
