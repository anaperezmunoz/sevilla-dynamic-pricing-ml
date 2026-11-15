import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title='Dynamic Pricing Sevilla | IA', page_icon='🚖', layout='centered'
)

# Título y descripción
st.title('🚖 Predicción de Tarifas VTC/Taxi en Sevilla')
st.markdown(
    'Simulador interactivo basado en **XGBoost ($R^2 = 98,99\\%$)** entrenado'
    ' con 50.000 trayectos en Sevilla (2025–2026).'
)
st.divider()


# Cargar modelo empaquetado
@st.cache_resource
def cargar_modelo():
  return joblib.load('modelo_sevilla_xgb.pkl')


paquete = cargar_modelo()
modelo = paquete['modelo']
columnas_modelo = paquete['columnas']
distancias_base = paquete['distancias']

# Lista de barrios
barrios = [
    'Casco Antiguo',
    'Triana',
    'Los Remedios',
    'Nervión',
    'Santa Justa',
    'Macarena',
    'Aeropuerto',
]

# Interfaz de usuario en dos columnas
col1, col2 = st.columns(2)

with col1:
  origen = st.selectbox('📍 Barrio de Origen', barrios, index=3)  # Nervión
  evento = st.selectbox(
      '🎉 Calendario / Evento',
      ['Normal', 'Semana Santa', 'Feria de Abril'],
      index=2,
  )
  dia_texto = st.selectbox(
      '📅 Día de la semana',
      [
          'Lunes',
          'Martes',
          'Miércoles',
          'Jueves',
          'Viernes',
          'Sábado',
          'Domingo',
      ],
      index=1,
  )

with col2:
  destino = st.selectbox(
      '🏁 Barrio de Destino', barrios, index=2
  )  # Los Remedios
  hora = st.slider('🕒 Hora del trayecto (0-23h)', 0, 23, 1)
  lluvia_check = st.checkbox('🌧️ Está lloviendo en Sevilla', value=False)

temperatura = st.slider('🌡️ Temperatura exterior (°C)', 5, 42, 21)

# Mapeo de variables
dias_map = {
    'Lunes': 0,
    'Martes': 1,
    'Miércoles': 2,
    'Jueves': 3,
    'Viernes': 4,
    'Sábado': 5,
    'Domingo': 6,
}
mes_estimado = (
    4 if evento in ['Feria de Abril', 'Semana Santa'] else 10
)  # Abril para fiestas de primavera

if origen == destino:
  distancia = 1.8
else:
  par = (
      (origen, destino)
      if (origen, destino) in distancias_base
      else (destino, origen)
  )
  distancia = distancias_base[par]

# Botón de predicción
st.divider()
if st.button(
    '🔮 Calcular Tarifa Estimada', type='primary', use_container_width=True
):
  entrada = pd.DataFrame([{
      'mes': mes_estimado,
      'dia_semana': dias_map[dia_texto],
      'hora': hora,
      'evento': evento,
      'lluvia': 1 if lluvia_check else 0,
      'temperatura': float(temperatura),
      'origen': origen,
      'destino': destino,
      'distancia_km': distancia,
  }])

  entrada_encoded = pd.get_dummies(entrada).reindex(
      columns=columnas_modelo, fill_value=0
  )
  precio_predicho = modelo.predict(entrada_encoded)[0]

  # Calculamos tarifa normal de referencia para mostrar el impacto
  entrada_normal = entrada.copy()
  entrada_normal['evento'] = 'Normal'
  entrada_normal['lluvia'] = 0
  entrada_normal_enc = pd.get_dummies(entrada_normal).reindex(
      columns=columnas_modelo, fill_value=0
  )
  precio_ref = modelo.predict(entrada_normal_enc)[0]
  diferencia = precio_predicho - precio_ref

  c1, c2, c3 = st.columns(3)
  c1.metric('Tarifa Estimada IA', f'{precio_predicho:.2f} €')
  c2.metric('Distancia Aprox.', f'{distancia:.1f} km')
  c3.metric('Suplemento Evento/Clima', f'{diferencia:+.2f} €')

  if evento == 'Feria de Abril' and (
      origen == 'Los Remedios' or destino == 'Los Remedios'
  ):
    st.info(
        '💃 **Alta demanda detectada:** Trayecto conectado con el Real de la'
        ' Feria (Los Remedios).'
    )
  elif evento == 'Semana Santa' and (
      origen == 'Casco Antiguo' or destino == 'Casco Antiguo'
  ):
    st.info(
        '⛪ **Alta demanda detectada:** Zona de influencia de Carrera Oficial'
        ' (Casco Antiguo).'
    )
