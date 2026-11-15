# 🚖 Predicción de Demanda y Precios Dinámicos en Sevilla (*Dynamic Pricing*)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sevilla-dynamic-pricing-ml.streamlit.app)

Sistema *end-to-end* de Ciencia de Datos y Machine Learning diseñado para modelar y predecir tarifas dinámicas de VTC/Taxi en **Sevilla (2025–2026)**, capturando el impacto de grandes eventos locales (**Semana Santa** y **Feria de Abril**), franjas horarias, conectividad entre distritos y condiciones meteorológicas.

🌐 **Aplicación Web Interactiva en vivo:** [sevilla-dynamic-pricing-ml.streamlit.app](https://sevilla-dynamic-pricing-ml.streamlit.app)

---

## 🎯 Objetivos y Arquitectura del Proyecto

1. **Simulación Estocástica de Movilidad Urbana:** Generación de **50.000 trayectos** realistas entre 7 puntos clave de Sevilla (*Casco Antiguo, Triana, Los Remedios, Nervión, Santa Justa, Macarena y Aeropuerto*), incorporando tarifas base, suplemento fijo aeroportuario y multiplicadores dinámicos por estacionalidad festiva y precipitaciones.
2. **Procesamiento Analítico Distribuido (`PySpark` & `Spark SQL`):** Consultas agregadas para cuantificar el incremento de tarifa media por evento (**1.19x** en días ordinarios frente a **1.93x** en Semana Santa y **2.09x** en Feria de Abril) y la redistribución espacial de la demanda hacia **Los Remedios** (>43 % en Feria) y **Casco Antiguo/Triana** (>55 % en Semana Santa).
3. **Visualización Estadística y Geoespacial (`Seaborn` & `Folium`):** Análisis de distribuciones tarifarias y mapeo interactivo sobre el callejero de Sevilla.
4. **Modelado Predictivo y Explicabilidad (`XGBoost` & `Scikit-Learn`):** Entrenamiento comparativo de tres algoritmos y análisis de *Feature Importance* para validar la coherencia económica de las predicciones.
5. **Despliegue en Producción (`Streamlit`):** Empaquetado del modelo ganador mediante `joblib` y despliegue continuo como aplicación web interactiva.

---

## 🏆 Comparativa de Modelos (*Benchmarking*)

Evaluación realizada sobre el conjunto de prueba (20 % de los datos no vistos):

| Modelo | MAE (€) | RMSE (€) | $R^2$ (%) |
| :--- | :---: | :---: | :---: |
| **Regresión Lineal (*Baseline*)** | 1,126 € | 1,923 € | 95,81 % |
| **Random Forest Regressor** | 0,476 € | 1,299 € | 98,09 % |
| **XGBoost Regressor (Seleccionado)** | **0,418 €** | **0,946 €** | **98,99 %** |

---

## 📊 Resultados Visuales

### Impacto de Eventos y Meteorología en las Tarifas
![Análisis de Eventos en Sevilla](analisis_sevilla_eventos.png)

### Explicabilidad del Modelo (*Feature Importance*)
![Importancia de Variables](importancia_variables_sevilla.png)

---

## 📁 Estructura del Repositorio

```text
sevilla-dynamic-pricing-ml/
├── 01_Sevilla_Dynamic_Pricing.ipynb   # Notebook completo (Simulación, PySpark, ML y Folium)
├── app.py                             # Código fuente de la aplicación web en Streamlit
├── modelo_sevilla_xgb.pkl             # Modelo XGBoost entrenado y serializado
├── requirements.txt                   # Dependencias del entorno de despliegue
├── analisis_sevilla_eventos.png       # Visualización estadística de tarifas y eventos
├── importancia_variables_sevilla.png  # Gráfico de Feature Importance
├── mapa_demanda_sevilla.html          # Mapa interactivo geoespacial generado con Folium
└── README.md                          # Documentación técnica del proyecto
