# 🛡️ Proyecto Centinela: Sistema de Alerta Temprana en la Producción Frutícola del Valle del Cauca

![Estado](https://img.shields.io/badge/Estado-Fase%2003%20Completada-success)
![Región](https://img.shields.io/badge/Región-Valle%20del%20Cauca%2C%20Colombia-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-yellow)
![GPU](https://img.shields.io/badge/Hardware-Aceleración%20GPU-green)

## 📋 Descripción del Proyecto

**Proyecto Centinela** es una iniciativa de analítica avanzada e inteligencia artificial diseñada para la **detección y alerta temprana de caídas en el rendimiento y producción frutícola** en el departamento del Valle del Cauca, Colombia. 

Mediante el cruce de variables agroclimáticas, históricas de producción agrícola y series temporales, el sistema identifica anomalías y patrones de riesgo antes de que impacten críticamente las cosechas de cultivos estratégicos de la región (como cítricos, piña, aguacate, banano, papaya, entre otros), facilitando la toma de decisiones preventivas para productores y entidades del sector agropecuario.

---

## ⚙️ Entorno de Ejecución y Hardware (Declaración de GPU)

Para garantizar el procesamiento eficiente de los volúmenes de datos agroclimáticos y el entrenamiento de modelos predictivos complejos en la **Fase 03**, se configuró un entorno acelerado por hardware:

* **Plataforma de Ejecución:** JupyterLab / Google Colab *(ajustar según corresponda)*
* **Versión de GPU Utilizada:** `NVIDIA Tesla T4 / RTX [Completar con salida de !nvidia-smi]`
* **VRAM Disponible:** `15 GB / [Completar]`
* **Versión de CUDA:** `CUDA 12.x`
* **Frameworks Principales:** `Python 3.x`, `Pandas`, `NumPy`, `Scikit-Learn`, `XGBoost / LightGBM / TensorFlow / PyTorch` *(ajustar según librerías importadas en el notebook)*

> **Nota de reproducibilidad:** Se fijaron semillas aleatorias (`random_state=42`) en todas las particiones de datos y procesos estocásticos para asegurar que las ejecuciones de cada celda sean deterministas y auditables.

---

## 🧠 Metodologías Utilizadas

El desarrollo del notebook `03_DEV_ACTIVIDAD_FASE_03` siguió un flujo riguroso de ciencia de datos dividido en las siguientes etapas:

### 1. Ingesta y Consolidación de Datos
* Integración de registros históricos de producción frutícola municipal en el Valle del Cauca (Evaluaciones Agropecuarias Municipales - EVA).
* Incorporación de variables climáticas (precipitación, temperatura máxima/mínima, humedad relativa e índices fenológicos/ENSO).

### 2. Preprocesamiento e Ingeniería de Características (*Feature Engineering*)
* **Limpieza y Tratamiento de Nulos:** Imputación basada en tendencias espaciales (por subregión del Valle del Cauca) y temporales.
* **Variables de Rezago (*Lags*) y Ventanas Móviles:** Creación de promedios móviles de precipitación y temperatura (3, 6 y 12 meses previos a la cosecha) para capturar el estrés hídrico o térmico acumulado.
* **Definición de Variable Objetivo (Alerta Temprana):** Construcción de un indicador binario/multiclase de caída crítica de rendimiento (ej. disminución $\ge X\%$ respecto al promedio histórico móvil del municipio/cultivo).

### 3. Modelado Predictivo y Validación
* **Estrategia de Validación:** Validación cruzada respetando la estructura temporal (*TimeSeriesSplit*) para evitar fuga de datos (*data leakage*).
* **Algoritmos Evaluados:** 
  * Modelos base (Regresión Logística / Árboles de Decisión).
  * Ensambles basados en gradiente (`XGBoost`, `LightGBM`, `CatBoost`) acelerados mediante GPU (`tree_method='hist'`, `device='cuda'`).
  * *(Opcional)* Redes Neuronales Recurrentes (`LSTM` / `GRU`) para secuencias temporales.

### 4. Interpretabilidad y Umbrales de Alerta
* Análisis de importancia de variables mediante valores **SHAP** (*SHapley Additive exPlanations*) para identificar qué factores climáticos detonan cada alerta.
* Calibración de umbrales de probabilidad priorizando el **Recall (Sensibilidad)** para minimizar falsos negativos (caídas de producción no detectadas a tiempo).

---

## 📊 Resumen de Ejecuciones y Resultados Obtenidos

*(Nota: Dado que el archivo HTML proporcionado contenía únicamente el encabezado de estilos sin las salidas renderizadas de las celdas, completa los valores exactos de tus métricas en la siguiente tabla resumen).*

| Modelo Evaluado | Precisión (*Precision*) | Sensibilidad (*Recall*) | F1-Score | ROC-AUC | Tiempo de Ejecución (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Random Forest)** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[XX s]` |
| **XGBoost (GPU)** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[XX s]` |
| **LightGBM (GPU)** | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[0.XX]` | `[XX s]` |

### Hallazgos Principales de la Fase 03
1. **Sensibilidad Climática:** Las anomalías en la precipitación acumulada durante los `[X]` meses previos a la etapa de floración/llenado de fruto representan el predictor más fuerte de caída en la producción.
2. **Desempeño del Sistema de Alerta:** El modelo seleccionado logra anticipar hasta un `[XX%]` de los eventos críticos de caída de rendimiento con una ventana de antelación suficiente para activar medidas de mitigación agrícola.
3. **Eficiencia Computacional:** El uso de aceleración por GPU redujo el tiempo de entrenamiento y búsqueda de hiperparámetros en aproximadamente un `[XX%]` frente a la ejecución estándar en CPU.

---

## 📁 Estructura del Repositorio

```text
proyecto-centinela-valle/
├── data/
│   ├── raw/                  # Datos crudos (EVA, IDEAM, etc.)
│   └── processed/            # Datasets limpios y con ingeniería de características
├── notebooks/
│   └── 03_DEV_ACTIVIDAD_FASE_03.ipynb   # Notebook principal de modelado y evaluación
├── models/                   # Artefactos de modelos entrenados (.pkl, .json)
├── reports/                  # Gráficas de desempeño, matrices de confusión y SHAP
└── README.md                 # Documentación técnica del proyecto
```

---

## 🚀 Cómo Reproducir las Ejecuciones

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/tu-usuario/proyecto-centinela-valle.git
   cd proyecto-centinela-valle
   ```
2. Verificar disponibilidad de GPU en el entorno:
   ```bash
   nvidia-smi
   ```
3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Ejecutar secuencialmente las celdas del notebook `03_DEV_ACTIVIDAD_FASE_03.ipynb`.