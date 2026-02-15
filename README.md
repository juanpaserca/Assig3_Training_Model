# 🏆 MASINA - GPR Gold Prediction Agent

**Model-based Agent with Supervised Intelligence for Natural Assessment**

**Autores:** Jaime Gomez - Juan Pablo Serna | 2026

---

## 📋 Descripción

Este proyecto implementa un agente de **Gaussian Process Regression (GPR)** para la predicción espacial de ley de oro (Au g/t) en depósitos minerales. El modelo utiliza un kernel Matérn (ν=2.5) optimizado para capturar la continuidad espacial típica de variables geológicas.

### Características principales:
- ✅ Generación de datos sintéticos realistas con clusters y hotspots
- ✅ Modelo GPR con kernel Matérn(ν=2.5) + WhiteKernel
- ✅ Baseline comparativo: Vecino Más Cercano (k=1)
- ✅ Cálculo de probabilidad P(Au > cutoff)
- ✅ Validación cruzada 5-fold
- ✅ Experimento de adaptación (60% → 90% datos)
- ✅ Visualizaciones de mapas de predicción

---

## 🚀 Instalación

### Requisitos
- Python 3.8+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

### Instalación de dependencias

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## 📁 Estructura del Proyecto

```
Assig_3/
├── agente_oro_gpr.py           # Script principal (CLI)
├── agente_oro_gpr_colab.ipynb  # Notebook para Google Colab
├── README.md                   # Este archivo
└── outputs/                    # Carpeta de resultados
    ├── synthetic_gold_2d_samples.csv
    ├── gold_2d_predictions_grid.csv
    ├── report.md
    └── *.png                   # Visualizaciones
```

---

## 💻 Uso

### Opción 1: Script Python (CLI)

```bash
# Ejecución básica
python agente_oro_gpr.py

# Sin mostrar gráficos (para servidores)
python agente_oro_gpr.py --no_show

# Personalizar parámetros
python agente_oro_gpr.py --n_samples 300 --seed 42 --cutoff 2.5 --nx 100 --ny 80
```

#### Parámetros disponibles:

| Parámetro | Default | Descripción |
|-----------|---------|-------------|
| `--n_samples` | 200 | Número de muestras sintéticas |
| `--seed` | 10 | Semilla aleatoria |
| `--cutoff` | 3.0 | Ley de corte (g/t) |
| `--nx` | 90 | Puntos en X para grilla |
| `--ny` | 70 | Puntos en Y para grilla |
| `--test_size` | 0.2 | Proporción de test |
| `--out_dir` | outputs | Directorio de salida |
| `--no_plots` | False | Deshabilitar generación de plots |
| `--no_cv` | False | Deshabilitar validación cruzada |
| `--no_show` | False | No mostrar gráficos (guardar solo) |

### Opción 2: Google Colab

1. Abre el archivo `agente_oro_gpr_colab.ipynb` en Google Colab
2. Ejecuta las celdas secuencialmente
3. Modifica los parámetros en la celda de configuración si lo deseas

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/juanpaserca/Assig3_Training_Model/blob/main/agente_oro_gpr_colab.ipynb)

---

## 📊 Resultados Típicos

### Comparación de Modelos

| Modelo | MAE (g/t) | RMSE (g/t) |
|--------|-----------|------------|
| **GPR (Matérn ν=2.5)** | ~1.47 | ~2.93 |
| Vecino Más Cercano (k=1) | ~2.89 | ~5.08 |

**GPR supera al baseline por ~49% en MAE**

### Métricas de Validación Cruzada
- CV MAE: ~0.50 ± 0.09
- CV RMSE: ~0.63 ± 0.10

---

## 🔬 Metodología

### Kernel GPR
```
k(x, x') = σ² · Matérn(ν=2.5, l) + WhiteKernel(σ_n²)
```

Donde:
- **Matérn(ν=2.5)**: Suavidad intermedia, ideal para variables geológicas
- **WhiteKernel**: Modela el ruido (efecto pepita/nugget)
- **σ²**: Varianza de la señal
- **l**: Longitud de escala (correlación espacial)

### Transformación Log-Normal
Los valores de Au se transforman logarítmicamente para manejar la distribución típicamente sesgada de leyes de oro.

---

## 📈 Visualizaciones Generadas

1. **Mapa de Muestras**: Ubicación y ley de las muestras
2. **Mapa GPR**: Predicción media de Au (g/t)
3. **Mapa de Probabilidad**: P(Au > cutoff) con contorno al 50%
4. **Mapa Vecino Más Cercano**: Interpolación baseline
5. **Comparación GPR vs NN**: Vista lado a lado

---

## 📝 Licencia

Este proyecto fue desarrollado para fines académicos.

---

## 🤝 Contribuciones

Para contribuir al proyecto:
1. Fork el repositorio
2. Crea una rama (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -m 'Add nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

---

## 📧 Contacto

- **Jaime Gomez**
- **Juan Pablo Serna**

Universidad | 2026
