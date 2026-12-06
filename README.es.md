# Análisis con aprendizaje automático

[English](README.md) · **Español**

Dos análisis completos con pandas y scikit-learn: segmentación de clientes con aprendizaje no supervisado y diagnóstico médico con clasificadores supervisados. Se pone el foco en el razonamiento detrás de cada decisión (preprocesado, elección de hiperparámetros, evaluación de los modelos) y no solo en el código.

## 1. Segmentación de clientes (`01_customer_segmentation.ipynb`)

**Problema.** Encontrar grupos de clientes de un centro comercial a partir de sus ingresos anuales y su puntuación de gasto (200 clientes).

**Enfoque.**
- Análisis exploratorio de las variables numéricas y categóricas.
- Escalado min–max, ya que k-means se basa en distancias y ambas variables deben tener el mismo peso.
- Número de clusters elegido con tres criterios: el método del codo, el índice silhouette y el índice de Davies–Bouldin.
- Comparación de k-means con clustering jerárquico aglomerativo (enlace de Ward).

**Resultados.** Los tres criterios coinciden en $k = 5$, con un silhouette de 0.56. Los dos algoritmos encuentran los mismos cinco perfiles de clientes: un grupo medio, ingresos altos con gasto alto, ingresos altos con gasto bajo, ingresos bajos con gasto alto e ingresos bajos con gasto bajo.

![Segmentos de clientes](figures/customer_segments.png)

## 2. Diagnóstico de dolor lumbar (`02_back_pain_classification.ipynb`)

**Problema.** Clasificar a 310 pacientes como `Abnormal` o `Normal` a partir de 12 medidas biomecánicas de la columna y la pelvis. Las clases están desequilibradas (68 % / 32 %).

**Enfoque.**
- Equilibrio de clases, correlaciones con la variable objetivo y separabilidad por pares de variables.
- Árbol de decisión (criterio de entropía), con `min_samples_split` ajustado mediante curvas de validación, y análisis de su estructura y de la importancia de las variables.
- k-NN y perceptrón multicapa sobre datos estandarizados, ajustando de la misma forma el número de vecinos y el coeficiente de regularización $L_2$.
- Validación cruzada en 10 particiones, con precisión, exhaustividad y F1 promediados por clase, el informe por clase y la matriz de confusión.

**Resultados** (validación cruzada en 10 particiones):

| Modelo | Accuracy | Precisión | Exhaustividad | F1 |
|---|---:|---:|---:|---:|
| Árbol de decisión (`min_samples_split = 55`) | 0.826 | 0.827 | 0.790 | 0.794 |
| k-NN ($k = 21$) | 0.771 | 0.793 | 0.739 | 0.738 |
| MLP ($\alpha = 1$) | 0.803 | 0.812 | 0.784 | 0.783 |

El árbol de decisión es el que mejor funciona y, además, el más fácil de interpretar. La mayor parte de la información está en un único umbral sobre `degree_spondylolisthesis`: solo con esa pregunta, el árbol ya clasifica bien el 77.7 % del conjunto de entrenamiento. La clase `Normal` es la más difícil (exhaustividad de 0.69), porque muchos pacientes sanos se solapan con casos patológicos leves.

## Ejecución

```bash
pip install -r requirements.txt
jupyter notebook
```

Los datos están en `data/`. Los notebooks se guardan con sus resultados, así que se pueden leer directamente en GitHub.

## Contexto

Basado en prácticas de la asignatura de Inteligencia Artificial II del Doble Grado en Matemáticas e Ingeniería Informática de la Universidad Complutense de Madrid. Los datos son los conjuntos públicos *Mall Customers* y *Lower Back Pain Symptoms*.
