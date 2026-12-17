# Machine Learning


# Introducción al Machine Learning 

Conceptos fundamentales, aplicaciones, tipos de algoritmos y herramientas clave del **Machine Learning**.

---

## 1. Definición y Concepto
> *"Machine Learning es el subcampo de las ciencias de la computación y una rama de la Inteligencia Artificial, cuyo objetivo es simular el aprendizaje automático, gracias a modelos matemáticos, que nos sirven para detectar patrones en los datos y realizar predicciones."*

### Ejemplos Prácticos
* **Banca (Riesgo Crediticio):** Evaluación de variables históricas (dinero en cuenta, historial de impagos, situación laboral, estado civil y deudas) para predecir si un nuevo cliente será buen o mal pagador.
* **Consumo de Combustible (Modelado Matemático):** 
  * *Modelo simple:* Relación lineal entre distancia y gasolina consumida (`y = w₁x₁ + w₀`).
  * *Modelo multivariable:* Incorporación de nuevas variables (*features*) como tipo de coche, número de personas, equipaje y altura recorrida (`y = w₁x₁ + w₂x₂ + w₃x₃ + w₄x₄ + w₅x₅ + w₀`).

---

## 2. Aplicaciones por Sector

| Sector | Casos de Uso Principales |
| :--- | :--- |
| **Banca y Seguros** | Detección de fraude, anticipación al impago, productos personalizados. |
| **Marketing** | Comportamiento del cliente, análisis de sentimientos en campañas, experiencia de usuario. |
| **Retail y Logística** | Patrones de compra, anticipación de entregas/demandas, predicción de averías. |
| **Sector Salud** | Clasificadores de radiografías, predicción de enfermedades, gestión de saturación hospitalaria. |
| **Redes Sociales y Media** | Recomendadores de productos y contenido multimedia (ej. Netflix, Spotify). |
| **Mercados** | Detección de tendencias, anomalías y predicción en mercados energéticos y de valores. |

---

## 3. Tipos de Algoritmos de Machine Learning

### A. Aprendizaje Supervisado (*Supervised Learning*) - ~80% de los casos
Trabaja con **datos etiquetados**. El algoritmo aprende de un histórico de características (*features*) donde la variable objetivo (*target*) es conocida.
* **Regresión (Predicción de un número):** Proyección de ventas, estimación de parámetros para evitar averías.
* **Clasificación (Predicción de una clase/categoría):** Diagnóstico por imágenes médicas, análisis de texto en redes sociales, detección de *default* bancario.

### B. Aprendizaje No Supervisado (*Unsupervised Learning*)
Trabaja con **datos sin etiquetar**. No existe una variable objetivo previa; el algoritmo explora y encuentra patrones por sí mismo.
* **Clustering:** Agrupación por similitudes (segmentación de clientes, clasificación biológica).
* **Detección de anomalías:** Identificación de patrones atípicos (fraudes, intrusiones en red).
* **Reducción de dimensionalidad:** Técnicas previas a modelos supervisados para reducir el número de *features* y facilitar la visualización.

### C. Aprendizaje por Refuerzo (*Reinforcement Learning*)
Algoritmos (agentes) que aprenden interactuando con un entorno mediante un sistema de acciones, estados y recompensas.
* **Aplicaciones:** Conducción autónoma, navegación robótica, IA en videojuegos, recomendadores de noticias y Procesamiento de Lenguaje Natural (NLP).

---

## 4. Jerarquía: IA vs. Machine Learning vs. Deep Learning

* **Inteligencia Artificial (IA):** Conjunto de algoritmos que buscan imitar los comportamientos cognitivos del ser humano (chatbots, asistentes virtuales, reconocimiento de voz/imagen, vehículos autónomos).
* **Machine Learning (ML):** Rama de la IA centrada en modelos matemáticos y estadísticos que aprenden de los datos sin programación explícita de reglas. Se apoya en la intersección de Matemáticas/Estadística, Ciencias de la Computación y Conocimiento del Negocio (*Data Science*).
* **Deep Learning (DL):** Subconjunto del ML basado en redes neuronales artificiales multicapa inspiradas en el cerebro humano. Sobresale especialmente en tareas complejas como la visión artificial (*Computer Vision*).

---

## 5. Ejemplos Reales y Limitaciones Actuales

* **Casos de Éxito:**
  * *Asistentes y Chatbots:* Bots conversacionales para reservas de vuelos (ej. Skyscanner).
  * *Computer Vision:* Detección de vehículos en carretera y herramientas de accesibilidad para describir imágenes a personas con discapacidad visual.
  * *Robótica:* Desarrollo de robots avanzados como *Sophia* y *Handle* (Boston Dynamics).
* **Limitaciones y Retos:** Es una tecnología joven con margen de madurez. Existen precedentes de fallos importantes, como accidentes con sistemas de piloto automático (Tesla), sesgos aprendidos rápidamente por chatbots en redes sociales (*Microsoft Tay* en Twitter) o fallos de comprensión en asistentes de voz (Alexa).

---

## 6. Ecosistema de Tecnologías y Herramientas

* **Lenguajes y Entornos:** Python, R, Jupyter.
* **Manipulación de Datos y ML Clásico:** Pandas, NumPy, Scikit-learn.
* **Frameworks de Deep Learning:** TensorFlow, PyTorch, Keras.
* **Cloud Computing:** Google Cloud Platform (GCP), Amazon Web Services (AWS).
* **Visualización y BI:** Tableau, Google Data Studio, Google Sheets.








<hr>






# Machine Learning: Conceptos y Aprendizaje Supervisado

Conceptos esenciales sobre la creación, evaluación, optimización y validación de modelos de **Aprendizaje Supervisado** en Machine Learning.

---

## 1. ¿Qué es un Modelo de Machine Learning?
* **Definición:** Es un conjunto de fórmulas matemáticas (`f(x)`) que expresan relaciones y patrones entre variables, permitiendo estudiar comportamientos complejos y traducir relaciones de datos de la vida real a las matemáticas.
* **Funcionamiento:** A partir de un conjunto de datos de entrada (*inputs*), el modelo predice un resultado o salida (*output*).
* **Ejemplos de aplicación:**
  * Predicción de predisposición al cáncer de pulmón según edad, tabaquismo y enfermedades previas.
  * Evaluación de riesgo bancario (buen o mal pagador).
  * Recomendación de compra de productos según gustos y búsquedas en redes sociales.

---

## 2. Creación del Modelo y Terminología Clave
Para construir un modelo se necesita un **histórico de datos** que sirva de muestra para aprender patrones (de forma similar a como un alumno estudia ejercicios resueltos antes de un examen). Una vez entrenado, el modelo recibe casos nuevos y genera predicciones.

### Terminología Fundamental (`X` e `Y`)
* **Features (`X`):** Son todas las variables de entrada (*inputs*) utilizadas para alimentar el modelo (ej. *Fumador*, *Edad*).
* **Target (`Y`):** Es la variable objetivo a predecir, el *output* del modelo. Por norma general es una única variable, ya sea numérica o categórica (ej. *¿Ha tenido cáncer?*).

---

## 3. Evaluación y Selección del Mejor Modelo
A priori no sabemos qué algoritmo funcionará mejor con nuestros datos, por lo que aplicamos el **método científico**: probar varios modelos y quedarnos con aquel que **minimice los errores** de predicción (por ejemplo, comparando una regresión lineal con regresiones polinómicas de distintos grados).

### El Objetivo Real: Generalizar
* **El problema:** Un modelo puede tener un error muy bajo con los datos que ya conoce, pero disparar su error al enfrentarse a datos reales en producción porque no sabe **generalizar**.
* **La solución (Train / Test Split):** Dividir el dataset original antes de entrenar:
  * **Train (~70-85%, habitualmente 80%):** Datos usados para entrenar los distintos modelos.
  * **Test (~15-30%, habitualmente 20%):** Datos completamente ajenos al entrenamiento que se reservan para evaluar cómo generaliza el modelo ante casos nuevos.

---

## 4. Overfitting, Underfitting y el Equilibrio Bias-Variance

### Overfitting (Sobreajuste)
* **Qué es:** Ocurre cuando un modelo es excesivamente complejo y "memoriza" los datos de entrenamiento en lugar de aprender los patrones generales. Como resultado, falla al recibir datos nuevos.
* **Soluciones:**
  1. Utilizar más datos en el entrenamiento (*training*).
  2. Reducir la complejidad del modelo (aplicar regularización).
  3. Utilizar **Cross Validation**.

### Underfitting (Subajuste)
* **Qué es:** Ocurre cuando el modelo es demasiado simple o se entrena con muy pocos datos, por lo que no logra identificar los patrones subyacentes y tampoco generaliza bien.

### Bias vs. Variance (Sesgo vs. Varianza)
* **Bias (Sesgo):** Capacidad del modelo para ajustarse a los datos de entrenamiento. Un *bias* alto provoca *Underfitting*.
* **Variance (Varianza):** Sensibilidad del modelo ante pequeñas variaciones en los datos. Si se ajusta en exceso al entrenamiento, tendrá una *variance* alta y provocará *Overfitting*.
* **Meta:** Encontrar el punto de equilibrio reduciendo ambos al máximo para captar el patrón real y generalizar bien a futuro.

---

## 5. Técnicas Avanzadas de Optimización y Validación

### A. Regularization (Regularización)
Consiste en simplificar el modelo (penalizando su complejidad) para mejorar su capacidad de generalización. Con esto se asume un ligero aumento del error en *train* a cambio de disminuir drásticamente el error en *test*, reduciendo la brecha entre ambos.

### B. Cross Validation (Validación Cruzada - K-Folds)
Técnica para evaluar el modelo de forma independiente a cómo se hayan partido los datos:
1. Se mezclan los datos y se dividen en `K` subconjuntos o *folds* (habitualmente **10**, o **5** si el dataset es muy grande).
2. Se entrena el modelo usando `K-1` grupos y se evalúa con el grupo restante.
3. Se repite el proceso rotando el grupo de evaluación hasta pasar por todos.
4. Se calcula la media de los errores obtenidos en todas las iteraciones para conocer el rendimiento real del modelo.

### C. Flujo Completo: Train – Validation – Test
Para evitar hacer trampas y sobreajustar al conjunto de *test* al elegir hiperparámetros, se sigue este flujo:
1. Separar el **Test (~20%)** y guardarlo bajo llave hasta el final.
2. Con el **Train (~80%)** restante, aplicar **Cross Validation** (dividiendo internamente en *Train* y *Validation*) para entrenar y comparar distintos modelos.
3. Elegir el modelo con menor error en validación.
4. Reentrenar ese modelo ganador usando todo el bloque inicial de **Train + Validation (80%)**.
5. Evaluar el modelo final una única vez contra el **Test (20%)** desconocido.

---

## 6. Regla de Oro: Evitar el Data Leakage (Contaminación de Datos)
El conjunto de *test* no debe influir jamás en las transformaciones aplicadas al conjunto de *train*. Todos los cálculos de limpieza y preparación se aprenden únicamente en *train* y luego se aplican sobre *test*:
* **Scalers:** Ajustar el escalador (ej. `StandardScaler`) solo con *train* y transformar *test* con ese mismo objeto.
* **Valores nulos (Missings):** Imputar en *test* usando la media, mediana o moda calculada exclusivamente en *train*.
* **Feature Reduction & Engineering:** Eliminar exactamente las mismas columnas y aplicar las mismas fórmulas creadas en *train*.

---

## 7. Herramientas en Python
No es necesario programar las fórmulas matemáticas desde cero; el ecosistema de Python ofrece librerías especializadas que abstraen esta complejidad:
* **Scikit-learn (`sklearn`):** Estándar para modelos clásicos de Machine Learning y preprocesamiento.
* **TensorFlow + Keras:** Librerías principales para desarrollar modelos de Deep Learning.




<hr>









# Machine Learning: Regresión Lineal

Fundamentos matemáticos, estadísticos y prácticos de la **Regresión Lineal** en Machine Learning.

---

## 1. Definición y Conceptos Clave
La **Regresión Lineal** es uno de los métodos estadísticos de predicción más utilizados. Se trata de una técnica **paramétrica** (realiza diversas suposiciones sobre el conjunto de datos) que modela la relación entre una variable continua y una o más variables independientes.

* **¿Por qué *regresión*?** Expresa la relación entre una variable llamada **regresando** ($y$, variable dependiente o respuesta) y otra llamada **regresor** ($x$, variable independiente o predictor).
* **¿Por qué *lineal*?** Porque los parámetros ($\beta$ o pesos $w$) de la ecuación se incorporan de manera lineal.

### Ejemplos de Aplicación
1. Estimación de las ventas a partir del gasto en marketing (TV, radio, periódicos).
2. Estimación del consumo de gasolina en función de la distancia recorrida.
3. Predicción del precio de casas en función de los metros cuadrados, edad de la vivienda, número de habitaciones y población de la zona.

---

## 2. Tipos de Regresión Lineal e Interpretación de Coeficientes

### Tipos de Modelos
* **Regresión Lineal Simple:** Modela la relación con una única variable independiente (define una recta).
  $$Y = \beta_0 + \beta_1 X_1$$
* **Regresión Lineal Múltiple:** Modela la relación con múltiples variables independientes (define un plano o hiperplano).
  $$Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_j X_j$$

### Significado de los Coeficientes ($\beta$ o $w$)
* **$\beta_0$ (Intercepto / Secante):** Es el valor que toma la variable respuesta ($Y$) cuando todos los predictores ($X$) valen `0`.
* **$\beta_j$ (Pendiente / Peso):** Indica cuánto aumenta (o disminuye) la variable respuesta ($Y$) cuando el predictor $X_j$ se incrementa en una unidad, manteniendo el resto de variables constantes.

> **Ejemplo práctico:** En `Sales = 500 + 50*(TV) + 20*(radio) + 15*(newspaper)`, si la inversión en TV aumenta en 1 unidad, las ventas aumentan en 50 unidades.

### Feature Importance (Importancia de las Variables)
* **Error común:** Pensar que cuanto más alto es un coeficiente, más importante es esa variable. Esto es falso si las variables están medidas en unidades diferentes (ej. comparar *años de antigüedad* con *ingresos medios en dólares*).
* **Solución:** **Estandarizar los datos** antes de entrenar para que todas las variables estén en la misma escala y sus pesos sean comparables:
  $$z = \frac{x - \mu}{\sigma}$$

---

## 3. Optimización: Función de Coste y Gradient Descent

Para encontrar la recta o hiperplano que mejor se ajuste a los datos, necesitamos medir cuánto se equivoca el modelo y minimizar ese error.

### Loss Function (Función de Costes)
La métrica habitual para medir el error durante el entrenamiento de la regresión lineal es el **Error Cuadrático Medio (MSE)**:
$$MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
*(Donde $n$ es el número de observaciones, $y$ son los valores reales e $\hat{y}$ son los valores predichos).*

### Gradient Descent (Descenso del Gradiente)
Es un algoritmo de optimización matemática utilizado para encontrar los pesos ($w$ y $b$) que minimizan la función de costes. Funciona buscando el punto donde la pendiente (derivada) de la curva de error es `0`:
* Si la pendiente es **positiva**, estamos en el lado derecho de la curva $\rightarrow$ **disminuimos** $w$.
* Si la pendiente es **negativa**, estamos en el lado izquierdo de la curva $\rightarrow$ **aumentamos** $w$.

#### Pasos del Algoritmo:
1. Definir la **función de costes** $J(w, b)$.
2. Calcular el **gradiente** mediante derivadas parciales respecto a $w$ y $b$ para saber en qué dirección y qué tan lejos estamos del mínimo.
3. Actualizar los parámetros para la siguiente iteración usando un **Learning Rate ($\alpha$)** (hiperparámetro definido por nosotros que determina el tamaño del salto):
   $$w = w - \alpha \frac{\partial J(w,b)}{\partial w} \quad ; \quad b = b - \alpha \frac{\partial J(w,b)}{\partial b}$$
4. Repetir hasta alcanzar la **convergencia** (mínimo global del coste).

---

## 4. Condiciones y Supuestos de la Regresión Lineal
Al ser un método paramétrico, para que el modelo sea válido y fiable se deben cumplir las siguientes condiciones:

1. **Distribución normal del target:** La variable objetivo debe seguir una distribución gaussiana.
2. **No colinealidad o multicolinealidad:** No debe existir correlación alta entre los predictores (variables $X$). Si dos variables están muy correlacionadas, se debe eliminar una para garantizar la independencia.
3. **Relación lineal entre target y predictores:** Comprobable mediante una matriz de correlación.
4. **Homocedasticidad:** La varianza de los errores debe ser constante a lo largo de todas las observaciones (evitar distribuciones heterocedásticas en forma de abanico).
5. **Independencia de los residuos (errores):** Los errores no deben mostrar patrones ni autocorrelación (deben distribuirse de forma aleatoria).
6. **Normalidad de los residuos:** Los errores deben seguir una distribución normal centrada en cero.
7. **Control de Outliers:** Vigilar valores atípicos o influyentes, trabajando únicamente con valores cuantitativos adecuados.

---

## 5. Evaluación del Modelo y Métricas de Error

### Coeficiente de Determinación ($R^2$ / R-Squared)
* Mide qué tan bien se ajusta la regresión a los datos y qué proporción de la variación de la variable dependiente ($y$) es predecible a partir de las variables independientes ($x$).
* Toma valores en el rango **$[0, 1]$** (cuanto más cerca de `1`, mejor ajuste; valores superiores a `0.70` suelen considerarse buenos indicadores).
* *Otras métricas estadísticas complementarias:* **Adjusted $R^2$** (mayor es mejor), **AIC** y **BIC** (menor es mejor), **p-value < 0.05** (t-statistic > 1.96).

### Métricas de Error
* **MAE (Mean Absolute Error):** Promedio de los errores absolutos. Tiene la ventaja de expresarse en las **mismas unidades que el target**, facilitando su interpretación.
  $$MAE = \frac{\sum_{i=1}^{n} |y_i - \hat{y}_i|}{n}$$
* **MSE (Mean Squared Error):** Promedio de los errores al cuadrado. Es más difícil de interpretar directamente por estar al cuadrado, pero **penaliza y enfatiza mucho más los errores grandes**.
  $$MSE = \frac{1}{n} \sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2$$
* **RMSE (Root Mean Squared Error):** Raíz cuadrada del MSE. Mantiene la penalización a errores grandes pero devuelve el resultado a las unidades originales del target.
  $$RMSE = \sqrt{\frac{\sum_{t=1}^{T} (\hat{y}_t - y_t)^2}{T}}$$

---

## 6. Bibliografía y Recursos Recomendados
* [Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (O'Reilly)](https://oreilly.com)
* [Regresión Lineal con Python - Ciencia de Datos](https://cienciadedatos.net)
* [Gradient Descent for Machine Learning - Machine Learning Mastery](https://machinelearningmastery.com)
* [Gradient Descent Animation - Towards Data Science](https://towardsdatascience.com)



<hr>











# Regresión Lineal y Ciencia de Datos: Ejemplo de Predicción de Precios de Vivienda

Conceptos teóricos, estadísticos y de *Machine Learning* aplicados en el flujo de trabajo para predecir el precio de viviendas en EE. UU. utilizando **Regresión Lineal Múltiple**.

---

## 1. Análisis Exploratorio de Datos (EDA)

Antes de construir un modelo predictivo, es fundamental comprender la estructura, distribución y relaciones dentro del conjunto de datos.

* **Estadística Descriptiva (`describe()`):** Resume la tendencia central (media, mediana o percentil 50%), la dispersión (desviación estándar, valores mínimos y máximos) y la forma de la distribución de los datos numéricos, excluyendo valores nulos (`NaN`).
* **Distribución de la Variable Objetivo:** En problemas de regresión, observar la distribución de la variable a predecir (`Price`) mediante histogramas (`displot`) permite verificar si sigue una distribución normal (campana de Gauss), lo cual suele favorecer el rendimiento de los modelos lineales.
* **Correlación y Mapas de Calor (`corr()`, `heatmap`):** La matriz de correlación mide la fuerza y dirección de la relación lineal entre pares de variables, oscilando entre `-1` (correlación negativa perfecta) y `1` (correlación positiva perfecta). Permite identificar qué características tienen mayor relación directa con el precio y detectar posible multicolinealidad entre variables predictoras.
* **Pairplot:** Visualiza de forma conjunta las relaciones bivariadas (diagramas de dispersión) y univariadas (histogramas/densidades) de todo el dataset en una sola cuadrícula.

---

## 2. Preparación de los Datos

* **Selección de Características ($X$) y Variable Objetivo ($y$):** 
  * **$X$ (Matriz de características):** Contiene las variables independientes numéricas utilizadas para entrenar el modelo. Las variables de texto no estructurado (como `Address`) se descartan si no se van a procesar mediante técnicas de Procesamiento de Lenguaje Natural (NLP).
  * **$y$ (Vector objetivo):** Contiene la variable dependiente que se desea predecir (`Price`).
* **División Entrenamiento / Prueba (`train_test_split`):** El dataset se divide (en este caso, 70% entrenamiento y 30% prueba) para evaluar la capacidad de generalización del modelo sobre datos no vistos previamente, evitando el sobreajuste (*overfitting*). El parámetro `random_state` garantiza la reproducibilidad de la división.

---

## 3. Regresión Lineal Múltiple

La regresión lineal modela la relación entre una variable dependiente escalar $y$ y múltiples variables explicativas $X$ mediante una ecuación lineal:

$$y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_n X_n + \epsilon$$

Donde:
* **$y$:** Valor predicho (`Price`).
* **$\beta_0$ (`intercept_`):** Término independiente o sesgo. Representa el valor esperado de $y$ cuando todas las características $X$ son iguales a cero.
* **$\beta_1, \dots, \beta_n$ (`coef_`):** Coeficientes o pesos asignados a cada característica.
* **$\epsilon$:** Término de error o residuo.

### Interpretación de los Coeficientes
Manteniendo todas las demás variables constantes (*ceteris paribus*), un aumento de **1 unidad** en una característica $X_i$ se asocia con un cambio en la variable objetivo $y$ igual al valor de su coeficiente $\beta_i$.

---

## 4. Supuestos y Evaluación del Modelo

### Análisis de Residuos
Los residuos son la diferencia entre los valores reales y los valores predichos por el modelo ($e = y_{test} - \hat{y}$).
* **Normalidad de los residuos:** Un supuesto clave de la regresión lineal es que los errores deben distribuirse de manera normal alrededor de cero. Graficar un histograma de los residuos permite validar este supuesto; si no es normal, la regresión lineal podría no ser el algoritmo adecuado.

### Métricas de Evaluación (Funciones de Pérdida)
Para medir el rendimiento del modelo y minimizar el error, se utilizan las siguientes métricas:

1. **Coeficiente de Determinación ($R^2$ - `score()`):** Indica la proporción de la varianza de la variable dependiente que es predecible a partir de las variables independientes (en el ejercicio alcanza ~`0.914`, es decir, explica el 91.4% de la variabilidad del precio).
2. **MAE (Mean Absolute Error / Error Absoluto Medio):** 
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
   Es el promedio de los errores absolutos. Es la métrica más intuitiva y fácil de interpretar directamente.
3. **MSE (Mean Squared Error / Error Cuadrático Medio):** 
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
   Eleva los errores al cuadrado antes de promediarlos, lo que **penaliza severamente los errores grandes** (valores atípicos), siendo muy útil en problemas del mundo real.
4. **RMSE (Root Mean Squared Error / Raíz del Error Cuadrático Medio):** 
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   Es la raíz cuadrada del MSE. Tiene la ventaja de penalizar errores grandes manteniendo las **mismas unidades** que la variable objetivo $y$ (dólares, en este caso).

---

## 5. Importancia de las Características y Estandarización

* **El problema de las escalas:** Un coeficiente bruto alto no significa que una variable sea más importante que otra, ya que depende de las unidades de medida de cada variable (por ejemplo, comparar número de habitaciones contra ingresos en dólares).
* **Estandarización (`StandardScaler`):** Transforma las características para que tengan media $\mu = 0$ y desviación estándar $\sigma = 1$:
  $$z = \frac{x - \mu}{\sigma}$$
  Al entrenar el modelo con datos estandarizados, los coeficientes resultantes son comparables entre sí y reflejan la **verdadera importancia relativa** de cada variable en la predicción. *(Nota: Estandarizar las variables en una regresión lineal ordinaria no altera las métricas de error finales MAE, MSE o RMSE, solo reescala los coeficientes)*.

---

## 6. Selección de Características (Eliminación de Ruido)

* **Reducción de dimensionalidad / Eliminación de ruido:** Si tras analizar la importancia de las características se observa que una variable aporta muy poco peso al modelo (como `Avg. Area Number of Bedrooms` frente a `Avg. Area Income`), se puede entrenar un nuevo modelo excluyéndola. Esto simplifica el modelo, reduce el ruido y puede mejorar ligeramente las métricas de error.









<hr>









# Regresión Polinómica (Polynomial Regression)

Conceptos teóricos, las limitaciones de los modelos lineales tradicionales y la implementación práctica de la **Regresión Polinómica** utilizando Python y Scikit-Learn.

---

## 1. Introducción y Limitaciones de la Regresión Lineal

En muchos escenarios del mundo real, la relación entre las variables predictoras ($X$) y la variable objetivo ($y$) no es estrictamente lineal. 

* **Cuándo funciona la Regresión Lineal:** En problemas simples, como la relación directa entre los años de experiencia y el salario inicial, un modelo lineal (`LinearRegression`) logra un buen ajuste ($R^2 \approx 0.957$).
* **Cuándo falla la Regresión Lineal:** Cuando los datos presentan comportamientos curvos o exponenciales (por ejemplo, la escala salarial según el nivel jerárquico dentro de una empresa, desde *Business Analyst* hasta *CEO*), una línea recta no logra capturar la tendencia real. En estos casos, el modelo sufre de **subajuste (underfitting)**, presentando un coeficiente de determinación bajo ($R^2 \approx 0.669$) y errores residuales elevados.

---

## 2. ¿Qué es la Regresión Polinómica?

La regresión polinómica es una extensión de la regresión lineal que permite modelar relaciones no lineales entre los datos mediante la transformación de las variables originales en características polinómicas de grado $n$.

Aunque la curva resultante que se ajusta a los datos es no lineal, desde el punto de vista matemático **sigue siendo un modelo lineal respecto a los coeficientes ($\beta$)**, lo que permite entrenarlo utilizando los mismos algoritmos de optimización que la regresión lineal tradicional.

La ecuación general para una sola variable predictora $x$ de grado $d$ se expresa como:

$$y = \beta_0 + \beta_1 x + \beta_2 x^2 + \beta_3 x^3 + \dots + \beta_d x^d$$

---

## 3. Generación de Características con `PolynomialFeatures`

Para implementar este modelo en `scikit-learn`, se utiliza la clase `PolynomialFeatures` del módulo `sklearn.preprocessing`. Esta herramienta genera nuevas variables sintéticas elevando las características originales a las potencias indicadas hasta el grado especificado (`degree`) y calculando sus combinaciones.

* **Con una variable ($a$) y `degree = 3`:** Genera las columnas $a^0, a^1, a^2, a^3$.
* **Con dos variables ($a, b$) y `degree = 2`:** Genera todas las combinaciones posibles hasta grado 2: $a^0, a^1, b^1, a^2, a \cdot b, b^2$.

### Flujo de trabajo en Scikit-Learn
1. **Transformación:** Se ajusta y transforma la matriz de características original $X$ utilizando `poly_feats.fit_transform(X)` para obtener $X_{poly}$.
2. **Entrenamiento:** Se entrena un estimador estándar de `LinearRegression` utilizando la matriz transformada $X_{poly}$ y el vector objetivo $y$.
3. **Predicción:** Para predecir nuevos valores, es obligatorio aplicar previamente la misma transformación polinómica al dato de entrada (`pol_reg.predict(poly_feats.transform([[valor]]))`).

---

## 4. El Compromiso Sesgo-Varianza y el Sobreajuste (Overfitting)

La elección del grado del polinomio ($d$) controla directamente la complejidad del modelo y es crítica para su capacidad de generalización:

* **Grados bajos (ej. Grado 1 o 2):** El modelo es demasiado rígido y no captura la curvatura de los datos (*Underfitting*), obteniendo métricas bajas tanto en entrenamiento como en prueba ($R^2_{test} \approx 0.62$).
* **Grado óptimo (ej. Grado 6 en el dataset analizado):** El modelo logra capturar la tendencia subyacente sin memorizar el ruido, alcanzando un equilibrio ideal entre el error de entrenamiento ($R^2_{train} \approx 0.999$) y el error de prueba ($R^2_{test} \approx 0.993$), reduciendo drásticamente el Error Absoluto Medio (MAE).
* **Grados excesivamente altos (ej. Grado 11 a 13):** Al añadir demasiada complejidad, el polinomio oscila bruscamente para pasar exactamente por todos los puntos de entrenamiento ($R^2_{train} = 1.0$). Esto provoca **sobreajuste (overfitting)**: el modelo pierde toda capacidad de generalizar ante datos nuevos, disparando el error en el conjunto de prueba (llegando a $R^2_{test} \approx -616.98$).

---

## 5. Evaluación y Selección del Modelo

Para seleccionar el grado adecuado del polinomio y evitar el sobreajuste, es fundamental dividir los datos en conjuntos de entrenamiento y prueba (`train_test_split`) y evaluar el rendimiento utilizando métricas de error de regresión:

* **MAE (Mean Absolute Error):** Promedio de las diferencias absolutas entre las predicciones y los valores reales.
* **MAPE (Mean Absolute Percentage Error):** Error porcentual promedio.
* **MSE / RMSE (Mean Squared Error / Root Mean Squared Error):** Penaliza en mayor medida los errores grandes al elevarlos al cuadrado.
* **$R^2$ Score (Coeficiente de Determinación):** Mide qué proporción de la varianza de la variable dependiente es explicada por el modelo, comparando siempre el desempeño en `train` frente a `test`.




## 6. Fragmentos de Código para implementar, entrenar y evaluar una regresión polinómica en Python utilizando `scikit-learn`:

### 1. Importación de librerías y carga de datos
```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

df = pd.read_csv('data/position_salaries.csv')
X = df.iloc[:, 1:2].values
y = df.iloc[:, 2].values
```

### 2. Generación de características polinómicas y división de datos
```python
# Transformar X a características polinómicas (ej. grado 6)
poly_feats = PolynomialFeatures(degree=6)
X_poly = poly_feats.fit_transform(X)

# Dividir en conjuntos de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=12)
```

### 3. Entrenamiento y predicción
```python
# Entrenar el modelo lineal sobre las características polinómicas
pol_reg = LinearRegression()
pol_reg.fit(X_train, y_train)

# Predecir sobre el conjunto de prueba
predictions = pol_reg.predict(X_test)

# Predecir un dato nuevo individual (requiere transformación previa)
nuevo_dato = poly_feats.transform([[7]])
prediccion_individual = pol_reg.predict(nuevo_dato)
```

### 4. Evaluación del modelo
```python
print("MAE:", mean_absolute_error(y_test, predictions))
print("MAPE:", mean_absolute_percentage_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2 Train:", pol_reg.score(X_train, y_train))
print("R2 Test:", pol_reg.score(X_test, y_test))
```

### 5. Búsqueda del grado óptimo (Comparación de errores)
```python
grados = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
rp_error = []

for i in grados:
    poly_feats = PolynomialFeatures(degree=i)
    X_poly = poly_feats.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=12)
    
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    
    predictions = lin_reg.predict(X_test)
    rp_error.append(mean_absolute_error(y_test, predictions))
```








<hr>









# Feature Engineering para Modelos de Regresión

Para poder entrenar modelos predictivos es imprescindible el uso de **variables numéricas**. Aunque en distintas situaciones los datos ya se encuentran en formato numérico, lo más común es que los sets de datos de entrenamiento contengan todo tipo de variables. Para poder darles uso en los algoritmos, es necesario trabajar y transformar las variables cualitativas requeridas en variables cuantitativas.

---

## 1. Tipos de Variables Predictivas

Las columnas o variables de un dataset pueden ser principalmente de tipo **cuantitativas** o **cualitativas**. Las que interesan directamente para los modelos de predicción son las variables cuantitativas.

### A. Variables Numéricas (Cuantitativas)
* **Continuas:** Toman infinitos valores dentro de un rango determinado.
  * *Ejemplos:* altura, peso, ingresos, temperatura.
  * *Uso:* Se utilizan directamente en modelos como regresión, árboles de decisión y redes neuronales.
* **Discretas:** Toman valores enteros específicos, normalmente como resultado de un conteo.
  * *Ejemplos:* número de hijos, número de productos vendidos.
  * *Uso:* También se usan directamente, aunque en ocasiones se convierten en categorías mediante técnicas de agrupación (*binning*).

#### Métodos de Feature Engineering para Variables Numéricas
* **Binning:** Es una técnica recomendable para variables numéricas que consiste en agrupar valores numéricos en intervalos o rangos categóricos.

```python
import pandas as pd

bins = [0, 30, 50, 100]
labels = ['<30', '30-50', '>50']

df["Edad_categoria"] = pd.cut(df["Edad"], bins=bins, labels=labels)
```

---

### B. Variables Categóricas (Cualitativas)
* **Nominales:** No tienen un orden lógico entre sus valores.
  * *Ejemplos:* color, género, país.
  * *Tratamiento:* Necesitan codificación mediante técnicas como *One-Hot Encoding* o *Label Encoding*.
* **Ordinales:** Tienen un orden lógico definido.
  * *Ejemplos:* nivel educativo, satisfacción (bajo, medio, alto).
  * *Tratamiento:* Se pueden codificar respetando su jerarquía mediante *Ordinal Encoding*.

#### Métodos de Feature Engineering para Variables Categóricas

* **One-Hot Encoding:** Crea columnas binarias (`True`/`False`) por cada categoría única presente en la variable original.

```python
df_encoded = pd.get_dummies(df, columns=['Color'])
```

* **Label Encoding:** Asigna un número entero a cada categoría única.
  > ⚠️ **¡IMPORTANTE!** No lo uses directamente con variables nominales en modelos como **regresión lineal** o **redes neuronales**, porque el modelo puede pensar que hay un orden jerárquico entre las etiquetas cuando en realidad no lo hay.

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['Color_encoded'] = le.fit_transform(df['Color'])
```

* **Ordinal Encoding:** Codifica las categorías asignando valores numéricos que respetan el orden lógico establecido previamente.

```python
from sklearn.preprocessing import OrdinalEncoder

orden = [['Primaria', 'Secundaria', 'Universidad']]

encoder = OrdinalEncoder(categories=orden)
df['Educacion_encoded'] = encoder.fit_transform(df[['Educacion']])
```

---

## 2. Resumen según Tipo y Tratamiento

| Tipo de Variable | Subtipo | Transformación Común | Modelos Compatibles |
| :--- | :--- | :--- | :--- |
| **Numérica** | Continua | Escalado, log, *binning*  | Todos |
| **Numérica** | Discreta | Como enteros o categorías | Todos  |
| **Categórica** | Nominal | *One-hot*, *Label Encoding*  | Todos *(¡cuidado con regresión!)*  |
| **Categórica** | Ordinal | *Ordinal Encoding* | Todos  |
| **Temporal** | Fecha/hora | Extracción de componentes, *lags*  | Series temporales, clasificación |
| **Geoespacial** | Coordenadas | Distancias, agrupaciones  | Mapas, *clustering*  |
| **Texto** | Libre | *Bag-of-words*, TF-IDF, *embeddings*  | Modelos NLP, regresión |
| **Booleana** | Binaria | Usar como `0`/`1`  | Todos |

---

## 3. Tolerancia de los Modelos según el Tipo de Categoría

| Modelo | Variables Recomendadas |
| :--- | :--- |
| **Regresión lineal/logística** | Numéricas, categóricas codificadas |
| **Árboles, Random Forest** | Todos (pueden manejar categóricas)  |
| **XGBoost, LightGBM** | Todos (excelente con categóricas ordinales) |
| **Redes neuronales** | Numéricas (mejor escaladas), *embeddings* |
| **Modelos de NLP (BERT, etc)** | Texto (no necesitan *features* manuales) |
| **Modelos de series temporales (ARIMA, LSTM)** | Temporales, numéricas  |






<hr>









# Machine Learning – Regularización

## 1. Conceptos Clave: Bias vs. Variance

Al entrenar modelos de Machine Learning existe un equilibrio (*trade-off*) entre la complejidad del modelo y su capacidad de generalización:

* **Underfitting (High Bias):** El modelo es demasiado simple y no logra capturar los patrones de los datos. Tanto el error de entrenamiento (*Training Error*) como el de validación (*Validation Error*) son altos.
* **Overfitting (High Variance):** El modelo es excesivamente complejo y memoriza el ruido de los datos de entrenamiento. El *Training Error* es muy bajo, pero el *Validation Error* se dispara al evaluar datos nuevos.

---

## 2. ¿Qué es la Regularización?

La **regularización** es el proceso de alterar ligeramente la formulación matemática de un modelo con el objetivo de **prevenir el *overfitting***.

* **¿Cómo funciona?** Simplifica el modelo (por ejemplo, eliminando grados en una regresión polinómica o reduciendo la magnitud de los pesos $w$).
* **Ventaja y coste:** Permite que el modelo generalice mejor ante datos no vistos, asumiendo a cambio un pequeño aumento en el error de entrenamiento (*Bias vs. Variance*).
* **Aplicación:** Se utiliza habitualmente en regresiones lineales y logísticas, aunque también está presente en otros algoritmos de Machine Learning.

### Tipos de penalizaciones
1. **Penalización $L_2$:** Evita que los parámetros estimados ($w$) alcancen valores absolutos demasiado grandes, aplanando los pesos y evitando valores extremos.
2. **Penalización $L_1$:** Tiende a reducir a cero los pesos de menor importancia, funcionando en la práctica como un método automático de selección de variables (*feature selection*).

---

## 3. Modelos de Regresión Regularizada

### 3.1. Regresión Ridge (Penalización $L_2$)
Añade el cuadrado de la magnitud de los pesos a la función de costes:

$$\sum_{i=1}^{M} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{M} \left(y_i - \sum_{j=0}^{p} w_j \times x_{ij}\right)^2 + \lambda \sum_{j=0}^{p} w_j^2$$

* **Hiperparámetro $\alpha$ (o $\lambda$):** Controla el grado de regularización aplicado al modelo:
  * Si $\alpha = 0$: equivale a una regresión lineal estándar sin regularización.
  * Si $\alpha$ es muy grande: todos los pesos se aproximan a $0$ y la predicción tiende a una línea plana.
  * A mayor $\alpha$, mayor regularización y mejor capacidad de generalización.
* **Conservación de variables:** Aunque reduce los coeficientes, el modelo final **mantiene todos los predictores**.

---

### 3.2. Regresión Lasso (Penalización $L_1$)
*Least Absolute Shrinkage and Selection Operator Regression* añade la norma $L_1$ (valor absoluto) del vector de pesos a la función de costes:

$$\sum_{i=1}^{M} (y_i - \hat{y}_i)^2 = \sum_{i=1}^{M} \left(y_i - \sum_{j=0}^{p} w_j \times x_{ij}\right)^2 + \lambda \sum_{j=0}^{p} |w_j|$$

* **Feature Selection automático:** Elimina las variables menos relevantes llevando sus pesos exactamente a $0$ (por ejemplo, anulando los grados más altos en una regresión polinómica).
* **Limitación:** Cuando existen fuertes correlaciones entre las variables predictoras, Lasso puede mostrar comportamientos inestables.

---

### 3.3. Elastic Net (Combinación de $L_1$ y $L_2$)
Representa un punto intermedio entre Ridge y Lasso, combinando linealmente ambas penalizaciones en su función de costes:

$$J(\theta) = \text{MSE}(\theta) + r\alpha \sum_{i=1}^{n} |\theta_i| + \frac{1 - r}{2}\alpha \sum_{i=1}^{n} \theta_i^2$$

*(Donde $r$ controla la proporción entre la penalización $L_1$ y la penalización $L_2$).*

---

## 4. Guía Práctica de Uso

| Modelo | Penalización | ¿Elimina variables? | ¿Cuándo utilizarlo? |
| :--- | :---: | :---: | :--- |
| **Ridge** | $L_2$ | No | Opción recomendada por defecto para evitar *overfitting* cuando todas las *features* aportan información. |
| **Lasso** | $L_1$ | Sí ($w_j = 0$) | Cuando hay muchas variables y se sospecha que solo unas pocas son realmente relevantes. |
| **Elastic Net** | $L_1 + L_2$ | Sí ($w_j = 0$) | Cuando se tienen muchas *features* (especialmente si están correlacionadas) y se busca selección de variables con mayor estabilidad. |

### Preprocesamiento recomendado: Estandarización
Antes de aplicar modelos regularizados, se recomienda escalar los datos (por ejemplo, mediante `StandardScaler` de `scikit-learn`), ya que los algoritmos basados en *gradient descent* y las penalizaciones sobre los pesos son sensibles a las diferentes escalas de las variables.

---

## 5. Bibliografía y Recursos

* [Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (O'Reilly)](https://oreilly.com)
* [Regularización Ridge, Lasso y Elastic Net con Python – Ciencia de Datos](https://cienciadedatos.net)
* [Regularization in Machine Learning – Towards Data Science](https://towardsdatascience.com)
* [Ridge, Lasso, and ElasticNet Regression – Towards Data Science](https://towardsdatascience.com)






<hr>











# Modelos de Regresión Regularizada. Práctica de Predicción de Cáncer de Próstata 

## 1. Descripción del Problema y Conjunto de Datos

El objetivo de este estudio es modelar la relación entre diversas medidas clínicas recogidas en un examen médico ($X \in \mathbb{R}^{n \times p}$) y la expresión del antígeno prostático específico (`lpsa`, $y \in \mathbb{R}^n$), el cual suele encontrarse elevado en hombres con cáncer de próstata.

El conjunto de datos consta de **97 observaciones** (pacientes) y **9 variables**:

| Variable | Tipo | Descripción |
| :--- | :---: | :--- |
| **`lcavol`** | Predictora | Logaritmo del volumen del cáncer. |
| **`lweight`** | Predictora | Logaritmo del peso de la próstata. |
| **`age`** | Predictora | Edad del paciente (en años). |
| **`lbph`** | Predictora | Logaritmo de la cantidad de hiperplasia prostática benigna. |
| **`svi`** | Predictora | Invasión de las vesículas seminales (variable binaria: `0` o `1`). |
| **`lcp`** | Predictora | Logaritmo de la penetración capsular. |
| **`gleason`** | Predictora | Puntuación de Gleason. |
| **`pgg45`** | Predictora | Porcentaje de puntuaciones de Gleason de 4 o 5 registradas previamente. |
| **`lpsa`** | **Respuesta** | Logaritmo del antígeno prostático específico (variable objetivo). |

---

## 2. Hallazgos del Análisis Exploratorio (EDA)

* **Distribución de la variable objetivo:** `lpsa` presenta una distribución aproximadamente normal.
* **Variables binarias y truncadas:** `svi` es binaria; por otro lado, debido a mediciones poco precisas en valores bajos de penetración capsular, `lcp` fue fijada arbitrariamente en un valor mínimo constante (`-1.386294` / `-1.25`).
* **Relación con `lcavol`:** Es la variable predictora con mayor correlación positiva con `lpsa`, mostrando una clara relación lineal, por lo que debe incluirse en el modelado.
* **Multicolinealidad entre predictores:** `gleason` y `pgg45` están correlacionadas entre sí, ya que `pgg45` mide el porcentaje de puntuaciones de Gleason de 4 o 5 previas a la puntuación final actual.
* **Partición de datos:** El dataset se divide en **60 observaciones de entrenamiento** y **37 de prueba**, excluyendo la variable `pgg45` en el conjunto de predictores ($7$ variables independientes).

---

## 3. Modelos de Aprendizaje

### 3.1. Modelo Base (*Baseline*): Regresión Lineal
Busca encontrar una función lineal $f: \mathbb{R}^p \to \mathbb{R}$ que prediga $y_i$ a partir de los predictores $X_{i1}, \dots, X_{ip}$ minimizando el error cuadrático sin penalización. Sirve como punto de referencia para evaluar las mejoras obtenidas con la regularización.

---

### 3.2. Regularización
Para evitar el **sobreaprendizaje (*overfitting*)**, la regularización controla la complejidad del modelo añadiendo un término de penalización a la función de error:

$$\text{Error} + \lambda \, \text{Reg}(\beta)$$

* $\text{Reg}(\beta)$: Término de penalización que mide la complejidad del modelo.
* $\lambda$ (`alpha` en `scikit-learn`): Hiperparámetro que regula el equilibrio entre el ajuste a los datos y la magnitud de la penalización. Su valor óptimo puede determinarse mediante validación cruzada.

---

### 3.3. Regresión Ridge (Penalización $L_2$)
* **Término de regularización:** $\text{Reg}(\beta) = \|\beta\|_2^2$.
* **Funcionamiento:** Reduce la magnitud de los pesos $\beta_i$ de la regresión lineal para prevenir el sobreajuste, sin llegar a anularlos por completo.
* **Efecto de selección agrupada:** Las variables correlacionadas tienden a recibir pesos similares.
* **Comportamiento según $\lambda$:**
  * Si $\lambda \to 0$: el término de regularización desaparece y converge hacia la regresión lineal estándar.
  * Si $\lambda \to \infty$: domina la penalización y los coeficientes se aproximan a cero.
  * En este estudio, el valor óptimo de $\lambda$ se sitúa en torno a **$\lambda \approx 10$** (`alpha = 8.90`, con un MSE mínimo en prueba de `2.0651`).

---

### 3.4. Regresión Lasso (Penalización $L_1$)
* **Siglas:** *Least Absolute Shrinkage and Selection Operator*.
* **Término de regularización:** $\text{Reg}(\beta) = \|\beta\|_1$.
* **Funcionamiento:** Realiza una **selección automática de variables** (*feature selection*), fijando exactamente a cero los pesos de las variables menos relevantes o redundantes, lo que genera un **modelo disperso (*sparse*)** o parsimonioso.
* **Tratamiento de correlaciones:** Ante variables correlacionadas, conserva solo una de ellas y anula las demás.
* **Ventaja y coste:** Simplifica la dimensionalidad del modelo, aunque puede inducir una ligera pérdida de información y precisión si se penaliza en exceso.
* **Comportamiento según $\lambda$:**
  * Si $\lambda \to 0$: tiende a la regresión lineal.
  * Si $\lambda \to \infty$: todos los pesos se anulan y el modelo se vuelve extremadamente disperso.
  * El valor óptimo de $\lambda$ se encuentra entre **$10^{-2}$ y $10^{-1}$** (probado en `alpha = 0.02`).

---

### 3.5. Elastic Net (Combinación $L_1 + L_2$)
* **Término de regularización:** Combina linealmente las penalizaciones $L_1$ y $L_2$:

$$\text{Reg}(\beta) = \lambda \left( (1 - \alpha)\|\beta\|_1 + \alpha\|\beta\|_2^2 \right)$$

  *(En `scikit-learn`, la proporción entre $L_1$ y $L_2$ se controla mediante el parámetro `l1_ratio`).*
* **Funcionamiento:** Actúa como un método híbrido que combina la selección de variables de **Lasso** con la capacidad de **Ridge** para conservar variables correlacionadas en grupo.
* **Ventaja y coste:** Produce modelos menos dispersos que Lasso (reteniendo más información), aunque requiere mayor coste computacional y el ajuste de un hiperparámetro adicional.
* **Comportamiento según $\lambda$:** El valor óptimo se sitúa entre **$10^{-2}$ y $10^{-1}$**.

---

## 4. Comparativa y Criterios de Selección de Modelo

| Modelo | Penalización | Selección de Variables | Gestión de Correlación | Ventajas | Desventajas |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Regresión Lineal** | Ninguna | No | No controla colinealidad | Simple, interpretable y sirve como *baseline*. | Propensa al *overfitting* y sensible a variables correlacionadas. |
| **Ridge** | $L_2$ ($\|\beta\|_2^2$) | No (encoge pesos) | Agrupa variables correlacionadas con pesos similares | Reduce la varianza manteniendo toda la información. | No simplifica el número de variables del modelo final. |
| **Lasso** | $L_1$ ($\|\beta\|_1$) | Sí (fija pesos a $0$) | Conserva una variable y elimina las correlacionadas | Genera modelos dispersos (*sparse*) fáciles de interpretar. | Posible pérdida de información y precisión. |
| **Elastic Net** | $L_1 + L_2$ | Sí (moderada) | Selecciona variables pero conserva grupos correlacionados | Buen equilibrio entre precisión, estabilidad y selección. | Mayor coste computacional y ajuste de dos hiperparámetros. |

### Conclusiones y Optimización
1. **Compromiso óptimo:** **Elastic Net** ofrece el mejor compromiso entre precisión y coste computacional, situándose a medio camino entre Ridge y Lasso.
2. **Validación Cruzada Automática:** Para seleccionar de forma sistemática los hiperparámetros óptimos ($\lambda$ y proporción $L_1/L_2$), `scikit-learn` dispone de implementaciones con validación cruzada integrada: `RidgeCV`, `LassoCV` y `ElasticNetCV`.








<hr>









# 📊 Machine Learning - Clasificación

Fundamentos teóricos sobre los algoritmos de clasificación en Machine Learning, las métricas de evaluación y el funcionamiento de la curva ROC.

---

## 1. Introducción al Aprendizaje Automático y Clasificación

Dentro del Machine Learning existen tres paradigmas principales:
* **Aprendizaje Supervisado:** Regresión y Clasificación.
* **Aprendizaje No Supervisado:** Clusterización (*K-Means, Mean Shift, K-Medoids*) y Reducción de dimensionalidad (*PCA, Feature Selection, LDA*).
* **Aprendizaje por Refuerzo** (*Reinforcement Learning*).

### ¿Qué son los algoritmos de clasificación?
Son modelos de **aprendizaje supervisado** cuyo objetivo es predecir **etiquetas de clase categóricas** para nuevas instancias basándose en datos previos.

#### Tipos principales de clasificación:
1. **Clasificación binaria:** Solo existen dos clases posibles (`1` o `0`). *Ejemplo: Detectar si un correo es spam (1) o no spam (0).*
2. **Clasificación multi-clase:** Existen más de dos clases posibles. *Ejemplo: Reconocimiento de dígitos escritos a mano (del 0 al 9).*

#### Algoritmos de clasificación más comunes:
* Regresión logística (*Logistic Regression*)
* Árbol de decisión (*Decision Tree*)
* KNN (*K-Nearest Neighbors*)
* Naive Bayes
* SVC (*Support Vector Classifier*)
* Random Forest
* Deep Learning

---

## 2. El Problema de los Datos Desbalanceados

Medir un modelo únicamente por su porcentaje global de aciertos puede llevar a conclusiones erróneas si las clases no están equilibradas.

* **Ejemplo práctico:** En una consulta médica donde solo el **3%** de los pacientes tiene diabetes (Clase 1) y el **97%** no la tiene (Clase 0), un modelo malo que prediga siempre "no diabetes" obtendrá un **97% de Accuracy**, pero será completamente inútil para detectar la enfermedad.

### Posibles soluciones ante datasets desbalanceados:
1. **Cambiar la métrica** de evaluación por una adecuada al problema.
2. **Conseguir más datos** de la clase minoritaria.
3. **Resampling (Remuestreo):** Duplicar registros de la clase desfavorecida (*oversampling*) o eliminar registros de la clase más poblada (*undersampling*).
4. **Generar datos sintéticos** (por ejemplo, técnicas como SMOTE).

---

## 3. Matriz de Confusión

Herramienta tabular (especialmente útil en clasificación binaria) que permite visualizar el rendimiento del modelo comparando las **clases reales** (filas) frente a las **clases predichas** (columnas).

### Notación base:
* **`1` (Positivo):** Representa el evento o pregunta objetivo que queremos resolver (ej. *¿Quién impaga? ¿Quién sobrevive? ¿Quién da positivo?*).
* **`0` (Negativo):** Representa la ausencia de dicho evento.

| | Predicción: `0` (Negativo) | Predicción: `1` (Positivo) |
| :--- | :---: | :---: |
| **Real: `0` (Negativo)** | **TN** *(True Negative / Verdadero Negativo)* | **FP** *(False Positive / Falso Positivo)* |
| **Real: `1` (Positivo)** | **FN** *(False Negative / Falso Negativo)* | **TP** *(True Positive / Verdadero Positivo)* |

*(Nota: En problemas multiclase, la matriz se amplía a $N \times N$ clases, donde la diagonal principal refleja los aciertos).*

---

## 4. Métricas de Evaluación

### 1. Accuracy (Exactitud)
Proporción total de predicciones correctas frente al total de muestras evaluadas.
$$\text{Accuracy} = \frac{TP + TN}{\text{Total de muestras}}$$
* **Cuándo usarla:** Únicamente cuando el dataset está **balanceado**. Nunca usarla si una clase domina ampliamente sobre la otra.

### 2. Precision (Precisión)
De todas las instancias que el modelo predijo como positivas (`1`), cuántas lo eran realmente. Penaliza los **Falsos Positivos (FP)**.
$$\text{Precision} = \frac{TP}{TP + FP}$$
* **Cuándo priorizarla:** Cuando el coste de un Falso Positivo es muy alto y queremos asegurarnos de que, cuando el modelo diga `1`, realmente sea `1` (no importa si se escapa algún positivo como `0`).
* **Ejemplo:** *Filtro de vídeos infantiles.* No se puede colar ningún vídeo inapropiado (`0`) como apto (`1`). Es preferible bloquear por error algún vídeo bueno (`FN`) antes que exponer a un niño a contenido malo (`FP`).

### 3. Recall (Sensibilidad / TPR)
De todos los casos positivos reales (`1`) que existían en los datos, cuántos fue capaz de capturar el modelo. Penaliza los **Falsos Negativos (FN)**.
$$\text{Recall} = \frac{TP}{TP + FN}$$
* **Cuándo priorizarla:** Cuando no nos podemos permitir que se escape ningún positivo (`1`) clasificado como negativo (`0`), aunque ello implique asumir falsas alarmas (`FP`).
* **Ejemplo:** *Detección de ladrones en tienda o diagnóstico de cáncer.* No se puede escapar ningún ladrón ni enfermo (`FN` muy bajos), aunque haya que revisar a algún cliente inocente o hacer pruebas extra (`FP` altos).

### 4. Specificity (Especificidad)
De todos los casos negativos reales (`0`), cuántos clasificó correctamente el modelo.
$$\text{Specificity} = \frac{TN}{TN + FP}$$
* **Cuándo priorizarla:** Cuando el objetivo principal es asegurar la correcta clasificación de los negativos (`0`).

### 5. F1-Score
Métrica que combina **Precision** y **Recall** mediante su media armónica. Es muy útil cuando se busca un equilibrio entre ambas métricas o en datasets desbalanceados.
$$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
*(En problemas multiclase, el **Macro F1** calcula el F1 de cada clase por separado y obtiene su promedio).*

---

## 5. Predicción Probabilística y Threshold (Umbral)

Los algoritmos de clasificación no devuelven directamente una etiqueta (`0` o `1`), sino una **probabilidad** entre `0` y `1` para cada clase. Somos nosotros quienes definimos un **Threshold (umbral de decisión)** para convertir esa probabilidad en una clase final.

* **Umbral por defecto (`0.5`):** Si la probabilidad de la clase `1` es mayor a `0.5`, se clasifica como `1`; de lo contrario, como `0`.
* **Subir el threshold (ej. `> 0.5`):** El modelo se vuelve **más restrictivo** para asignar el `1`. Disminuyen los FP, pero **aumentan los FN** (se escapan más `1` como si fueran `0`).
* **Bajar el threshold (ej. `< 0.5`):** El modelo se vuelve **más flexible** para asignar el `1`. Disminuyen los FN, pero **aumentan los FP** (se cuelan más `0` como si fueran `1`).

---

## 6. Curva ROC y AUC

La **Curva ROC** (*Receiver Operating Characteristic*) es una representación gráfica de probabilidad (de `0` a `1`) que muestra la capacidad de un clasificador binario para distinguir entre clases a medida que varía su *threshold*.

### Componentes de la curva:
* **Eje X — FPR (*False Positive Rate*):** Proporción de negativos reales (`0`) clasificados erróneamente como positivos (`1`).
  $$\text{FPR} = \frac{FP}{FP + TN}$$
* **Eje Y — TPR (*True Positive Rate* / Recall):** Proporción de positivos reales (`1`) clasificados correctamente.
  $$\text{TPR} = \frac{TP}{TP + FN}$$
* **AUC (*Area Under the Curve*):** Área bajo la curva ROC (valor entre `0` y `1`) que resume el rendimiento global del modelo en un único número.

### Cómo interpretar la Curva ROC:
1. **Esquina superior izquierda (`AUC` cercano a `1`):** Cuanto más se acerque la curva a esta esquina y mayor sea el AUC, mejor distingue el modelo entre clases.
2. **Diagonal central (`AUC = 0.5`):** Representa un **clasificador aleatorio** (sin capacidad predictiva). Cuanto más cerca esté la curva de esta línea, peor es el modelo.
3. **Por debajo de la diagonal (`AUC < 0.5`):** El modelo predice peor que el azar (está invirtiendo las clases).
4. **Ángulo recto perfecto (`AUC = 1.0`):** Clasificador perfecto. En la práctica, suele ser señal de alerta para revisar si hay fuga de datos (*data leakage*) o algún error en el entrenamiento.

### Comportamiento según el Threshold en la curva:
* **Zona superior derecha `(FPR ≈ 1, TPR ≈ 1)`:** Corresponde a un **threshold muy bajo** (cercano a `0`). Al ser extremadamente flexible, clasifica casi todo como `1`: acierta todos los positivos (`TP` altos, `FN = 0` $\rightarrow$ `TPR = 1`), pero comete muchos falsos positivos (`FP` altos, `TN = 0` $\rightarrow$ `FPR = 1`).
* **Punto intermedio (ej. `(0.10, 0.60)`):** Indica que con ese umbral específico, el modelo tiene un `10%` de tasa de falsos positivos (`FPR = 0.10`) y logra identificar correctamente el `60%` de los casos positivos reales (`TPR = 0.60`).







<hr>









# 🤖 Ejercicio Práctico: Regresión Logística Multiclase en Python

Implementación de un modelo de **Regresión Logística** utilizando `scikit-learn` para clasificar el sistema operativo de los usuarios (**Windows**, **Linux** o **Mac**) a partir de su comportamiento de navegación web.

---

## 1. Descripción del Problema y Dataset

El objetivo es resolver un problema de **clasificación supervisada multiclase**. A partir de cuatro variables numéricas de entrada ($X$), el modelo predice la variable objetivo ($y$) correspondiente al sistema operativo:

* **Variables predictoras (`X`):**
  * `duracion`: Tiempo de permanencia en la web.
  * `paginas`: Número de páginas visitadas.
  * `acciones`: Cantidad de acciones realizadas.
  * `valor`: Valor asociado a las acciones.
* **Variable objetivo (`clase` / `y`):**
  * `0`: **Windows** (50.59% de los registros - 86 muestras)
  * `1`: **Linux** (23.53% de los registros - 40 muestras)
  * `2`: **Mac** (25.88% de los registros - 44 muestras)

*(El dataset cuenta con un total de **170 registros** sin valores nulos).*

---

## 2. Flujo de Trabajo y Conceptos Clave del Modelo

### 🔍 Análisis Exploratorio de Datos (EDA)
Antes de entrenar el algoritmo, se inspeccionan los datos mediante:
* **Estadística descriptiva (`describe()`, `info()`):** Para verificar tipos de datos, ausencia de nulos y rangos de valores (detectando alta dispersión en variables como `duracion`).
* **Distribución de clases (`value_counts(normalize=True)`):** Para comprobar el balanceo de las categorías objetivo.
* **Visualización (`seaborn`):** Uso de *boxplots* para observar valores atípicos (*outliers*) y *pairplots* (`kind='reg'`) diferenciados por clase para analizar la relación lineal entre variables.

### ⚙️ Entrenamiento y Predicción (`LogisticRegression`)
* **`max_iter` (Número máximo de iteraciones):** Controla cuántas iteraciones realiza el optimizador (`lbfgs` por defecto) para encontrar los mejores parámetros:
  * *Pocas iteraciones:* El entrenamiento es más rápido, pero el algoritmo puede no converger y reducir la calidad de sus predicciones.
  * *Más iteraciones:* Tarda más en ejecutarse y aumenta el riesgo de sobreajuste (*overfitting*) si no se controla.
* **`predict(X)` vs. `predict_proba(X)`:**
  * `predict()`: Devuelve directamente la etiqueta de la clase predicha (`0`, `1` o `2`).
  * `predict_proba()`: Devuelve un array con las **probabilidades de pertenencia** a cada una de las clases (la suma de cada fila es `1.0`), asignando finalmente la clase con mayor probabilidad.
* **`model.classes_`:** Muestra el orden interno en el que el modelo mapea las clases (`[0, 1, 2]`).

---

## 3. Validación y Optimización del Modelo

Para evitar evaluar el modelo con los mismos datos con los que aprendió, se aplica una metodología rigurosa de validación:

### 1. División Train / Test (`train_test_split`)
* Se separa el dataset en un **80% para entrenamiento** (136 registros) y un **20% para prueba** (34 registros), fijando una semilla (`random_state=10`) para garantizar la reproducibilidad.

### 2. Validación Cruzada (`KFold` + `cross_val_score`)
* Se divide el conjunto de entrenamiento en **10 particiones (`n_splits=10`)**, entrenando y validando el modelo 10 veces de forma rotativa.
* **¿Qué aporta el Cross-Validation?**
  * Permite evaluar el rendimiento de forma mucho más confiable que con una única partición *train/test*.
  * Permite medir la **estabilidad** del modelo mediante la desviación estándar (`std`): a menor desviación entre particiones, más consistente es el modelo (en el ejercicio: media de `~75.16%` y desviación de `~9.91%`).

### 3. Ajuste de Hiperparámetros (`GridSearchCV`)
* Se utiliza búsqueda en cuadrícula con validación cruzada (`cv=3`) para optimizar el hiperparámetro **`C`** (inverso de la fuerza de regularización), probando valores desde `0.1` hasta `9.9` en pasos de `0.2`.
* Permite seleccionar automáticamente el mejor estimador (`best_estimator_`, en este caso con `C=7.3`) maximizando el `accuracy`.

### 4. Persistencia del Modelo (`pickle`)
* Una vez entrenado y optimizado, el modelo se serializa y guarda en disco (`modelo_prueba.pkl`) mediante la librería `pickle` para poder reutilizarlo en producción sin necesidad de reentrenar.

---

## 4. Métricas de Evaluación y Resultados

Sobre el conjunto de prueba (`X_test`, 34 muestras), se evalúa el desempeño mediante:

* **Accuracy y Error:**
  * `accuracy_score()`: Mide el porcentaje global de aciertos (`73.53%` en la primera evaluación / `85%` tras optimizar).
  * `Error = 1 - accuracy`: Porcentaje de fallos (`26.47%`).
* **Matriz de Confusión (`confusion_matrix`):**
  * Tabla $3 \times 3$ que cruza valores reales frente a predicciones. También se visualiza normalizada (`normalize='true'`) para interpretar los aciertos y errores en términos porcentuales.
* **Matriz de Confusión Multietiqueta (`multilabel_confusion_matrix`):**
  * Desglosa el problema multiclase en **tres matrices binarias individuales** ($2 \times 2$, una por cada clase bajo el enfoque *One-vs-Rest*), permitiendo analizar los Verdaderos Positivos (TP), Falsos Positivos (FP), Verdaderos Negativos (TN) y Falsos Negativos (FN) de cada sistema operativo por separado.
* **Reporte de Clasificación (`classification_report`):**
  * Resume **Precision**, **Recall**, **F1-Score** y **Support** (número de muestras reales) para cada clase, además de los promedios globales (`macro avg` y `weighted avg`).

---

## 5. Inferencia con Nuevos Registros

Para predecir la clase de un usuario nuevo (`duracion=8, paginas=5, acciones=5, valor=2`), se construye un `DataFrame` con las mismas columnas de entrenamiento y se pasa su array de valores (`X_new.values`) a:
* `model.predict(X_new.values)` $\rightarrow$ Predice la clase **`2` (Mac)**.
* `model.predict_proba(X_new.values)` $\rightarrow$ Confirma una probabilidad del **`99.99%`** (`0.999998`) para dicha clase.








<hr>









# 🖼️ Clasificación de Imágenes: Reconocimiento de Dígitos Manuscritos (0 al 9)

Implementación de un modelo de **clasificación supervisada multiclase** utilizando **Regresión Logística** (`scikit-learn`) para reconocer dígitos escritos a mano (del `0` al `9`) a partir de imágenes en escala de grises.

---

## 1. Descripción del Dataset (`load_digits`)

Se utiliza el dataset clásico de reconocimiento óptico de dígitos manuscritos de UCI ML integrado en `sklearn.datasets`:

* **Total de muestras:** **1,797 imágenes** sin valores nulos.
* **Dimensionalidad y características (`X`):**
  * Cada imagen tiene una resolución de **$8 \times 8$ píxeles**, lo que equivale a un vector unidimensional de **64 características** (`shape = (1797, 64)`).
  * Cada píxel contiene un valor entero entre **`0` y `16`** que representa su intensidad en escala de grises (generado originalmente al dividir mapas de bits de $32 \times 32$ en bloques de $4 \times 4$, reduciendo dimensionalidad y aportando invarianza ante pequeñas distorsiones).
* **Variable objetivo (`y` / `target`):**
  * **10 clases categóricas** correspondientes a los dígitos enteros del **`0` al `9`** (`shape = (1797,)`).
  * **Dataset balanceado:** Cada dígito representa aproximadamente el **10%** del total de muestras (entre el `9.68%` y el `10.18%` por clase).

### Estructura del objeto `digits`:
* `digits.data`: Matriz plana de $1797 \times 64$ con los valores de los píxeles listos para entrenar el modelo.
* `digits.images`: Matrices bidimensionales de $8 \times 8$ útiles para representar visualmente los números.
* `digits.target`: Etiquetas reales de cada imagen (`0` a `9`).
* `digits.DESCR`: Documentación técnica completa del dataset.

---

## 2. Procesamiento y Visualización de Imágenes

Para poder visualizar las imágenes almacenadas como vectores planos de 64 elementos:
1. Se utiliza `np.reshape(image, (8, 8))` para devolver cada vector a su matriz bidimensional original de $8 \times 8$ píxeles.
2. Se grafican con `matplotlib.pyplot.imshow(..., cmap='binary')` (o `plt.cm.gray`) para representar los niveles de intensidad de tinta frente al fondo.

---

## 3. Entrenamiento del Modelo

### 1. División Train / Test (`train_test_split`)
* Se divide el conjunto de datos en **75% para entrenamiento** (`1,347` imágenes, `86,208` valores de píxeles en total) y **25% para prueba** (`450` imágenes), usando `random_state=0` para asegurar la reproducibilidad de los resultados.

### 2. Regresión Logística Multiclase (`LogisticRegression`)
* Se instancia el clasificador con **`max_iter=10000`** para garantizar que el algoritmo de optimización tenga suficientes iteraciones para converger en un espacio de 64 dimensiones y 10 clases.
* El atributo `logisticRegr.classes_` confirma las 10 clases aprendidas por el modelo: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`.

---

## 4. Inferencia y Predicción Probabilística

El modelo permite realizar predicciones tanto discretas como probabilísticas sobre el conjunto de prueba (`x_test`):

* **`predict()`:** Devuelve directamente el dígito con mayor probabilidad estimada para cada imagen.
* **`predict_proba()`:** Devuelve un vector de **10 probabilidades** por imagen (una por cada dígito del `0` al `9`), donde la suma de todas las probabilidades es `1.0`.
  * *Ejemplo:* Para una imagen cuya etiqueta real es `9`, el modelo asigna una probabilidad redondeada de `[0., 0., 0., 0., 0., 0., 0., 0., 0., 1.]` (`99.998%` de confianza para la clase `9`).

---

## 5. Evaluación del Rendimiento y Métricas

Al tratarse de un **dataset balanceado**, el *Accuracy* es una métrica fiable y representativa, complementándose con un análisis detallado por clase:

* **Accuracy Global (`score()`):** El modelo alcanza un **95.33%** de acierto sobre las `450` imágenes de prueba (`0.9533`).
* **Matriz de Confusión ($10 \times 10$):**
  * **Eje vertical (filas):** Etiquetas reales (*Actual label*) — permite identificar **Falsos Negativos (FN)**.
  * **Eje horizontal (columnas):** Etiquetas predichas (*Predicted label*) — permite identificar **Falsos Positivos (FP)**.
  * Se representa tanto en valores absolutos como normalizada (`normalize='true'`) mediante un mapa de calor (`seaborn.heatmap`) para visualizar rápidamente en qué dígitos se concentra el error (por ejemplo, confusiones ocasionales entre el `8` y el `1`, o el `2` y el `3`).
* **Matriz de Confusión Multietiqueta (`multilabel_confusion_matrix`):**
  * Genera **10 matrices binarias de $2 \times 2$** (una por cada dígito bajo el esquema *One-vs-Rest*), desglosando `TN`, `FP`, `FN` y `TP` de forma aislada para cada número.
* **Reporte de Clasificación (`classification_report`):**
  * Detalla **Precision**, **Recall**, **F1-Score** y **Support** para cada uno de los 10 dígitos:
    * **Mejor rendimiento:** El dígito **`0`** logra un `1.00` (100%) en *Precision*, *Recall* y *F1-Score*.
    * **Menor rendimiento:** El dígito **`8`** obtiene un `0.90` en *Precision*, *Recall* y *F1-Score*, siendo el número más propenso a confundirse con otros trazos.






<hr>











# Machine Learning: Árboles de Decisión (Decision Trees)

## 1. Contexto dentro del Machine Learning
Los árboles de decisión pertenecen al grupo de algoritmos de **Aprendizaje Supervisado**, dentro del cual existen dos tareas principales:
* **Regresión:** Predicción de valores numéricos continuos.
* **Clasificación:** Predicción de categorías o clases discretas.

*(Nota: Otros paradigmas del Machine Learning incluyen el Aprendizaje No Supervisado —clusterización y reducción de dimensionalidad— y el Aprendizaje por Refuerzo).*

---

## 2. Definición y Características Principales
Un árbol de decisión es un algoritmo con las siguientes propiedades fundamentales:
* **Supervisado:** Aprende a partir de datos etiquetados.
* **White Box (Caja Blanca):** Es intrínsecamente explicable; sus reglas de decisión son fáciles de seguir e interpretar por humanos.
* **Versátil:** Sirve tanto para problemas de **Clasificación** como de **Regresión**.
* **No Lineal:** Es capaz de capturar relaciones complejas y no lineales entre las variables, dividiendo el espacio de datos en regiones rectangulares.

---

## 3. Terminología Clave
* **Algoritmo CART (Classification and Regression Trees):** Algoritmo utilizado por defecto en librerías como `scikit-learn`. Genera árboles binarios (cada nodo se divide en exactamente dos ramas) y sirve tanto para clasificación como para regresión.
* **Root Node (Nodo Raíz):** Representa la totalidad de la muestra de datos inicial, la cual se irá subdividiendo.
* **Decision Node (Nodo de Decisión):** Nodo intermedio que evalúa una condición y se subdivide en otros subnodos.
* **Terminal Node / Leaf Node (Nodo Terminal u Hoja):** Nodo final que no se puede subdividir más y que contiene la predicción final.
* **Splitting (División):** Proceso de dividir un nodo en dos ramas basándose en condiciones lógicas de tipo `if-else`.
* **Depth (Profundidad del árbol):** Número de niveles que tiene el árbol desde la raíz hasta las hojas más lejanas.

---

## 4. Funcionamiento: Decision Tree Classifier (Clasificación)

### Proceso de construcción
1. **Selección inicial:** Se divide el espacio muestral utilizando la variable más predictiva (la que mejor separa las clases de los datos).
2. **Recursividad:** Tras la primera división, el árbol repite el proceso en el siguiente nivel con la siguiente variable que mejor separe los datos de cada subnodo.
3. **Criterios de parada:** El crecimiento del árbol se detiene cuando ocurre alguna de estas condiciones:
   * Todos los elementos de un nodo pertenecen a la misma clase (clasificación perfecta, *cuidado con el sobreajuste*).
   * No es posible encontrar una división adicional que reduzca la impureza del nodo.
   * El árbol alcanza un tamaño o profundidad máxima predefinida.
4. **Predicción:** La clase asignada a un nodo hoja corresponde a la **moda** (clase mayoritaria) de las instancias de entrenamiento que caen en esa región.

### ¿Cómo se eligen los mejores splits?
El algoritmo CART busca el par **(variable $k$, umbral $t_k$)** (por ejemplo: `petal length <= 2.45 cm`) que minimice la suma ponderada de la impureza de sus nodos hijos.

La función de coste que minimiza es:

$$J(k, t_k) = \frac{m_{\text{left}}}{m} G_{\text{left}} + \frac{m_{\text{right}}}{m} G_{\text{right}}$$

Donde:
* $G_{\text{left/right}}$: Mide la impureza del subconjunto izquierdo o derecho.
* $m_{\text{left/right}}$: Número de instancias en el subconjunto izquierdo o derecho.
* $m$: Número total de instancias en el nodo padre.

#### Medidas de Impureza (`criterion` en `scikit-learn`)
* **Impureza de Gini (por defecto):**
  $$\text{Gini} = \sum_{i=1}^{C} f_i (1 - f_i)$$
* **Entropía:**
  $$\text{Entropy} = \sum_{i=1}^{C} -f_i \log(f_i)$$

*(Donde $f_i$ es la frecuencia de la etiqueta $i$ en el nodo y $C$ es el número total de clases únicas).*

---

## 5. Profundidad del Árbol, Overfitting y Pruning

### Riesgo de Overfitting (Sobreajuste)
Los árboles de decisión son **modelos no paramétricos**: hacen muy pocas suposiciones previas sobre la distribución de los datos (a diferencia de la regresión lineal). Debido a esta libertad, si no se restringe su crecimiento, el árbol se ajustará en exceso a los datos de entrenamiento, memorizando el ruido y provocando **overfitting** (bajo error en *train*, pero alto error en *test*).

### Solución: Pruning (Poda)
El *pruning* consiste en limitar la dimensión del árbol para evitar el sobreajuste y mejorar su capacidad de generalización. En `scikit-learn` se controla mediante hiperparámetros como:
* `max_depth`: Limita el número máximo de niveles de profundidad del árbol.
* `min_samples_split`: Número mínimo de muestras que debe tener un nodo para poder dividirse.
* `min_samples_leaf`: Número mínimo de muestras que debe tener un nodo hoja (terminal).
* `max_features`: Número máximo de variables a considerar al buscar la mejor división en cada nodo.

---

## 6. Funcionamiento: Decision Tree Regression (Regresión)
Los árboles regresores funcionan bajo la misma lógica recursiva que los clasificadores, pero con dos diferencias clave:
1. **Predicción:** En lugar de predecir una clase, cada nodo hoja predice un **valor numérico continuo**, el cual corresponde al **promedio** de los valores objetivo ($y$) de las instancias de entrenamiento que caen en ese nodo.
2. **Función de coste:** En lugar de minimizar la impureza (Gini/Entropía), el algoritmo busca dividir los datos minimizando la variación o el **Error Cuadrático Medio (MSE)**.

---

## 7. Explicabilidad: Feature Importance
Al ser un modelo *white box*, una vez entrenado permite conocer la importancia relativa de cada variable predictora mediante el atributo `feature_importances_`:
* Devuelve un valor entre **0 y 1** para cada variable (cuanto más cercano a 1, mayor es su peso en la predicción del *target*).
* Se calcula midiendo cuánto reduce la impureza cada nodo que usa esa variable, ponderado por la probabilidad de alcanzar dicho nodo.
* Este mismo principio se extiende a modelos de ensamble basados en árboles como **Random Forest** o **Gradient Boosting**.

---

## 8. Ventajas e Inconvenientes

| Ventajas | Inconvenientes |
| :--- | :--- |
| **Eficiencia:** Computacionalmente rápidos de entrenar y predecir. | **Precisión limitada:** Superados por modelos más complejos (ensembles o redes neuronales). |
| **Poco preprocesado:** No requieren escalar, normalizar ni estandarizar variables. | **Inestabilidad:** Muy sensibles a pequeñas variaciones en los datos de entrenamiento. |
| **Robustez:** Resisten bien la presencia de *outliers* y variables irrelevantes. | **Propensos al overfitting:** Si no se limita su tamaño, memorizan los datos. |
| **Interpretabilidad:** Si son poco profundos, son muy fáciles de entender y visualizar. | **Pérdida de claridad al crecer:** Árboles muy grandes se vuelven difíciles de interpretar. |
| **Flexibilidad de datos:** Funcionan tanto con pocos como con muchos datos de entrenamiento. | **Propagación de errores:** Como cada *split* depende del anterior, un error arriba afecta a todo el subárbol. |

---

## 9. Conclusiones Prácticas y Recursos
* **Valor en negocio:** Aunque existen algoritmos más precisos, los árboles de decisión son ideales para explicar resultados a usuarios de negocio gracias a su visualización intuitiva y su explicabilidad (`feature_importances_`).
* **Base fundamental:** Comprender su funcionamiento es imprescindible para dominar algoritmos avanzados basados en combinaciones de árboles, como **Random Forest**, **Gradient Boosting** o **XGBoost**.
* **Importancia del EDA:** Realizar un buen análisis exploratorio previo ayuda a decidir si la frontera de decisión de los datos se adapta mejor a cortes ortogonales (árboles) o a tendencias continuas (regresión lineal).
* **Recurso visual recomendado:** [A Visual Introduction to Machine Learning (R2D3)](http://r2d3.us)









<hr>







# Práctica: Árboles de Decisión con Scikit-Learn (Decision Trees)

---

## 1. Configuración y Entorno de Trabajo
Para garantizar la reproducibilidad de los experimentos y la correcta visualización de las fronteras de decisión, se establecen las siguientes bases:
* **Reproducibilidad:** Se fija una semilla aleatoria (`np.random.seed(42)`) para obtener resultados consistentes entre ejecuciones.
* **Librerías principales:** Uso de `numpy`, `matplotlib` y `scikit-learn` (específicamente `DecisionTreeClassifier` y `DecisionTreeRegressor`).

---

## 2. Clasificación con Árboles de Decisión (`DecisionTreeClassifier`)

### Entrenamiento y Visualización
* **Dataset utilizado:** Conjunto de datos **Iris**, tomando únicamente dos características (*features*): longitud del pétalo (`petal length`) y ancho del pétalo (`petal width`) para clasificar entre tres especies (`setosa`, `versicolor`, `virginica`).
* **Interpretabilidad (White Box):** Mediante `sklearn.tree.plot_tree(..., filled=True)` es posible visualizar la estructura exacta del árbol, incluyendo las condiciones de corte, el índice de impureza de Gini, el número de muestras (`samples`), la distribución por clase (`value`) y la clase predicha (`class`).
* **Fronteras de decisión ortogonales:** Al graficar las regiones de decisión, se observa que los árboles dividen el espacio de características mediante **líneas rectas perpendiculares a los ejes** (cortes ortogonales en cada nivel de profundidad `Depth=1`, `Depth=2`, etc.).

### Predicción de Clases y Probabilidades
Un árbol entrenado ofrece dos métodos principales para realizar inferencias sobre nuevas instancias (por ejemplo, una flor con pétalo de `4 cm` de largo y `1.9 cm` de ancho):
1. **Estimación de probabilidades (`predict_proba`):** Calcula la proporción de instancias de cada clase que caen en el nodo hoja correspondiente (ej. `[0.0, 0.333, 0.667]`).
2. **Predicción directa (`predict`):** Devuelve la clase con mayor probabilidad (la moda del nodo hoja; en el ejemplo anterior, la clase `2` correspondiente a *Iris virginica*).

---

## 3. Limitaciones e Inestabilidad de los Árboles de Decisión

### Sensibilidad a variaciones en los datos de entrenamiento
Los árboles de decisión tienen una **alta varianza**: pequeños cambios en el conjunto de entrenamiento pueden generar estructuras de árbol completamente distintas.
* **Experimento realizado:** Al eliminar una única instancia específica del dataset Iris (la flor *Iris versicolor* más ancha, con pétalos de `4.8 cm x 1.8 cm`) y reentrenar el modelo, las fronteras de decisión cambian drásticamente (pasando de cortes verticales y horizontales escalonados a cortes puramente horizontales).

### Sensibilidad a la rotación de los datos
Debido a que los árboles siempre realizan divisiones perpendiculares a los ejes de coordenadas, son muy sensibles a la orientación de los datos:
* **Experimento realizado:** Se generó un conjunto de datos linealmente separable por una línea vertical ($x_1 > 0$). El árbol lo resolvió con un único corte limpio. Sin embargo, al rotar exactamente esos mismos datos **45 grados** ($\pi/4$), el árbol se vio obligado a crear una frontera de decisión en forma de "escalera" con múltiples cortes innecesarios, reduciendo su capacidad de generalización.
* **Solución habitual:** Aplicar **PCA (Análisis de Componentes Principales)** antes de entrenar el árbol suele orientar mejor los datos respecto a los ejes.

---

## 4. Regularización y Control del Overfitting
Al ser modelos **no paramétricos**, si no se restringe su crecimiento, los árboles se adaptan en exceso a los datos de entrenamiento (*overfitting*).
* **Experimento realizado (Dataset `make_moons` con ruido):**
  * **Sin restricciones (hiperparámetros por defecto):** El árbol memoriza los puntos atípicos (*outliers*) y crea regiones aisladas y complejas para clasificar cada dato individual, provocando sobreajuste.
  * **Con regularización (`min_samples_leaf=4`):** Al exigir un mínimo de 4 muestras por nodo hoja, se eliminan los cortes extremos provocados por el ruido, logrando fronteras mucho más suaves que **generalizan mejor** ante datos nuevos.

---

## 5. Regresión con Árboles de Decisión (`DecisionTreeRegressor`)

### Funcionamiento y Predicción por Escalones
Para problemas de regresión (probado sobre una función cuadrática con ruido aleatorio: $y = 4(x - 0.5)^2 + \text{ruido}$), el modelo se comporta de la siguiente manera:
* **Predicción constante por región:** En lugar de ajustar una curva continua, el árbol divide el rango de la variable $x$ en intervalos y predice un **valor constante** (el promedio de los valores $y$ de esa región), generando una gráfica con forma de **función escalonada**.
* **Impacto de la profundidad (`max_depth`):**
  * Con `max_depth=2`, el árbol divide el espacio en 4 regiones (escalones).
  * Con `max_depth=3`, el árbol subdivide cada región anterior, generando 8 escalones que se aproximan más a la curva cuadrática.

### Regularización en Regresión
Al igual que en clasificación, un árbol regresor sin restricciones (`DecisionTreeRegressor()`) sufre un severo **overfitting**, generando decenas de escalones irregulares que intentan pasar por cada punto de ruido del entrenamiento. Al aplicar regularización con `min_samples_leaf=10`, el modelo ignora el ruido individual y produce una aproximación escalonada limpia y representativa de la tendencia real.

---

## 6. Resumen de Hiperparámetros Clave para Ajuste (*Tuning*)
Para optimizar un árbol de decisión (por ejemplo, mediante `GridSearchCV`), los principales hiperparámetros de control son:
* `criterion`: Función para medir la calidad de una división (`"gini"` o `"entropy"` en clasificación; `"squared_error"`/MSE en regresión).
* `max_depth`: Profundidad máxima permitida para el árbol.
* `min_samples_leaf`: Número mínimo de muestras requeridas para formar un nodo hoja (muy efectivo para suavizar el modelo y evitar *overfitting*).
* `min_samples_split`: Número mínimo de muestras necesarias para que un nodo interno pueda dividirse.









<hr>









# Machine Learning – Ensembling

## 📖 Introducción y Concepto Básico

Los **modelos ensamblados** (*ensemble models*) combinan las decisiones de múltiples modelos individuales para mejorar su **precisión y estabilidad**. Se caracterizan por comportarse muy bien y reducir significativamente la **varianza** (*variance*), siendo los algoritmos más utilizados para ganar competiciones como las de Kaggle.

### La analogía del concurso de televisión
Imagina un concurso en el que 7 participantes responden a 5 preguntas de forma individual, obteniendo porcentajes de acierto bajos de manera aislada (entre el **40% y el 60%**). Sin embargo, al aplicar un sistema de **votación mayoritaria** en cada pregunta, el equipo alcanza un **80% de aciertos**. 
* **Conclusión:** Un conjunto de modelos débiles trabajando en equipo supera el rendimiento de cada modelo por separado.

---

## 🗂️ Clasificación de los Ensembles

Existen dos grandes familias de métodos de ensamblado, disponibles en `scikit-learn` (`sklearn`) tanto para **clasificación** como para **regresión**:

1. **Métodos Paralelos (Votación):** Varios modelos trabajan de forma independiente y en paralelo, agregando sus salidas (*outputs*) al final.
   * **Distintos modelos (*Voting*):** Se combinan algoritmos de diferente naturaleza (ej. Regresión Logística, SVM, Árboles de Decisión).
   * **Mismos modelos:** Todos los estimadores son del mismo tipo (ej. varios `DecisionTree` o `LogisticRegression`) y se diferencian por el muestreo de datos:
     * **Bagging:** Muestreo **con** reemplazamiento (*bootstrapping*).
     * **Pasting:** Muestreo **sin** reemplazamiento.
2. **Métodos Secuenciales (*Boosting*):** Los modelos se entrenan uno tras otro. El *output* (y los errores) de un modelo sirven de *input* para el siguiente, corrigiendo progresivamente los fallos del predecesor.

---

## 🗳️ Algoritmos Paralelos: Votación, Bagging y Pasting

### 1. ¿Cómo se realizan las predicciones?
* **Clasificación – Hard Voting:** Se elige la clase más votada por los modelos (se calcula la **moda**).
* **Clasificación – Soft Voting:** Se promedian las probabilidades predichas por cada modelo para cada clase y se selecciona la clase con la **probabilidad media más alta**.
* **Regresión:** Se calcula la **media aritmética** de las predicciones de todos los modelos.

### 2. Voting (Modelos distintos)
Combina predictores diversos entrenados sobre el mismo conjunto de datos.
* **Implementación en `sklearn`:** `VotingClassifier` y `VotingRegressor`.

### 3. Bagging (*Bootstrap Aggregating*) y Pasting
Entrenan múltiples instancias del **mismo algoritmo** sobre distintos subconjuntos aleatorios del *dataset* de entrenamiento:
* **Bagging:** Utiliza muestreo **con reemplazamiento** (una misma observación puede aparecer varias veces en el entrenamiento de un mismo modelo).
* **Pasting:** Utiliza muestreo **sin reemplazamiento**. Por lo general, **Bagging suele ofrecer mejores resultados** que Pasting.
* **Implementación en `sklearn`:** `BaggingClassifier` y `BaggingRegressor` (para aplicar Pasting basta con configurar el hiperparámetro `bootstrap=False`).

---

## 🌲 Random Forest

Es el algoritmo de *bagging* más popular y utiliza **árboles de decisión** como estimadores base (`RandomForestClassifier` y `RandomForestRegressor`).

### Funcionamiento paso a paso:
1. Se define la cantidad total de árboles que se van a entrenar (`n_estimators`).
2. Se aplica **bootstrapping**: cada árbol se entrena con una muestra aleatoria con reemplazamiento del conjunto de entrenamiento (*train*).
3. En cada división (*split*) de un nodo, cada árbol evalúa únicamente un **subconjunto aleatorio de características** (*features*), configurable en `sklearn`.
4. Una vez entrenados todos los árboles, se agrega el resultado mediante el sistema de votación de *bagging* (moda en clasificación, media en regresión).

### Feature Importance (Importancia de las características)
Random Forest permite medir cuánto aporta cada *feature* a las predicciones finales calculando la reducción media de impureza (**Gini** o **entropía**) que genera a lo largo de todos los árboles. `sklearn` normaliza estos valores para que su suma sea **1** (las variables más influyentes tendrán valores más cercanos a 1).

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

iris = load_iris()
rnd_clf = RandomForestClassifier(n_estimators=500, n_jobs=-1)
rnd_clf.fit(iris["data"], iris["target"])

for name, score in zip(iris["feature_names"], rnd_clf.feature_importances_):
    print(name, score)
```
*(Ejemplo de salida en Iris: `petal length` ~0.44 y `petal width` ~0.42 son las variables más determinantes).*

---

## 🚀 Algoritmos Secuenciales: Boosting

A diferencia del *bagging* (modelos independientes), en el **Boosting** existe una dependencia secuencial: cada modelo intenta corregir las debilidades y errores de su predecesor. Los algoritmos principales son **AdaBoost**, **Gradient Boosting** y **XGBoost**.

### 1. AdaBoost (*Adaptive Boosting*)
Entrena secuencialmente modelos iguales (generalmente árboles de decisión) poniendo el foco en las observaciones mal clasificadas. La predicción final es una **combinación lineal ponderada** de todos los estimadores según su peso $\alpha$:

$$y = \alpha_1 \cdot \text{Modelo}_1 + \alpha_2 \cdot \text{Modelo}_2 + \dots + \alpha_n \cdot \text{Modelo}_n$$

#### Proceso de entrenamiento:
1. **Ponderación inicial:** Se asigna el mismo peso inicial $w^{(i)} = \frac{1}{m}$ a todas las $m$ observaciones del *dataset* (se pasa mediante `.fit(sample_weight)`).
2. **Tasa de error ponderada ($r_j$):** Se entrena el modelo y se calcula la proporción de pesos de los fallos respecto al peso total:
   *(Cuanto más cercano a 0, mejor es el predictor).*
3. **Peso del estimador ($\alpha_j$):** Se calcula la importancia que tendrá este modelo en la votación final usando el *learning rate* ($\eta$):
   $$\alpha_j = \eta \log \frac{1 - r_j}{r_j}$$
   * Si $r = 0.5$ (aleatorio) $\rightarrow \alpha = 0$.
   * Si $r < 0.5$ (buen estimador) $\rightarrow \alpha > 0$ (mayor peso cuanto más preciso).
   * Si $r > 0.5$ (mal estimador) $\rightarrow \alpha < 0$.
4. **Actualización de pesos de las observaciones:** Se penalizan los errores aumentando su peso para que el siguiente modelo les preste más atención.
5. **Normalización:** Se normalizan todos los pesos $w^{(i)}$ para que vuelvan a sumar 1 y se repite el ciclo con el siguiente estimador.

### 2. Gradient Boosting
Al igual que AdaBoost, entrena árboles de decisión de forma secuencial y la salida final es la suma de todos los estimadores. Sin embargo, en lugar de modificar los pesos de las observaciones en cada iteración, **Gradient Boosting entrena cada nuevo árbol para predecir y minimizar los errores residuales (residuos) del modelo anterior**:
* **Árbol 1:** Se entrena con $(X, y)$ y obtiene los residuos $r_1 = y - \hat{y}_1$.
* **Árbol 2:** Se entrena con $(X, r_1)$ para predecir esos errores, generando nuevos residuos $r_2 = r_1 - \hat{r}_1$.
* **Árbol $N$:** Se entrena con $(X, r_{N-1})$ hasta minimizar el error global.

---

## 📚 Bibliografía y Recursos Recomendados
* **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow** – *Capítulo 7: Ensemble Learning and Random Forests* ([O'Reilly](https://oreilly.com))
* [Simple Guide for Ensemble Learning Methods – Towards Data Science](https://towardsdatascience.com)
* [How Does XGBoost Work? – Towards Data Science](https://towardsdatascience.com)
* [Visualización interactiva de Random Forest](https://github.io)








<hr>








# Práctica: Modelos de Ensamblado (*Ensembles*) en Python

Implementación práctica y los conceptos clave de los principales algoritmos de **Ensemble Learning** utilizando `scikit-learn` y `xgboost` aplicados sobre dos problemas:
1. **Clasificación:** Predicción de supervivencia en el dataset del Titanic (`titanic_modified.csv`).
2. **Regresión:** Predicción del precio de viviendas (`USA_Housing.csv`).

---

## 1. Voting Classifier (`VotingClassifier`)

El sistema de votación combina las predicciones de múltiples clasificadores de distinta naturaleza (Regresión Logística, Random Forest, SVM, Árbol de Decisión, etc.).

### Proceso de implementación
1. Declarar individualmente cada uno de los clasificadores que participarán en el ensamblado.
2. Agrupar los estimadores en una lista de tuplas con el formato `[('identificador', modelo)]`.
3. Instanciar y entrenar el `VotingClassifier`.

### Tipos de votación
* **Hard Voting (`voting='hard'`):** Tiene en cuenta únicamente la clase final predicha por cada modelo y elige la más votada (mayoría).
* **Soft Voting (`voting='soft'`):** Tiene en cuenta las probabilidades predichas por cada clasificador. Por defecto, `sklearn` utiliza *soft voting* si todos los modelos lo soportan.
  * *Nota técnica sobre SVM:* `SVC` no calcula probabilidades por defecto, por lo que es necesario instanciarlo con `probability=True` (lo que hace que realice internamente una validación cruzada para estimarlas).

### Resultados obtenidos en el notebook (Accuracy)
* **Hard Voting:** `0.7933` (similar a los mejores modelos individuales).
* **Soft Voting:** `0.8045` (supera a todos los modelos individuales por separado, incluyendo Regresión Logística con `0.7989`).

```python
from sklearn.ensemble import VotingClassifier

estimators = [('lr', log_clf), ('rf', rnd_clf), ('svc', svm_clf)]
soft_voting_clf = VotingClassifier(estimators=estimators, voting='soft')
soft_voting_clf.fit(X_train, y_train)
```

---

## 2. Bagging Classifier (`BaggingClassifier`)

A diferencia del *Voting*, en **Bagging** (*Bootstrap Aggregating*) se utiliza **siempre el mismo tipo de algoritmo** (habitualmente árboles de decisión) entrenado sobre distintas muestras aleatorias con reemplazamiento.

* **Rendimiento:** Un conjunto de 300 árboles de profundidad 3 entrenados con *bootstrapping* alcanza un *accuracy* de `0.8101`, superando claramente a un único `DecisionTreeClassifier` con los mismos parámetros (`0.7709`).

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

bag_clf = BaggingClassifier(
    estimator=DecisionTreeClassifier(max_depth=3, random_state=42),
    n_estimators=300, # Cantidad de modelos
    max_samples=100,  # Muestras utilizadas en bootstrapping
    bootstrap=True,   # Muestreo con reemplazamiento
    random_state=42
)
```

---

## 3. Random Forest (`RandomForestClassifier` y `RandomForestRegressor`)

Es la implementación optimizada de *bagging* con árboles de decisión. Cuenta con todos los hiperparámetros propios de un `DecisionTree` combinados con los de un algoritmo de *Bagging*.

### Importancia de características (*Feature Importance*)
En cada división (*split*) de los árboles se calcula el **IG (*Information Gain*)** midiendo la entropía antes y después de la división. `sklearn` pondera esta ganancia de información en cada *split* según la variable utilizada para obtener la importancia relativa de cada *feature* (`rnd_clf.feature_importances_`).

### Hiperparámetros clave en Random Forest
1. **`n_estimators`:** Número de árboles que participarán en las votaciones. Cuantos más, mejor, ya que **no producen overfitting**. Resulta especialmente útil en datasets complejos, aunque más de 200 suele ser redundante.
2. **`max_depth`:** Profundidad máxima de los árboles. A mayor profundidad, mayor complejidad del modelo pero menor capacidad de generalización. Lo habitual es no superar valores de 20 o 30.
3. **`max_features`:** Número de características a evaluar en cada *split*. Cuanto más bajo, mejor generaliza el modelo y menor es el *overfitting*. Debe ser siempre menor que el total de *features* del dataset o lanzará un error.
4. **`min_samples_split`:** Cantidad mínima de muestras que debe tener un nodo antes de dividirse (por defecto `2`). Valores bajos (`< 50`) suelen dar buenos resultados; valores altos mejoran la generalización a costa de reducir precisión.
5. **`min_samples_leaf`:** Cantidad mínima de muestras permitidas en un nodo hoja (*leaf node*, nodo terminal). Valores bajos (`< 50`) funcionan bien.

---

## 4. AdaBoost (`AdaBoostClassifier` y `AdaBoostRegressor`)

Entrena estimadores de forma secuencial donde cada modelo intenta corregir los errores de su predecesor, calculando también la importancia de variables (`feature_importances_`).

### Hiperparámetros clave en AdaBoost
1. **`n_estimators`:** Número de árboles que participan en la corrección secuencial. Si se corrige el error por completo, el entrenamiento se detiene. Valores superiores a 100 suelen provocar *overfitting*, dependiendo del volumen y complejidad de los datos.
2. **`learning_rate`:** Factor de contribución de cada nuevo árbol (no suele superar el valor `1`). Valores altos hacen que cada árbol aporte más (mayor precisión pero más riesgo de *overfitting*).
   * *Nota de rendimiento:* Un `learning_rate` bajo junto con un número muy alto de estimadores no garantiza mayor precisión y sí conlleva un **alto coste computacional**.
3. **`algorithm`:** Puede ser `'SAMME'` o `'SAMME.R'`. `'SAMME.R'` utiliza las probabilidades predichas para actualizar los modelos aditivos (análogo al *soft voting*) y converge más rápido que `'SAMME'`, que utiliza directamente las clases predichas (*hard voting*).
4. **`estimator`:** Modelo base utilizado (por defecto un árbol de decisión, aunque admite otros como `SVC` o `LogisticRegression`).
5. **`max_depth`:** **No es un hiperparámetro directo de `AdaBoostClassifier`**, sino del `DecisionTreeClassifier` base. Se debe configurar previamente el árbol con la profundidad deseada y pasarlo como `estimator`. A mayor profundidad, mayor precisión pero mayor *overfitting*.

---

## 5. Gradient Boosting (`GradientBoostingClassifier` y `GradientBoostingRegressor`)

A diferencia de AdaBoost, **Gradient Boosting funciona exclusivamente con árboles de decisión** (no permite cambiar el estimador base), por lo que sus hiperparámetros incluyen directamente los del árbol.

### Funcionamiento mediante residuos
En lugar de reponderar observaciones, cada nuevo árbol se entrena para predecir los **errores residuales** del conjunto anterior:
1. El primer árbol $h_1(x)$ se entrena sobre $(X, y)$.
2. El segundo árbol $h_2(x)$ se entrena sobre los residuos $y_2 = y - h_1(x)$.
3. El tercer árbol $h_3(x)$ se entrena sobre los nuevos residuos $y_3 = y_2 - h_2(x)$.
4. La predicción final es la suma de todos los árboles: $h(x) = h_1(x) + h_2(x) + h_3(x)$.

### Hiperparámetros clave en Gradient Boosting
1. **`n_estimators`:** Número de árboles secuenciales (valores > 100 suelen tender al sobreajuste).
2. **`learning_rate`:** Controla cuánto aporta cada árbol a la corrección. Un *learning rate* muy bajo con muchos estimadores dispara el coste computacional sin asegurar mejoría.
3. **`max_depth`:** Controla la complejidad de cada árbol individual (mayor profundidad = mayor precisión y mayor *overfitting*).
4. Admite además todos los hiperparámetros de regularización de árboles vistos en **Random Forest** (`max_features`, `min_samples_split`, `min_samples_leaf`).

---

## 6. XGBoost (`XGBClassifier` y `XGBRegressor`) y LightGBM

**XGBoost** (*Extreme Gradient Boosting*) es una implementación avanzada y optimizada de Gradient Boosting que destaca por:
* Permitir **regularización** nativa del modelo para evitar el sobreajuste.
* **Manejar valores nulos (*missings*) de forma automática**, evitando la necesidad de limpiar completamente el dataset antes de entrenar.
* Obtener los mejores resultados en el notebook tanto en regresión (`MAE: 40,058` frente a `49,660` de GradientBoosting y `122,085` de RandomForest) como en clasificación (`Accuracy: 0.8156`).

### Hiperparámetros clave en XGBoost
1. **`n_estimators`:** Número de rondas/árboles de boosting (igual que en Gradient Boosting).
2. **`booster`:** Tipo de modelo que se ejecuta en cada iteración. Puede ser basado en árboles (`gbtree`, el más habitual y efectivo) o lineal (`gblinear`).
3. **`learning_rate` (o `eta`):** Tasa de aprendizaje equivalente al `learning_rate` de Gradient Boosting.
4. **`max_depth`:** Profundidad máxima de los árboles.

### Recursos adicionales mencionados en el notebook
* [Documentación oficial de XGBoost (API de Scikit-Learn)](https://readthedocs.io)
* [Guía completa de ajuste de hiperparámetros en XGBoost (Analytics Vidhya)](https://analyticsvidhya.com)
* [Documentación oficial de LightGBM](https://readthedocs.io)







<hr>










# Machine Learning: Algoritmo KNN (K-Nearest Neighbors)

## 📌 ¿Qué es el KNN?
* **Definición:** KNN (*K-Nearest Neighbors* o K vecinos más cercanos) es un método de **clasificación supervisada** que estima la probabilidad *a posteriori* de que un elemento $x$ pertenezca a una clase $C_j$, basándose en la información proporcionada por el conjunto de datos seleccionado.
* **Criterio de decisión:** La clasificación se calcula mediante un **voto de mayoría simple** de los vecinos más cercanos a cada punto. A un nuevo punto de consulta se le asigna la clase que tenga mayor número de representantes dentro de sus $K$ vecinos más próximos.

---

## ⚙️ ¿Cómo funciona?
* **Métrica de distancia:** Por defecto, el criterio habitual para medir la proximidad es la **distancia Euclídea**.
* **Implementación (Scikit-Learn):** Utiliza un aprendizaje basado en los $K$ vecinos más cercanos de cada punto de consulta, donde $K$ es un número entero definido por el usuario.
* **Paridad de $K$:** Se recomienda utilizar **números impares** para evitar empates en la votación de clases.
* **Lazy Learning Algorithm (Aprendizaje Perezoso):** El algoritmo no realiza una fase de entrenamiento tradicional; simplemente almacena el dataset en memoria. Todo el coste computacional ocurre en el momento de realizar la predicción.
* **Ventajas y características:**
  * Funciona muy bien con **datasets pequeños**.
  * No requiere hacer suposiciones previas sobre la distribución de los datos.
  * Es altamente recomendable **escalar las variables** antes de aplicarlo.

---

## 📏 Distancia Euclídea
Es la métrica más utilizada para calcular la separación entre las muestras de prueba y los datos almacenados, siendo aplicable en espacios $n$-dimensionales.

* **Fórmula en 2 dimensiones** entre $(x_1, y_1)$ y $(x_2, y_2)$:
  $$d = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}$$

* **Fórmula general ($n$-dimensional)** entre $P=(p_1, p_2, \dots, p_n)$ y $Q=(q_1, q_2, \dots, q_n)$:
  $$d_E(P, Q) = \sqrt{(p_1 - q_1)^2 + (p_2 - q_2)^2 + \dots + (p_n - q_n)^2} = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$

---

## 🎯 Selección del valor óptimo de $K$ y Overfitting

### ¿Cómo elegir $K$?
* No existe un método estadístico predefinido; la elección depende fundamentalmente de los datos.
* Se aplica una **investigación iterativa**: se inicia con un valor aleatorio de $K$, se calculan resultados y se va ajustando.

### Impacto de $K$ (Sesgo vs. Varianza)
* **Valores muy bajos de $K$ (ej. $K=1$):** Producen **overfitting** (sobreajuste). El modelo memoriza los datos de entrenamiento (error cercano a 0 en *train*), generando límites de decisión muy sensibles, irregulares e inestables ante el ruido.
* **Valores altos de $K$:** Suavizan los límites de decisión, reducen el efecto del ruido y ofrecen rangos de separación más consistentes.
* **Curva del Codo (*Elbow Curve*):** Herramienta visual que compara la tasa de error (*Predictive Error*) en entrenamiento frente a prueba (*Test Data*) a medida que aumenta $K$, permitiendo identificar el punto óptimo donde el error de prueba es mínimo antes de que el modelo pierda capacidad de generalización.

---

## ⚖️ Escalado de Variables
* Los algoritmos basados en distancias son extremadamente sensibles a la magnitud de las variables.
* **El problema:** Si se comparan variables con escalas muy dispares (por ejemplo, *Edad* frente a *Ingresos*), la variable con números más grandes dominará por completo el cálculo de la distancia.
  * *Ejemplo sin escalar:* $\sqrt{(100000 - 80000)^2 + (30 - 25)^2}$ -> La diferencia de ingresos ($20000^2$) anula prácticamente la diferencia de edad ($5^2$).
* **Solución:** Llevar todas las variables a rangos similares aplicando técnicas de preprocesamiento como:
  * **Estandarización** (*StandardScaler*).
  * **Normalización Min-Max** (*MinMaxScaler*).

---

## 📊 Evaluación del Modelo
Dado que variar $K$ altera directamente el rendimiento, se evalúa el desempeño mediante métricas de clasificación estándar:
* **Precisión** (*Accuracy / Precision*)
* **F1-Score**
* **Matriz de confusión**
* **AUC** (*Area Under the Curve*)

> **⚠️ Limitación importante:** El algoritmo presenta problemas de rendimiento y altos tiempos de ejecución cuando se trabaja con **datasets muy grandes**.

---

## 📈 KNN Regressor (Regresión)
Además de clasificar, KNN puede utilizarse para predecir valores numéricos continuos:
1. Se calculan las distancias desde cada punto del dataset hasta el punto objetivo (*target*).
2. Se seleccionan los $K$ vecinos más cercanos.
3. El resultado (*output*) de la predicción será la **media aritmética** de los valores objetivo de esos $K$ vecinos.

* **Ejemplo práctico ($K=5$):** Si los 5 vecinos más cercanos tienen pesos (*Weight*) de `77`, `59`, `72`, `60` y `58`, la predicción será:
  $$\text{Predicción} = \frac{77 + 59 + 72 + 60 + 58}{5} = 65.2$$










<hr>








# Implementación Práctica del Algoritmo KNN (K-Nearest Neighbors)

## 📌 Concepto Teórico Base
* **Definición:** El algoritmo **KNN** (*K-Nearest Neighbors*) consiste en buscar los **K puntos más cercanos** a un punto de consulta concreto para poder inferir su valor o categoría.
* **Librería utilizada:** En Python, este modelo de clasificación supervisada se implementa mediante la clase `KNeighborsClassifier` del módulo `sklearn.neighbors` de **Scikit-Learn**.

---

## 📊 Caso Práctico: Predicción de Género según Peso y Altura

### 1. Conjunto de Datos Inicial (*Dataset*)
Se parte de un conjunto de datos de **5 personas** con dos variables predictoras (`Peso` y `Altura`) y una variable objetivo (`Genero`: `'h'` para hombre y `'m'` para mujer):

| Índice | Peso (kg) | Altura (m) | Género |
| :---: | :---: | :---: | :---: |
| **0** | 50 | 1.48 | `m` |
| **1** | 80 | 1.82 | `h` |
| **2** | 90 | 1.85 | `h` |
| **3** | 50 | 1.55 | `m` |
| **4** | 60 | 1.60 | `m` |

### 2. Visualización y Nuevo Punto de Consulta
* Al representar los datos en un gráfico de dispersión (*scatter plot*), se observa cómo las clases (`Hombre` y `Mujer`) se agrupan en zonas diferenciadas del plano bidimensional.
* **Planteamiento del problema:** Se introduce una sexta persona (`punto_nuevo`) de la cual se conoce su **Peso (70 kg)** y su **Altura (1.82 m)**, pero se desconoce su género. El objetivo del modelo es clasificarla basándose en sus vecinos más próximos.

---

## ⚙️ Entrenamiento y Predicción en Python

### Implementación básica con K=3
1. **Instanciación del modelo:** Se define el clasificador indicando el número de vecinos (`n_neighbors=3`).
2. **Separación de variables:**
   * `X`: Características o variables independientes (`Peso`, `Altura`).
   * `y`: Etiqueta o variable objetivo (`Genero`).
3. **Ajuste (`fit`) y Predicción (`predict`):** El algoritmo almacena los datos de entrenamiento y clasifica el nuevo punto.

```python
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# 1. Creación del DataFrame
data = {
    'Peso':,
    'Altura': [1.48, 1.82, 1.85, 1.55, 1.60],
    'Genero': ['m', 'h', 'h', 'm', 'm']
}
df = pd.DataFrame(data)

# 2. Definición de variables predictoras (X) y objetivo (y)
X = df[['Peso', 'Altura']]
y = df['Genero']

# 3. Entrenamiento del modelo con K=3
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

# 4. Predicción para una nueva persona (Peso: 70, Altura: 1.82)
punto_nuevo = pd.DataFrame({'Peso':, 'Altura': [1.82]})
prediction = knn.predict(punto_nuevo)
print(prediction)  # Resultado: ['h']
```

---

## 🔄 Impacto del Hiperparámetro $K$ en la Predicción
Al iterar sobre distintos valores de $K$ (desde $K=1$ hasta $K=5$, el total de muestras disponibles), se demuestra cómo cambia la clasificación del nuevo punto según el número de vecinos evaluados:

| Valor de $K$ | Predicción (`Genero`) | Explicación del comportamiento |
| :---: | :---: | :--- |
| **$K = 1$** | `['h']` | Toma únicamente el vecino más cercano (80 kg, 1.82 m -> `'h'`). |
| **$K = 2$** | `['h']` | Evalúa los 2 vecinos más próximos. |
| **$K = 3$** | `['h']` | Mayoría simple entre los 3 vecinos más cercanos. |
| **$K = 4$** | `['h']` | Evalúa los 4 vecinos más próximos. |
| **$K = 5$** | **`['m']`** | **Cambio de clase:** Al abarcar todo el dataset (5 registros), gana la clase mayoritaria global (3 mujeres frente a 2 hombres). |

> **💡 Conclusión clave:** Elegir un $K$ demasiado grande respecto al tamaño del dataset provoca que el modelo pierda sensibilidad local y termine prediciendo simplemente la clase con mayor frecuencia global.

---

## 🔍 Atributos Útiles del Modelo
* `knn.classes_`: Devuelve un array con las categorías únicas detectadas por el clasificador durante el ajuste (en este caso: `array(['h', 'm'], dtype=object)`).

---

## 🔗 Referencias
* [Documentación oficial de Scikit-Learn: Nearest Neighbors Classification](https://scikit-learn.org)








<hr>









# Machine Learning: Support Vector Machines (SVM)

## 1. Definición y Conceptos Fundamentales

**Support Vector Machines (SVM)** es un algoritmo de aprendizaje supervisado capaz de resolver tanto problemas **lineales como no lineales**, aplicándose a tareas de **clasificación** y **regresión**. Es uno de los modelos más utilizados en Machine Learning debido a su alta versatilidad y precisión.

> ⚠️ **Preprocesamiento importante:** Los algoritmos SVM son muy sensibles al escalado de las variables, por lo que **es fundamental estandarizar o normalizar los datos** antes del entrenamiento.

### Elementos clave de un SVM
* **Hiperplano:** Es un subespacio plano y afín (no tiene por qué pasar por el origen) de dimensión \(p - 1\) que divide el espacio de características en dos mitades.
  * Todos los puntos que caen exactamente sobre el hiperplano cumplen la ecuación:
    \[\beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_p X_p = 0\]
  * Dependiendo de a qué lado del hiperplano caiga una observación, el resultado de la ecuación será mayor que cero (\(> 0\)) o menor que cero (\(< 0\)), determinando así su clase.
* **Margen de decisión:** Es la franja o distancia que separa las clases respecto al hiperplano de decisión (su ancho viene dado por \(\frac{2}{\Vert{}w\Vert{}}\)).
* **Hiperplano óptimo:** Aunque en un problema separable existen infinitos hiperplanos posibles, el hiperplano óptimo es aquel que **maximiza la distancia mínima** entre las observaciones de cada clase y el propio hiperplano (es decir, el que consigue el mayor margen posible, resuelto mediante *optimización dual*).
* **Vectores de soporte (*Support Vectors*):** Son las observaciones críticas situadas en los límites del margen que "sostienen" o definen el hiperplano óptimo. Si estos puntos cambian de posición, el hiperplano también cambiará; por el contrario, mover el resto de observaciones no tiene ningún impacto en el modelo.

---

## 2. Clasificadores de Margen Duro vs. Margen Blando

### Hard Margin Classifier (Margen Duro)
Utiliza un hiperplano óptimo estricto que no permite errores de clasificación. Presenta limitaciones importantes:
* Solo funciona si los datos son **perfectamente separables de forma lineal**.
* Es muy sensible al **overfitting** (sobreajuste).
* Es extremadamente vulnerable a los **outliers** (valores atípicos), ya que un solo punto anómalo puede desplazar drásticamente el hiperplano o hacer imposible la separación.

### Soft Margin Classifier (Margen Blando)
Permite cierta flexibilidad para que el hiperplano no separe las clases de manera perfecta, tolerando que algunas observaciones caigan dentro del margen o incluso en el lado incorrecto.
* En este enfoque, los **vectores de soporte** son tanto los puntos situados sobre el borde del margen como aquellos que lo violan.
* **Control mediante el hiperparámetro `C`:**
  * **Menor valor de `C`:** Mayor flexibilidad y tolerancia a errores. El margen es más ancho, el modelo es más robusto, sufre menos *overfitting* y generaliza mejor.
  * **Mayor valor de `C`:** El modelo es más estricto y estrecha el margen todo lo necesario para minimizar errores en entrenamiento.

---

## 3. Clasificación No Lineal y Kernels (*Nonlinear SVC*)

En la práctica, la mayoría de los problemas reales no son linealmente separables. Una primera alternativa sería añadir nuevas características polinómicas (*feature expansion*), pero esto aumenta excesivamente la complejidad computacional, vuelve lento el entrenamiento y favorece el *overfitting*.

### ¿Qué es un Kernel?
Un **Kernel** es una función matemática que calcula la similitud entre puntos directamente en el espacio original (por ejemplo, 2D), devolviendo un resultado matemáticamente idéntico al que se obtendría proyectando los datos a un espacio de dimensiones superiores (3D o más) para separarlos linealmente.
* *Analogía:* Simula un espacio de mayor dimensión sin obligar al ordenador a transformar físicamente los datos (tener los beneficios de vivir en un palacio 3D pagando el alquiler de un piso 2D).

### Tipos principales de Kernels
1. **Kernel Lineal (`kernel='linear'`):** Asume que los datos pueden separarse mediante una línea recta o hiperplano plano en su espacio original.
2. **Kernel Polinómico (`kernel='poly'`):** Eleva las características a distintas potencias (al cuadrado, al cubo, etc.), calculando relaciones como si los datos estuvieran en un espacio de curvas y parábolas.
3. **Kernel RBF o Gaussiano (`kernel='rbf'`):** Proyecta conceptualmente los datos a un espacio de **infinitas dimensiones**, permitiendo fronteras de decisión altamente flexibles y complejas.

---

## 4. Support Vector Regression (SVR)

El algoritmo SVM también puede utilizarse para problemas de **regresión**. A diferencia de la clasificación (donde se busca mantener los puntos fuera del margen), en **SVR** el objetivo es el inverso: **ajustar el margen ("calle") para que abarque la mayor cantidad posible de muestras** alrededor de la línea de predicción.

* **Hiperparámetro \(\epsilon\) (*Epsilon*):** Controla el ancho de la calle de tolerancia alrededor de la línea de regresión. Un valor de \(\epsilon\) demasiado bajo reduce la tolerancia y provoca que el modelo generalice peor.
* Al igual que en clasificación, admite el uso de **kernels** para modelar relaciones no lineales.

---

## 5. Hiperparámetros Principales en Scikit-Learn

### Parámetros de `SVC` (Clasificación)
```python
from sklearn.svm import SVC

modelo_svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True,
    class_weight=None,
    random_state=42
)
```
* **`kernel`:** Define la función matemática empleada para medir la similitud entre los puntos (`'linear'`, `'poly'`, `'rbf'`, etc.).
* **`C`:** Controla la penalización por errores de clasificación. Un `C` alto hace al modelo muy estricto y estrecha el margen.
* **`gamma`:** Define el alcance de la influencia de un único vector de soporte. Determina si el modelo se fija únicamente en los puntos más cercanos (valores altos, fronteras más ajustadas) o si tiene una visión más global (valores bajos).
* **`probability`:** Si se establece en `True`, aplica internamente la *Calibración de Platt* para habilitar el método `.predict_proba()` y obtener probabilidades de pertenencia a cada clase.
* **`class_weight`:** Permite ajustar los pesos (por ejemplo, `'balanced'`) para penalizar más los errores cometidos sobre la clase minoritaria en datasets desbalanceados.

### Parámetros de `SVR` (Regresión)
```python
from sklearn.svm import SVR

model_svr = SVR(
    kernel='rbf',
    C=10.0,
    epsilon=0.1,
    gamma='scale'
)
```
* **`epsilon`:** Define el ancho de la "calle" o margen de tolerancia alrededor de la línea de predicción dentro del cual no se penalizan los errores.
* **`C`:** Controla cuánto se penaliza a los puntos que se salen fuera de la calle definida por `epsilon`.
* **`kernel` y `gamma`:** Funcionan de manera análoga al clasificador para controlar la no linealidad y el radio de influencia de los puntos.

---

## 6. Ventajas y Desventajas de SVM

| ✅ Ventajas | ❌ Desventajas |
| :--- | :--- |
| **Efectivo en alta dimensionalidad:** Funciona muy bien con muchas *features*. | **Sensible a la proporción muestras/variables:** Rendimiento deficiente si el número de *features* supera al número de muestras ($p > n$). |
| **Eficaz computacionalmente:** Solo depende de los vectores de soporte para definir la frontera. | **Coste de ajuste de hiperparámetros:** Requiere probar muchas combinaciones de kernels, `C`, `gamma` y `epsilon` para hallar el modelo óptimo. |
| **Versatilidad de Kernels:** Se adapta a múltiples geometrías de datos mediante distintos kernels. | **Modelo de caja negra:** Difícil de interpretar en comparación con árboles de decisión o regresiones lineales. |
| **Dualidad de uso:** Aplicable tanto a clasificación (`SVC`) como a regresión (`SVR`). | |
| **Robusto frente al *overfitting*:** Especialmente al regularizar adecuadamente con margen blando (`C`). | |
| **Robusto frente a *outliers*:** En configuraciones de margen blando, los valores atípicos lejanos no alteran el hiperplano. | |








<hr>









# Support Vector Machines (SVM): Fundamentos, Visualización y Regresión

Funcionamiento interno y geométrico de las **Máquinas de Vectores de Soporte (SVM)** utilizando **Scikit-Learn**. A través de conjuntos de datos sintéticos y del dataset *Iris*, se exploran los conceptos fundamentales de clasificación lineal, sensibilidad al escalado y valores atípicos (*outliers*), regularización de márgenes, clasificación no lineal mediante el truco del Kernel y regresión con vectores de soporte (**SVR**).

---

## 1. Clasificación de Margen Amplio (*Large Margin Classification*)

Utilizando el dataset *Iris* (filtrando las clases linealmente separables *Iris setosa* e *Iris versicolor* con las variables `petal length` y `petal width`), se ilustra la diferencia entre clasificadores lineales comunes y un **SVM lineal**:

* **Fronteras de decisión arbitrarias:** Otros modelos lineales pueden separar perfectamente las clases, pero sus fronteras pasan demasiado cerca de las instancias, por lo que generalizarán mal ante nuevos datos.
* **Maximización del margen:** Un clasificador SVM busca trazar la frontera de decisión que no solo separe las clases, sino que **se mantenga lo más alejada posible de las instancias de entrenamiento más cercanas** (creando la "calle" más ancha posible).
* **Vectores de soporte (*Support Vectors*):** La frontera de decisión queda completamente determinada por las instancias situadas en los bordes de la calle (`svm_clf.support_vectors_`). Añadir más instancias fuera del margen no afecta en absoluto a la frontera.

```python
from sklearn.svm import SVC

svm_clf = SVC(kernel='linear', C=1000000)
svm_clf.fit(X, y)
```

---

## 2. Sensibilidad a la Escala de las Variables (*Feature Scaling*)

Los algoritmos SVM son **extremadamente sensibles a la escala de las características** porque buscan maximizar el ancho geométrico del margen:

* **Sin escalar (`Unscaled`):** Si una variable tiene un rango mucho mayor que otra (por ejemplo, \(x_1 \in [0, 90]\) frente a \(x_0 \in [0, 6]\)), el margen quedará casi horizontal y será muy estrecho.
* **Con escalado (`StandardScaler`):** Al estandarizar las variables para que tengan media 0 y varianza 1, el margen de decisión se vuelve mucho más amplio, equilibrado y con mejor capacidad de generalización.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

svm_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("linear_svc", LinearSVC(C=1, loss="hinge", random_state=42))
])
```

---

## 3. Sensibilidad a *Outliers* y Margen Blando (*Soft Margin Classification*)

Si imponemos estrictamente que todas las instancias queden fuera de la calle (*Hard Margin Classification*), surgen dos problemas graves:
1. Solo funciona si los datos son **perfectamente separables de forma lineal**.
2. Es **muy sensible a los valores atípicos (*outliers*)**: un solo *outlier* puede hacer que sea imposible encontrar una solución lineal (`Impossible!`) o inclinar drásticamente la frontera de decisión, reduciendo el margen y empeorando la generalización.

### Margen Amplio vs. Violaciones del Margen (Hiperparámetro `C`)
Para evitar estos problemas se utiliza un modelo más flexible (**Soft Margin Classification**), que busca un equilibrio entre mantener la calle lo más ancha posible y limitar las violaciones del margen (instancias dentro de la calle o en el lado equivocado). Este equilibrio se controla mediante el hiperparámetro **`C`**:

| Valor de `C` | Comportamiento del Modelo | Efecto en el Margen y Regularización |
| :--- | :--- | :--- |
| **`C` bajo** (ej. `C=1`) | Mayor tolerancia a violaciones del margen. | **Calle más ancha.** Más vectores de soporte, mayor regularización y menor riesgo de *overfitting*. |
| **`C` alto** (ej. `C=100`) | Penaliza fuertemente cualquier violación del margen. | **Calle más estrecha.** Menos vectores de soporte y frontera más ajustada a los datos de entrenamiento. |

> **Nota técnica:** Si un modelo SVM presenta *overfitting*, se puede regularizar **reduciendo el valor de `C`**.

---

## 4. Clasificación No Lineal (*Nonlinear SVM Classification*)

Muchos conjuntos de datos (como el dataset sintético en forma de dos medias lunas, `make_moons`) no son linealmente separables en su espacio original.

### A. Expansión Polinómica de Características (`PolynomialFeatures`)
Una técnica consiste en añadir características polinómicas (por ejemplo, x₂ = x₁² o polinomios de grado d=3) para proyectar los datos a una dimensión superior donde sí sean separables mediante un hiperplano lineal:

```python
from sklearn.preprocessing import PolynomialFeatures

polynomial_svm_clf = Pipeline([
    ("poly_features", PolynomialFeatures(degree=3)),
    ("scaler", StandardScaler()),
    ("svm_clf", LinearSVC(C=100, loss="hinge", max_iter=10000, random_state=42))
])
```
* *Limitación:* Con grados polinómicos bajos no puede manejar datasets muy complejos, y con grados altos genera una explosión combinatoria de características que vuelve muy lento al modelo.

### B. El Truco del Kernel (*Polynomial Kernel*)
El **truco del Kernel** permite obtener exactamente el mismo resultado que si se hubieran añadido múltiples características polinómicas, **sin llegar a añadirlas ni calcularlas físicamente**, evitando la explosión combinatoria:

```python
poly_kernel_svm_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm_clf", SVC(kernel="poly", degree=3, coef0=1, C=5))
])
```

#### Hiperparámetros clave del Kernel Polinómico:
* **`degree` (d):** Grado del polinomio (a mayor grado, fronteras más complejas y mayor riesgo de *overfitting*).
* **`coef0` (r):** Controla cuánto influyen en el modelo los polinomios de grado alto frente a los de grado bajo (por ejemplo, comparar `degree=3, coef0=1` frente a `degree=10, coef0=100`).
* **`C`:** Controla la regularización y suavidad de la frontera curva.

---

## 5. Regresión con Máquinas de Vectores de Soporte (*SVM Regression - SVR*)

El algoritmo SVM también puede adaptarse para resolver tareas de **regresión lineal y no lineal**. En lugar de intentar ajustar la calle más ancha posible *entre* dos clases limitando las violaciones, **SVR invierte el objetivo**: intenta **encajar tantas instancias como sea posible *dentro* de la calle** mientras limita las violaciones del margen (instancias fuera de la calle).

### A. SVR Lineal (`LinearSVR`) y el Hiperparámetro ε (*Epsilon*)
El ancho de la calle de tolerancia se controla mediante el hiperparámetro **`epsilon` (ε)**:

```python
from sklearn.svm import LinearSVR

svm_reg = LinearSVR(epsilon=1.5, random_state=42)
svm_reg.fit(X, y)
```

* **`epsilon` alto (ej. ε = 1.5):** Crea una calle ancha alrededor de la recta de predicción ŷ. Añadir más puntos de entrenamiento dentro del margen no afecta a las predicciones del modelo (el modelo es *ε-insensible*).
* **`epsilon` bajo (ej. ε = 0.5):** Estrecha la calle de tolerancia, haciendo que más puntos queden fuera del margen y actúen como vectores de soporte.

### B. SVR No Lineal con Kernels (`SVR`)
Para tareas de regresión no lineal (por ejemplo, datos con tendencia cuadrática y = 0.2 + 0.1x + 0.5x² + ruido), se utiliza la clase `SVR` con un **kernel polinómico**:

```python
from sklearn.svm import SVR

svm_poly_reg = SVR(kernel="poly", degree=2, C=100, epsilon=0.1, gamma="scale")
svm_poly_reg.fit(X, y)
```

* **`C` alto (ej. `C=100`):** Poca regularización; la curva cuadrática se ajusta estrechamente a los datos.
* **`C` bajo (ej. `C=0.01`):** Mucha regularización; la curva se aplana considerablemente hacia una tendencia mucho más rígida.

---

## Librerías y Herramientas Utilizadas

* **Python 3**
* **Cálculo Numérico:** `NumPy`
* **Visualización:** `Matplotlib` (`contourf`, `scatter`, `plot`, `annotate`)
* **Machine Learning (`Scikit-Learn`):** `SVC`, `LinearSVC`, `SVR`, `LinearSVR`, `Pipeline`, `StandardScaler`, `PolynomialFeatures`, `datasets` (`load_iris`, `make_moons`)








<hr>








# Support Vector Machines (SVM) para Clasificación Médica

Implementación de un flujo completo de **Data Science y Machine Learning** utilizando **Support Vector Classifier (SVC)** para la clasificación binaria de tumores (**Malignos vs. Benignos**) a partir del dataset *Wisconsin Breast Cancer*.

Comprensión de la aplicación práctica de **SVM**, la importancia crítica del escalado de características, el funcionamiento de los **vectores de soporte** y la optimización de hiperparámetros mediante validación cruzada (`GridSearchCV`).

---

## 1. Descripción del Dataset y Análisis Exploratorio (EDA)

Se utiliza el conjunto de datos clásico *Wisconsin Breast Cancer* (`load_breast_cancer` de Scikit-Learn), el cual contiene **569 registros** y **30 variables predictoras numéricas** (`float64`) sin valores nulos, además de la variable objetivo (`target`):
* **Clase `0` (*Malignant*):** 212 muestras.
* **Clase `1` (*Benign*):** 357 muestras.

### Análisis Visual y Colinealidad
Durante la exploración inicial se analiza un subconjunto de variables médicas clave (`mean radius`, `mean texture`, `mean perimeter`, `mean area`, `mean smoothness` y `target`) mediante:
* **Matriz de Correlación (`heatmap`):** Permite detectar la alta colinealidad entre variables geométricas (radio, perímetro y área) y su relación con el diagnóstico.
* **Gráficos de Pares (`pairplot`):** Visualiza la separabilidad lineal y no lineal entre tumores malignos y benignos a través de distintas combinaciones de características.

---

## 2. Preparación de Datos y Regla de Oro del Escalado

> **Regla de Oro en SVM:** Dado que el algoritmo calcula distancias euclidianas en el espacio de características para trazar el hiperplano óptimo y maximizar el margen de separación, **todas las variables deben encontrarse en la misma escala**. 

Si se entrenara el modelo con variables en escalas muy dispares —por ejemplo, `mean area` (valores en el orden de los miles) junto a `mean smoothness` (valores decimales pequeños)—, las variables con mayor magnitud dominarían el cálculo de distancias y sesgarían por completo la frontera de decisión.

### Flujo de Preprocesamiento
1. **División de datos (`train_test_split`):** 70% para entrenamiento (`X_train`, `y_train`) y 30% para evaluación (`X_test`, `y_test`) con `random_state=42`.
2. **Estandarización (`StandardScaler`):** Se ajusta únicamente sobre el conjunto de entrenamiento (`fit_transform`) y se aplica al conjunto de prueba (`transform`) para evitar fuga de datos (*data leakage*), logrando una distribución centrada en media ≈ 0.00 y desviación estándar = 1.00.

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## 3. Modelo Base (`SVC` con Kernel RBF) y Vectores de Soporte

Se entrena un primer modelo base utilizando un **kernel Gaussiano (`rbf`)** con regularización estándar (`C=1.0`) y `gamma='scale'`:

```python
modelo_base = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
modelo_base.fit(X_train_scaled, y_train)
```

* **Precisión (*Accuracy*) en Entrenamiento:** `98.74%` (`0.9874`)
* **Precisión (*Accuracy*) en Test:** `97.66%` (`0.9766`)

### Inspección de los Vectores de Soporte
A diferencia de otros algoritmos que utilizan todo el dataset para definir sus parámetros, SVM construye su frontera de decisión apoyándose únicamente en los puntos más cercanos o difíciles de clasificar (**Vectores de Soporte**):
* **Total de vectores de soporte seleccionados:** `97` muestras (de 398 disponibles en entrenamiento).
* **Distribución por clase:** `49` vectores de la Clase 0 (*Malignant*) y `48` vectores de la Clase 1 (*Benign*).
* **Coordenadas (`support_vectors_`):** Es posible extraer directamente las coordenadas estandarizadas de cada vector crítico que sostiene el margen.

---

## 4. Optimización de Hiperparámetros (`GridSearchCV`)

Para encontrar la configuración óptima de forma sistemática, se emplea una búsqueda en rejilla con **validación cruzada de 5 pliegues (`cv=5`)** evaluando la métrica `accuracy` sobre las siguientes combinaciones:

* **`C` (`[0.1, 1, 10, 100]`):** Controla la penalización por errores de clasificación (regularización). Valores bajos favorecen márgenes más anchos y mejor generalización; valores altos hacen al modelo más estricto.
* **`gamma` (`['scale', 'auto', 0.01, 0.001]`):** Define el radio de influencia de cada vector de soporte sobre la frontera de decisión.
* **`kernel` (`['linear', 'rbf']`):** Evalúa si los datos se separan mejor mediante un hiperplano lineal directo o mediante una proyección no lineal de infinitas dimensiones.

```python
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.001],
    'kernel': ['linear', 'rbf']
}

grid_search = GridSearchCV(
    estimator=SVC(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)
```

### Resultados de la Búsqueda
* **Mejor combinación de hiperparámetros:** `{'C': 0.1, 'gamma': 'scale', 'kernel': 'linear'}`
* **Mejor Score en Validación Cruzada:** `97.48%`

> **Conclusión técnica:** Tras estandarizar las 30 características, el dataset resulta altamente separable de manera lineal, por lo que un **kernel lineal con regularización suave (`C=0.1`)** ofrece un equilibrio óptimo entre simplicidad y capacidad de generalización.

---

## 5. Evaluación Final del Modelo Optimizado

Al evaluar el mejor estimador (`grid_search.best_estimator_`) sobre el conjunto de test independiente (**171 muestras**), el modelo alcanza un **98% de exactitud global (*Accuracy*)**:

| Clase | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Malignant (0)** | `0.98` | `0.97` | `0.98` | 63 |
| **Benign (1)** | `0.98` | `0.99` | `0.99` | 108 |
| **Accuracy Global** | | | **`0.98`** | **171** |
| **Macro Avg** | `0.98` | `0.98` | `0.98` | 171 |
| **Weighted Avg** | `0.98` | `0.98` | `0.98` | 171 |

### Análisis de la Matriz de Confusión
En contextos de diagnóstico médico, minimizar los **Falsos Negativos** (tumores malignos clasificados erróneamente como benignos) es crítico:
* **Verdaderos Negativos (Malignos correctamente detectados):** 61 de 63 (`Recall = 97%`).
* **Verdaderos Positivos (Benignos correctamente detectados):** 107 de 108 (`Recall = 99%`).
* **Errores totales:** Únicamente 3 clasificaciones incorrectas en todo el conjunto de prueba (2 falsos negativos y 1 falso positivo).

---

## Tecnologías y Librerías Utilizadas

* **Python 3**
* **Manipulación y Análisis de Datos:** `NumPy`, `Pandas`
* **Visualización:** `Matplotlib`, `Seaborn`, `Plotly Express`
* **Machine Learning:** `Scikit-Learn` (`SVC`, `StandardScaler`, `train_test_split`, `GridSearchCV`, `classification_report`, `confusion_matrix`)








<hr>









# GridSearch, Pipelines y RandomizedSearch en Machine Learning

**Optimización de hiperparámetros** y la **automatización de flujos de trabajo** en Machine Learning utilizando **Scikit-Learn** (`Pipeline`, `GridSearchCV` y `RandomizedSearchCV`) sobre el dataset *Iris*.

---

## 1. Conceptos Fundamentales

* **GridSearch (`GridSearchCV`):** Es una herramienta de optimización exhaustiva que se utiliza para ajustar los hiperparámetros de un modelo. Se define una cuadrícula (*grid*) con los valores candidatos y el algoritmo evalúa todas las combinaciones posibles mediante validación cruzada (*Cross-Validation*) para seleccionar la configuración que maximiza la métrica de evaluación.
* **Pipelines (`Pipeline`):** Permiten encadenar múltiples pasos de preprocesamiento (imputación de nulos, escalado, selección de características) y el estimador final dentro de un único objeto. Esto evita la fuga de datos (*data leakage*) durante la validación cruzada y facilita el despliegue en producción.

---

## 2. Enfoques de Implementación con `GridSearchCV`

En el flujo de trabajo de Data Science existen tres niveles principales para estructurar la búsqueda de hiperparámetros:

### Método 1: Búsqueda sobre un Único Algoritmo
Consiste en iterar un solo modelo sobre un diccionario de hiperparámetros mediante validación cruzada (`cv=10`), dividiendo internamente los datos en entrenamiento y validación para recoger los errores y obtener la mejor combinación:

```python
from sklearn import svm, datasets
from sklearn.model_selection import GridSearchCV

iris = datasets.load_iris()

parameters = {
    'kernel': ['linear', 'rbf', 'sigmoid', 'poly'],
    'C': [0.001, 0.1, 0.5, 1, 5, 10, 100],
    'degree':,
    'gamma': ['scale', 'auto']
}

svc = svm.SVC()
clf = GridSearchCV(
    estimator=svc,
    param_grid=parameters,
    n_jobs=-1,
    cv=10,
    scoring="accuracy",
    verbose=3
)
clf.fit(iris.data, iris.target)
```

* **Resultados clave:** Se evalúan **392 candidatos** en 10 pliegues (**3.920 entrenamientos** en total).
* **Atributos principales tras el ajuste:**
  * `clf.best_params_`: Devuelve la mejor combinación (`{'C': 0.1, 'degree': 2, 'gamma': 'auto', 'kernel': 'poly'}`).
  * `clf.best_score_`: Devuelve la puntuación media obtenida en validación cruzada (`0.9867`).
  * `clf.best_estimator_`: Devuelve el modelo ya instanciado con los mejores parámetros, listo para validarse adicionalmente con `cross_val_score`.

---

### Método 2: Un Único `GridSearchCV` con Múltiples Modelos y Preprocesadores
Un enfoque más avanzado (*senior*) consiste en definir un `Pipeline` base e introducir una **lista de diccionarios** (`search_space`) en `param_grid`. De este modo, un único `GridSearchCV` evalúa simultáneamente distintos algoritmos, sus respectivos hiperparámetros y diferentes técnicas de escalado.

> **Sintaxis clave en Pipelines:** Para referenciar los hiperparámetros de un paso específico dentro de un `Pipeline`, se utiliza el nombre del paso seguido de doble guion bajo (`__`), por ejemplo: `'classifier__C'` o `'scaler'`.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm

pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression())
])

logistic_params = {
    'classifier': [LogisticRegression(max_iter=1000, solver='liblinear'), LogisticRegression(max_iter=10, solver='liblinear')],
    'classifier__penalty': ['l1', 'l2']
}

random_forest_params = {
    'scaler': [StandardScaler(), MinMaxScaler(), None],
    'classifier': [RandomForestClassifier()],
    'classifier__max_depth': [2, 3]
}

svm_param = {
    'classifier': [svm.SVC()],
    'classifier__C': [0.001, 0.1, 0.5, 1, 5, 10, 100]
}

search_space = [logistic_params, random_forest_params, svm_param]

clf = GridSearchCV(estimator=pipe, param_grid=search_space, cv=5, verbose=2, n_jobs=-1)
clf.fit(X_train, y_train)
```
* **Resultado:** El mejor estimador encontrado es un `Pipeline` compuesto por `MinMaxScaler()` y `RandomForestClassifier(max_depth=2)`, logrando un `0.9667` de precisión tanto en validación cruzada como en el conjunto de test (`clf.best_estimator_.score(X_test, y_test)`).

---

### Método 3: Pipelines Independientes y Comparativa de Modelos
Otra estrategia muy limpia y modular consiste en construir **tuberías (*pipelines*) específicas y adaptadas** a las necesidades de cada familia de algoritmos (por ejemplo, imputación y escalado para Regresión Logística, selección de *k* mejores variables con `SelectKBest` para SVM, y datos sin escalar para Random Forest), ejecutando un `GridSearchCV` independiente para cada uno:

```python
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest

# 1. Pipeline Regresión Logística
reg_log = Pipeline(steps=[
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler()),
    ("reglog", LogisticRegression())
])

# 2. Modelo Random Forest (sin necesidad de escalado)
rand_forest = RandomForestClassifier()

# 3. Pipeline Support Vector Machine con Selección de Variables
svm_pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("selectkbest", SelectKBest()),
    ("svm", SVC())
])
```

#### Comparativa de Resultados y Selección Final
Tras entrenar todos los `GridSearchCV` (`cv=10`), se comparan los `best_score_` en validación cruzada y se evalúan sobre el conjunto de prueba (`X_test`, `y_test`):

| Modelo / Grid | Best Score (CV=10) | Accuracy en Test | Pipeline / Configuración Ganadora |
| :--- | :---: | :---: | :--- |
| **`gs_svm`** | `0.9667` | `0.9667` | `StandardScaler` -> `SelectKBest(k=4)` -> `SVC(C=5, kernel='linear')` |
| **`gs_reg_log`** | `0.9583` | **`1.0000`** | `SimpleImputer(mean)` -> `StandardScaler` -> `LogisticRegression(C=7.74)` |
| **`gs_rand_forest`** | `0.9333` | **`1.0000`** | `RandomForestClassifier(max_features=3, n_estimators=1000)` |

> **Buenas prácticas de cierre de ciclo:**
> 1. **Persistencia del modelo (`pickle`):** Una vez seleccionado el mejor pipeline (`best_model`), se serializa en disco (`pickle.dump`) para poder cargarlo posteriormente (`pickle.load`) y realizar predicciones sobre datos nuevos sin necesidad de reentrenar.
> 2. **Reentrenamiento final:** Tras seleccionar el modelo óptimo gracias a los datos de validación, el paso final antes de producción consiste en **reentrenar ese modelo con el 100% de los datos disponibles**.

---

## 3. Optimización Aleatoria: `RandomizedSearchCV`

### El Problema de `GridSearchCV`
Cuando el espacio dimensional de los hiperparámetros es muy grande o contiene distribuciones continuas (como `np.logspace(-2, 4, 100)`), evaluar todas las combinaciones posibles con `GridSearchCV` resulta **computacionalmente muy costoso**.

### Ventajas de `RandomizedSearchCV`
* **Muestreo aleatorio:** En lugar de probar toda la cuadrícula, selecciona un número fijo de combinaciones aleatorias controlado por el parámetro **`n_iter`** (por ejemplo, `n_iter=50`).
* **Mayor eficiencia:** Según la literatura científica (*Bergstra & Bengio, 2012*), la búsqueda aleatoria suele ser más eficiente que la búsqueda en rejilla porque explora un mayor rango de valores en los hiperparámetros que realmente impactan en el rendimiento del modelo, en una fracción del tiempo.

```python
from sklearn.model_selection import RandomizedSearchCV
import numpy as np

reg_log_param = {
    "imputer__strategy": ['mean', 'median', 'most_frequent'],
    "reglog__penalty": ["l2", None],
    "reglog__C": np.logspace(-2, 4, 100)
}

search = RandomizedSearchCV(
    estimator=reg_log,
    param_distributions=reg_log_param,
    n_iter=50,
    scoring='accuracy',
    n_jobs=-1,
    cv=10
)
result = search.fit(X_train, y_train)
```

---

## Resumen Comparativo: `GridSearchCV` vs. `RandomizedSearchCV`

| Característica | `GridSearchCV` | `RandomizedSearchCV` |
| :--- | :--- | :--- |
| **Estrategia de búsqueda** | Exhaustiva (prueba **todas** las combinaciones definidas). | Aleatoria (prueba un subconjunto fijo definido por `n_iter`). |
| **Coste computacional** | Muy alto si hay muchos hiperparámetros o valores. | Controlable y mucho más rápido. |
| **Espacios continuos** | Requiere discretizar los valores previamente. | Admite distribuciones continuas o listas muy densas (`logspace`). |
| **Cuándo utilizarlo** | Espacios de búsqueda pequeños y acotados. | Espacios de búsqueda grandes o fases iniciales de exploración. |









<hr>












# Machine Learning: Aprendizaje No Supervisado

## 1. Definición y Conceptos Fundamentales

El **Aprendizaje no supervisado** es un método de Machine Learning en el que un modelo se ajusta directamente a las observaciones. A diferencia del aprendizaje supervisado, **no existe un conocimiento *a priori* ni datos etiquetados**.

### ¿Por qué es necesario? (Ejemplo práctico)
* **Escenario:** Tienes un banco de imágenes de piezas de una línea de producción y quieres detectar cuáles están defectuosas.
* **El problema:** Al no tener las imágenes etiquetadas (defectuosa vs. correcta), es imposible entrenar un clasificador binario supervisado tradicional. Etiquetar manualmente mediante expertos resulta costoso en tiempo y dinero, y requiere repetir el proceso cada vez que cambian los productos.
* **La solución:** Utilizar algoritmos de aprendizaje no supervisado para encontrar patrones por sí mismos.

### Supervisado vs. No Supervisado
El ecosistema de Machine Learning se divide principalmente en dos ramas según el tipo de datos:
* **Aprendizaje Supervisado:** Cuenta con etiquetas y se divide en **Clasificación** y **Regresión**.
* **Aprendizaje No Supervisado:** No cuenta con etiquetas y se divide principalmente en **Análisis Clúster (Clustering)** y **Reducción de Dimensionalidad (Feature Reduction)**.

---

## 2. Reducción de Dimensionalidad (*Feature Reduction*)

### La Maldición de la Dimensionalidad (*Curse of Dimensionality*)
Este fenómeno establece que el número de muestras necesarias para estimar una función arbitraria con un nivel de precisión determinado crece exponencialmente a medida que aumenta el número de variables, dimensiones o *inputs*.

* **Pocas dimensiones:** Los datos tienden a estar muy cerca y pueden parecer muy similares entre sí, dificultando su diferenciación.
* **Muchas dimensiones:** Al añadir características, los datos se dispersan y aumenta la distancia entre puntos, lo que facilita separarlos o clasificarlos. Sin embargo, las nuevas observaciones también quedarán muy lejos de los datos originales de entrenamiento, provocando **sobreajuste (*overfitting*)** y predicciones menos fiables.
* **Soluciones:** Aumentar el tamaño del conjunto de entrenamiento (*train*) o **reducir la dimensionalidad**.

### Aumentar vs. Reducir la Dimensionalidad
* **Aumentar dimensiones (ej. *Kernel* en SVM):** Permite proyectar datos no linealmente separables a un espacio de mayor dimensión para trazar una superficie de decisión clara.
* **Reducir dimensiones:** Permite simplificar espacios complejos (como pasar de 4D o 3D a 2D) conservando la información relevante y evitando el *overfitting*.

### Aplicaciones de la Reducción de Dimensionalidad
1. Mejora del rendimiento computacional.
2. Detección de variables (*features*) discriminantes.
3. Eliminación de variables irrelevantes o redundantes.
4. Compresión de información (por ejemplo, en imágenes).
5. Visualización de datos complejos en 2D o 3D (mediante técnicas como PCA).

### Algoritmos y Enfoques Principales

| Enfoque | Categoría | Ejemplos y Herramientas (`scikit-learn`) |
| :--- | :--- | :--- |
| **Supervisado** | *Wrapper* | `sklearn.feature_selection.RFE` |
| **Supervisado** | *Filter* | Correlación, `feature_importances_` |
| **Supervisado** | *Intrinsic* | `sklearn.feature_selection.SelectFromModel` |
| **No Supervisado** | Selección por varianza | `sklearn.feature_selection.VarianceThreshold` |
| **No Supervisado** | Extracción / Reducción | **PCA** (*Principal Component Analysis*) |

---

## 3. Clustering (Agrupamiento)

### Definición
Las técnicas de **clustering** buscan agrupar datos **sin etiquetar** en diferentes grupos (o *clústeres*) de manera automática. Los algoritmos analizan patrones y similitudes internas para dividir las observaciones en $k$ grupos (siendo $k$ un parámetro definido previamente en muchos algoritmos).

### Clasificación vs. Clustering
* **Clasificación (Supervisado):** Se parte de datos ya etiquetados (ej. especies *Iris setosa*, *versicolor*, *virginica*) y se entrena un modelo (Regresión Logística, SVC, Decision Tree) para predecir a qué clase pertenece un nuevo dato.
* **Clustering (No Supervisado):** No existen etiquetas previas. El modelo agrupa los datos en $k$ clases basándose únicamente en su similitud matemática, sin saber qué significa conceptualmente cada grupo.

### Aplicaciones del Clustering
* **Segmentación de clientes:** Agrupar usuarios según su comportamiento para alimentar sistemas de recomendación de productos.
* **Análisis exploratorio (*Data Analysis*):** Descubrir estructuras o agrupaciones ocultas al analizar un nuevo *dataset*.
* **Reducción de dimensionalidad:** Usar la afinidad o distancia de cada observación respecto a los $k$ clústeres encontrados como nuevas variables (*features*).
* **Detección de anomalías (*Anomaly Detection*):** Identificar observaciones con muy poca afinidad hacia cualquier grupo como posibles valores atípicos (*outliers*) o comportamientos inusuales.
* **Algoritmos de búsqueda:** Encontrar elementos o imágenes similares a una referencia dada.

### Principales Algoritmos de Clustering
1. **K-Means:** Algoritmo de agrupamiento basado en **distancias** (asigna puntos al centroide más cercano, formando grupos generalmente esféricos o convexos).
2. **DBSCAN:** Algoritmo basado en **densidad** que define los clústeres como regiones continuas de alta densidad de observaciones (ideal para detectar formas complejas o no esféricas, como espirales, y aislar ruido).

---

## 4. Bibliografía y Referencias
* Géron, A. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* — Capítulo 9: [Unsupervised Learning Techniques](https://oreilly.com).
* https://www.naftaliharris.com/blog/visualizing-k-means-clustering/
* https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/









<hr>









# Machine Learning: Clustering (Agrupamiento) con K-Means

## 1. Introducción: Clasificación vs. Clustering
El **Clustering (Agrupamiento)** es una de las tareas principales del **Aprendizaje No Supervisado**. Consiste en identificar similitudes entre observaciones para agruparlas automáticamente en conjuntos llamados *clústeres* o grupos, **sin contar con etiquetas previas**.

| Característica | Clasificación (Supervisado) | Clustering (No Supervisado) |
| :--- | :--- | :--- |
| **Datos de entrada** | Etiquetados (se conoce la clase real, ej. *Iris setosa*). | Sin etiquetas (solo las características o *features* X). |
| **Objetivo** | Aprender una frontera de decisión para predecir clases futuras. | Descubrir estructuras ocultas y agrupar instancias similares. |
| **Evaluación** | Directa (Accuracy, Matriz de Confusión, F1-Score). | Indirecta mediante métricas internas (Inercia, Coeficiente de Silueta). |

> **Nota sobre evaluación con etiquetas reales:** Aunque el algoritmo de clustering no usa las etiquetas durante el entrenamiento, si las conocemos a posteriori (como en el dataset *Iris*), la numeración de los clústeres asignada por el modelo (0, 1, 2) es arbitraria. Es necesario mapear los IDs de los clústeres a las clases reales antes de calcular métricas como la matriz de confusión.

---

## 2. El Algoritmo K-Means

**K-Means** es uno de los algoritmos de agrupamiento más rápidos y utilizados. Su objetivo es dividir un conjunto de datos en k grupos distintos, encontrando el centro (llamado **centroide**) de cada grupo y asignando cada instancia al centroide más cercano.

### Funcionamiento paso a paso
1. **Inicialización:** Se colocan k centroides de forma aleatoria (eligiendo k instancias distintas del dataset al azar).
2. **Asignación:** Cada observación del dataset se asigna al centroide más cercano (habitualmente usando la distancia euclidiana).
3. **Actualización:** Se recalcula la posición de cada centroide obteniendo la **media** de todas las instancias asignadas a ese grupo.
4. **Convergencia:** Se repiten los pasos 2 y 3 hasta que los centroides dejen de moverse (o el cambio sea menor a una tolerancia definida).

### Fronteras de Decisión (Diagrama de Voronoi)
Al asignar cada punto del espacio al centroide más cercano, K-Means divide el espacio de características en regiones poligonales conocidas como **Diagrama de Voronoi**. Cada celda representa el área de influencia de un centroide.

### Hard Clustering vs. Soft Clustering
* **Hard Clustering (`kmeans.predict(X)`):** Asigna cada instancia de forma rígida y exclusiva a un único clúster (el más cercano).
* **Soft Clustering (`kmeans.transform(X)`):** Mide la distancia euclidiana desde cada instancia hacia **todos** los k centroides. Esto devuelve una matriz de distancias de forma `(n_instancias, k)` que puede usarse como una técnica muy efectiva de **reducción de dimensionalidad** o extracción de características no lineales.

---

## 3. Problemas de Inicialización y Soluciones

### Variabilidad de K-Means
Debido a que los centroides iniciales se eligen al azar, ejecutar K-Means varias veces con distintas semillas (`random_state`) puede hacer que el algoritmo converja a soluciones subóptimas muy diferentes entre sí.

### Múltiples Inicializaciones (`n_init`)
Para evitar caer en mínimos locales malos, Scikit-Learn ejecuta el algoritmo completo `n_init` veces (por defecto `n_init=10`) con diferentes semillas aleatorias y conserva automáticamente el modelo que logre el mejor rendimiento.

### K-Means++
Es un algoritmo de inicialización inteligente (activado por defecto en Scikit-Learn mediante `init="k-means++"`) que selecciona centroides iniciales lo más alejados posible entre sí:
1. Elige un primer centroide c₁ uniformemente al azar.
2. Elige un nuevo centroide \(c_i\) seleccionando una instancia \(\mathbf{x}_i\) con probabilidad proporcional al cuadrado de su distancia al centroide más cercano ya elegido:
   \[P(\mathbf{x}_i) = \frac{D(\mathbf{x}_i)^2}{\sum_{j=1}^{m} D(\mathbf{x}_j)^2}\]
3. Repite el proceso hasta obtener los k centroides.

Esto reduce drásticamente el riesgo de soluciones subóptimas y permite reducir el valor de `n_init`.

---

## 4. Variantes y Optimizaciones de K-Means

* **K-Means Acelerado (Algoritmo de Elkan):** Evita cálculos de distancia innecesarios aprovechando la desigualdad triangular (AC ≤ AB + BC) y manteniendo límites inferiores y superiores de distancia. Se activa con `algorithm="elkan"` (es el predeterminado para datos densos en Scikit-Learn).
* **Mini-Batch K-Means (`MiniBatchKMeans`):** En lugar de usar todo el *dataset* en cada iteración, mueve los centroides ligeramente utilizando pequeños subconjuntos aleatorios (*mini-batches*).
  * **Ventajas:** Es significativamente más rápido y permite entrenar con *datasets* enormes que no caben en la memoria RAM (*out-of-core*).
  * **Desventajas:** Su inercia suele ser ligeramente peor (más alta) que la del K-Means estándar, especialmente a medida que aumenta el número de clústeres k.

---

## 5. Evaluación y Selección del Número Óptimo de Clústeres (k)

Al no existir etiquetas reales, se utilizan métricas internas para evaluar la calidad del agrupamiento y elegir el valor óptimo de k.

### 1. Inercia (`kmeans.inertia_`) y Método del Codo (*Elbow Method*)
* **Definición:** La inercia es la suma de las distancias al cuadrado entre cada instancia de entrenamiento y su centroide más cercano. A menor inercia, más compactos son los grupos.
* **El problema:** No se puede elegir simplemente el k con menor inercia, ya que esta siempre disminuye conforme aumenta k (si k es igual al número de puntos, la inercia es 0).
* **Método del Codo:** Se grafica la inercia en función de k. La curva suele descender rápido hasta llegar a un punto de inflexión o **"codo"**, a partir del cual añadir más clústeres apenas reduce la inercia. Ese punto representa el k óptimo.

### 2. Puntuación de Silueta (*Silhouette Score*)
Es una métrica más precisa (aunque computacionalmente más costosa) que calcula el promedio del **coeficiente de silueta** de todas las instancias:

\[\text{Coeficiente de Silueta} = \frac{b - a}{\max(a, b)}\]

* **a:** Distancia media entre la instancia y las demás instancias de su **mismo clúster** (cohesión).
* **b:** Distancia media entre la instancia y las instancias del **clúster vecino más cercano** (separación).

#### Interpretación del Coeficiente (rango de -1 a +1):
* **Cercano a +1:** La instancia está bien agrupada dentro de su clúster y lejos de los demás.
* **Cercano a 0:** La instancia se encuentra muy cerca de la frontera de decisión entre dos clústeres.
* **Cercano a -1:** La instancia probablemente fue asignada al clúster equivocado.

---

## 6. Limitaciones de K-Means
A pesar de su velocidad y escalabilidad, K-Means presenta limitaciones importantes:
1. **Requiere especificar k de antemano** y ejecutar el algoritmo varias veces para evitar soluciones subóptimas.
2. **Asume grupos esféricos y de tamaño similar:** No funciona bien cuando los clústeres tienen formas alargadas (elipsoidales), densidades muy diferentes o tamaños dispares, ya que tiende a cortar grupos naturales por la mitad.
3. **Sensibilidad a la escala:** Es fundamental **escalar las características** (por ejemplo, con `StandardScaler`) antes de aplicar K-Means; de lo contrario, los grupos saldrán estirados y distorsionados hacia las variables con mayor rango numérico.

---

## 7. Caso Práctico: Segmentación de Imágenes por Color
El clustering se utiliza habitualmente para **segmentar imágenes** reduciendo su paleta de colores:
1. Una imagen RGB de dimensiones `(alto, ancho, 3)` se transforma (*reshape*) en una lista plana de píxeles `(alto * ancho, 3)`, donde cada fila es un vector en el espacio de color `(Rojo, Verde, Azul)`.
2. Se entrena `KMeans` con un número k de colores deseados (ej. k=6).
3. Cada píxel de la imagen original se reemplaza por el valor RGB de su centroide asignado (`kmeans.cluster_centers_[kmeans.labels_]`).
4. Se devuelve la matriz a su forma original `(alto, ancho, 3)`, logrando comprimir y segmentar visualmente los elementos de la imagen según su color dominante.

---

## 8. Ejemplo de Implementación en Python (`scikit-learn`)

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Entrenamiento del modelo
kmeans = KMeans(n_clusters=5, init="k-means++", n_init=10, random_state=42)
y_pred = kmeans.fit_predict(X)

# 2. Inspección de resultados
centroides = kmeans.cluster_centers_  # Coordenadas de los centros
etiquetas = kmeans.labels_            # Clúster asignado a cada punto
inercia = kmeans.inertia_             # Suma de distancias cuadradas

# 3. Evaluación con Silhouette Score
silueta = silhouette_score(X, kmeans.labels_)

# 4. Predicción y Soft Clustering en nuevos datos
nuevas_clases = kmeans.predict(X_new)
distancias = kmeans.transform(X_new)
```








<hr>










