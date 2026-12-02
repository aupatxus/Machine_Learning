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





