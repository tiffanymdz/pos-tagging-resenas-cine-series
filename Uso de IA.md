[Uso de IA.md](https://github.com/user-attachments/files/36078791/Uso.de.IA.md)

<div align="center">

# USO DE INTELIGENCIA ARTIFICIAL

**Análisis de reseñas de cine y series**
Procesamiento de lenguaje natural · Diplomado en Big Data

</div>

| | |
|---|---|
| **Herramienta** | Claude (Anthropic), mediante chat |
| **Equipo** | Mariel Rodríguez · Tiffany Méndez · Felipe Artavia |
| **Ámbitos de uso** | Datos y muestreo · POS tagging · Métricas · Depuración · Fine-tuning |

---

## 1. Resumen ejecutivo

El uso de la inteligencia artificial fue de gran ayuda para el desarrollo de nuestro proyecto, ya que nos permitió profundizar un poco más en el tema, orientarnos en la asignación de etiquetas, comprender mejor las comparaciones realizadas y elegir los gráficos más adecuados para representar e interpretar los resultados. Además, nos sirvió como una herramienta de apoyo para resolver dudas y guiarnos durante el proceso de desarrollo del proyecto.

> **En todos los casos, la IA propuso código o explicaciones y nosotros ejecutamos todo, paso a paso, revisando la salida antes de seguir.**

## 2. Alcance del trabajo

| Ámbito | Apoyo de la IA | Responsable de la ejecución |
|---|---|---|
| **Datos y muestreo** | Análisis del CSV limpio (traducciones que parecían cortadas, oraciones pegadas sin espacio) y diseño del muestreo. | Equipo |
| **POS tagging** | Adaptación de la demostración del profe, que estaba en inglés, a español con spaCy (`es_core_news_md`) y con un etiquetador de NLTK entrenado con `cess_esp`. | Equipo |
| **Métricas (ejes B y C)** | Índice de negación, índice de adverbios de intensidad, cálculo de métricas y gráficos, y el archivo `src/metrics.py`. | Equipo |
| **Depuración** | `ModuleNotFoundError`, `NameError`, límite de tamaño de archivos en GitHub y problemas de rutas. | Equipo |
| **Fine-tuning del clasificador** | Guía para ejecutar el cuaderno en Google Colab (conexión, GPU T4 y carga de archivos), diagnóstico de una celda de entrenamiento que se detenía, revisión de los entregables (modelo, matrices de confusión, comparación de modelos y `metricas.json`) y borrador de la sección de interpretación y limitaciones. | Equipo |

Además, nos encargamos de desarrollar el proyecto, trabajar con los datos, ejecutar y revisar los resultados, analizar las etiquetas y realizar los ajustes necesarios. También subimos el cuaderno y los resultados al repositorio de GitHub.

## 3. Resultado destacado: fine-tuning del clasificador

Modelo: `dccuchile/distilbert-base-spanish-uncased` · Tarea: polaridad de la reseña (`negativa`, `intermedia`, `positiva`)

| Modelo (conjunto de prueba) | Accuracy | F1 macro |
|---|:---:|:---:|
| Zero-Shot NLI | 0.625 | 0.566 |
| TF-IDF + Regresión Logística (Proyecto 2) | 0.723 | 0.649 |
| **DistilBETO fine-tuned** | **0.788** | **0.696** |

El modelo entrenado (unos 270 MB) no se sube a GitHub por su tamaño y se comparte por Google Drive.

## 4. Ejemplos de prompts utilizados

**4.1 Detección de un problema en los datos**

> Tengo una consulta sobre el archivo CSV después del proceso de limpieza de datos. He notado que algunas reseñas escritas en español parecen estar incompletas o cortadas, ya que ciertas frases terminan de forma repentina o no tienen sentido completo.
>
> Ayúdame a investigar este problema en el conjunto de datos.

*Resultado:* comparó las traducciones con el original en inglés. Las reseñas que yo veía cortadas estaban completas y era Excel recortando la vista, pero encontró oraciones pegadas sin espacio (por ejemplo, "corazón.Ver") en 3.031 reseñas, y propuso una expresión regular para corregirlas.

**4.2 Cómo asegurarme de un resultado**

> Necesito verificar la calidad de las traducciones de las reseñas de mi archivo CSV limpio. ¿Cómo puedo asegurarme de que las traducciones al español estén completas y que no existan reseñas cortadas, incompletas o que hayan perdido parte de su contenido durante el proceso de traducción o limpieza?

**4.3 Tamaño del corpus y diseño del muestreo**

> Necesito construir un corpus de 6.000 reseñas para mi proyecto de análisis de texto. Ayúdame a verificar que el archivo CSV limpio cumpla con este requisito y que la selección de las reseñas respete el diseño del muestreo establecido.
>
> El muestreo se organiza de la siguiente manera:
>
> - 5 géneros cinematográficos × 2 períodos, para un total de 10 grupos o celdas de muestras.
> - Una cuota objetivo de 640 reseñas por celda, según el diseño propuesto. Verifica esta cuota, ya que 640 × 10 equivale a 6.400 reseñas y no a 6.000. Propón una distribución coherente que permita alcanzar exactamente las 6.000 reseñas sin alterar los criterios del proyecto.

**4.4 Ejecución del fine-tuning en Colab**

> Explícame paso a paso cómo conectar Colab, activar la GPU y subir los archivos que necesita el cuaderno.

**4.5 Diagnóstico durante el entrenamiento**

> La celda del entrenamiento se detiene a los pocos segundos y no muestra la tabla de épocas. ¿Qué puede estar pasando?

*Resultado:* indicó cómo reconocer que la celda no había terminado (corchete vacío en lugar de un número), cómo volver a ejecutarla y cómo buscar el mensaje de error al final de la salida.

**4.6 Revisión de los entregables**

> Revisa si el zip de entregables está completo antes de enviarlo.

## 5. Reflexión sobre el aprendizaje

La IA me ayudó a avanzar en las partes que no dominaba del todo: cómo muestrear de forma estratificada con semilla fija, cómo traducir un corpus largo en Colab guardando el avance, y cómo comparar dos grupos con una prueba estadística. Lo más importante que aprendí es que la salida de la IA hay que verificarla. Usé la IA como apoyo y no como sustituto, sí me sirvió para tener más ideas y complementar con lo que ya tenía. Ya que había algunas cosas que no quedaban del todo claras y la IA me ayudó a que quedara más claro.

La IA me ayudó sobre todo a entender el porqué de cada paso, no solo a obtener código: por qué NLTK necesita entrenarse para español, por qué hay que etiquetar los mismos tokens que spaCy para poder comparar, y por qué las métricas se calculan sin puntuación y por cada 100 tokens. Trabajar paso a paso, corriendo por cada celda, me permitió encontrar errores concretos, como el modelo equivocado o una columna mal elegida.

En el fine-tuning, la IA me ayudó a entender qué significan los avisos *UNEXPECTED* y *MISSING* al cargar el modelo, por qué conviene usar el F1 macro cuando las clases están desbalanceadas y por qué la clase `intermedia` es la más difícil de clasificar. También aprendí a reconocer cuándo una celda no terminó de ejecutarse y a ejecutarla de nuevo.

## 6. Modificaciones al código y al análisis

**Presentación y datos**

- Pedí quitar la notación científica de los valores y reordenar la tabla de longitud de reseñas, que tenía celdas vacías en la primera fila.
- Decidí eliminar las reseñas cortadas del corpus en lugar de volver a traducirlas.

**POS tagging y métricas**

- Reemplacé la demostración del profe (en inglés, con `en_core_web_sm` y el `pos_tag` de NLTK) por un flujo en español con `es_core_news_md` y un etiquetador entrenado con `cess_esp`.
- Etiqueté con NLTK oración por oración, y no toda la lista de tokens de una vez como indica la guía, para que el contexto del bigrama no pase de una oración a otra. La IA propuso este cambio y yo lo apliqué.
- Guardé el resultado como `pos_analysis.csv.gz` porque GitHub no permite subir por la web archivos de más de 25 MB.
- Reorganicé mis cuadernos: quité celdas repetidas, ajusté las rutas a la carpeta `data/` y pasé las funciones de métricas a `src/metrics.py`.

**Fine-tuning**

- Ejecuté el entrenamiento con el corpus completo, obtuve las métricas y las matrices de confusión, y comparé el modelo contra Zero-Shot y TF-IDF.
- Verifiqué que el entrenamiento terminara bien y que los entregables estuvieran completos.
- Contrasté las cifras de la interpretación con `metricas.json` y las matrices de confusión.

## 7. Verificación de resultados

- Comprobé que `src/metrics.py` da los mismos números que el cálculo del cuaderno.
- Revisé a mano ocho reseñas que parecían cortadas.
- Contrasté la interpretación del fine-tuning con `metricas.json` y las matrices de confusión.

---

<div align="center">
<sub>Herramienta utilizada como apoyo, no como sustituto · Todos los resultados fueron ejecutados y verificados por el equipo</sub>
</div>
