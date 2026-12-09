[Uploading README (1).md…]()
<div align="center">

# ANÁLISIS DE RESEÑAS DE CINE

### Procesamiento de lenguaje natural: POS tagging, BoW, TF-IDF, Word2Vec, BETO, fine-tuning y chatbot RAG

<br>

**Proyecto académico · Diplomado en Big Data**
**Integrantes:** Mariel Rodríguez · Tiffany Méndez · Felipe Artavia
**Noviembre de 2026**

<br>

`17.099 reseñas` · `5 géneros` · `3 fuentes` · `CBOW y Skip-Gram` · `FAISS` · `Qwen3` · `DistilBETO`

</div>

---

## Contenido

1. [Presentación](#1-presentación)
2. [El corpus](#2-el-corpus)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Proyecto 2 · Representaciones de texto con Word2Vec](#4-proyecto-2--representaciones-de-texto-con-word2vec)
5. [Proyecto 3 · Chatbot de reseñas de cine con RAG](#5-proyecto-3--chatbot-de-reseñas-de-cine-con-rag)
6. [Decisiones metodológicas y limitaciones](#6-decisiones-metodológicas-y-limitaciones)
7. [Uso de inteligencia artificial](#7-uso-de-inteligencia-artificial)
8. [Equipo](#8-equipo)

---

## 1. Presentación

Este repositorio reúne los tres proyectos del curso sobre un mismo corpus de reseñas de cine en español.

| Proyecto | Tema | Contenido principal |
|---|---|---|
| **1** | Etiquetado gramatical (POS tagging) | Limpieza, traducción, spaCy frente a NLTK y métricas morfosintácticas |
| **2** | Bases de datos y representaciones | MongoDB, web scraping, BoW, TF-IDF, Word2Vec, BETO y dashboard |
| **3** | Chatbot de reseñas de cine con RAG | Recuperación semántica con FAISS, generación local con Qwen3 y clasificador de polaridad |

Este proyecto analiza reseñas cinematográficas mediante técnicas de procesamiento de lenguaje natural (PLN). Se estudia la distribución de los datos y se comparan representaciones de texto basadas en **Bag of Words (BoW)**, **TF-IDF** y **Word2Vec**, utilizando sus variantes **CBOW** y **Skip-Gram**. En el último proyecto se construye un chatbot que responde preguntas apoyándose en reseñas reales recuperadas del corpus y las enriquece con la polaridad predicha por un modelo ajustado.

### Objetivos

- Explorar las reseñas por género, polaridad, calificación y longitud del texto.
- Representar los textos mediante BoW y TF-IDF.
- Obtener vectores de reseñas con Word2Vec, mediante CBOW y Skip-Gram.
- Visualizar las representaciones y discutir sus diferencias y limitaciones.
- Construir un pipeline RAG que recupere reseñas relevantes y genere respuestas con un modelo local.
- Ajustar un clasificador de polaridad para filtrar y enriquecer las reseñas que recupera el RAG.

## 2. El corpus

Archivo principal: `data/processed/corpus_resenas.csv`

| Dimensión | Detalle |
|---|---|
| **Total** | 17.099 reseñas |
| **Fuentes** | SensaCine (9.936), IMDb vía Kaggle (6.283, traducidas) y FilmAffinity (880) |
| **Origen del texto** | 10.816 nativas en español y 6.283 traducidas |
| **Géneros** | Drama, Acción, Terror, Animación y Comedia |
| **Períodos** | Antes de 2010 y 2010 en adelante |
| **Polaridad** | Positiva (11.757), negativa (3.189) e intermedia (2.153), derivada de la calificación (1–4 / 5–6 / 7–10) |

## 3. Estructura del repositorio

```text
.
├── README.md
├── Uso de IA.md
├── notebooks/
│   ├── 01_carga_traduccion_limpieza.ipynb
│   ├── 01_exploracion_corpus.ipynb
│   ├── 02_pos_tagging.ipynb
│   ├── 02_rag_pipeline.ipynb                # Proyecto 3 · RAG
│   ├── 03 comparacion_nltk_spacy.ipynb
│   ├── 03_finetuning_clasificador.ipynb     # Proyecto 3 · Fine-tuning
│   ├── finetuning_utils.py                  # Funciones del fine-tuning
│   ├── 04_analisis_ejeB.ipynb
│   ├── 05_migracion_mongodb.ipynb
│   ├── 06_web_scraping.ipynb
│   ├── 07_word2vec_analisis.ipynb
│   ├── 08_beto_analisis_completo.ipynb
│   └── 09_comparacion_final.ipynb
├── src/
│   ├── rag_utils.py          # Pipeline RAG
│   ├── preprocessing.py      # Limpieza, tokenización y POS tagging
│   ├── metrics.py            # Índices de negación e intensidad
│   ├── db_manager.py         # MongoDB
│   ├── migracion.py          # Corpus a documentos MongoDB
│   ├── scraper.py            # Web scraping
│   └── embeddings_w2v.py     # BoW, TF-IDF y Word2Vec
├── data/
│   ├── processed/            # Corpus y datos limpios
│   ├── embeddings_cache/     # Embeddings del RAG (.npy)
│   └── results/              # Resultados del POS tagging
├── outputs/                  # Gráficos, tablas y métricas
├── dashboard/                # Dashboard interactivo CineScope (Plotly Dash)
└── USO_DE_IA/
```

---

## 4. Proyecto 2 · Representaciones de texto con Word2Vec

El notebook `07_word2vec_analisis.ipynb` contiene el análisis y las visualizaciones. El módulo `embeddings_w2v.py` permite generar nuevamente los archivos procesados y entrenar modelos cuando sea necesario.

### Estructura del proyecto independiente

```text
Proyecto_Word2Vec/
├── README.md
├── requirements.txt
├── 07_word2vec_analisis(1).ipynb
├── embeddings_w2v.py
├── data/
│   └── resenas_mongodb.csv
└── resultados/
    ├── ids_resenas.csv
    ├── bow.npz
    ├── tfidf.npz
    ├── vocabulario.csv
    ├── vectores_cbow.csv.gz
    ├── vectores_skip_gram.csv.gz
    ├── modelo_cbow.model
    └── modelo_skip_gram.model
```

> **Nota:** los archivos de `resultados/` y `data/` deben estar presentes para ejecutar el notebook directamente. Si no se incluyen, se pueden regenerar con el módulo Python y el CSV original. Los nombres indicados corresponden a los archivos que espera el notebook o genera el módulo.

### Requisitos

- Python **3.10 o superior**.
- Jupyter Notebook o JupyterLab (también se puede usar PyCharm o VS Code con soporte para notebooks).
- Bibliotecas: `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `gensim`, `notebook`.

Archivo sugerido `requirements.txt`:

```text
numpy
pandas
matplotlib
scipy
scikit-learn
gensim
notebook
```

### Instalación y ejecución

**1.** Descomprimir el proyecto y abrir una terminal **dentro de la carpeta `Proyecto_Word2Vec`**.

**2.** Crear y activar un entorno virtual:

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m notebook
```

**macOS / Linux:**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m notebook
```

**3.** En Jupyter, abrir `07_word2vec_analisis(1).ipynb` y ejecutar las celdas en orden.

> **Importante:** el notebook utiliza `Path.cwd()` para localizar `data/` y `resultados/`. Por eso, Jupyter debe iniciarse desde la carpeta principal del proyecto. Si aparece el mensaje «Abra Jupyter desde la carpeta del proyecto», verificar la ubicación de la terminal y del directorio de trabajo del notebook.

### Regeneración de resultados (opcional)

Si se dispone de `data/resenas_mongodb.csv` pero faltan los resultados, ejecutar **desde la carpeta principal**:

```bash
python embeddings_w2v.py
```

En Windows también se puede usar:

```powershell
.\.venv\Scripts\python.exe embeddings_w2v.py
```

El módulo valida la columna `id_resena`, procesa `texto_es`, genera las matrices BoW y TF-IDF, entrena los modelos Word2Vec y exporta los vectores por reseña. El entrenamiento puede tardar según el equipo y los valores pueden diferir ligeramente si se vuelven a entrenar los modelos. **No es necesario reentrenar** si los resultados ya están disponibles.

### Contenido del análisis

| Componente | Descripción |
|---|---|
| Exploración inicial | Géneros, polaridad y calificaciones de las reseñas |
| Longitud de los textos | Distribución de palabras y caracteres |
| BoW | Frecuencia de términos sin información de orden |
| TF-IDF | Importancia relativa de los términos en el corpus |
| CBOW | Representaciones aprendidas a partir del contexto |
| Skip-Gram | Representaciones aprendidas al predecir palabras del contexto |
| PCA | Proyección bidimensional para visualizar vectores de reseñas |

### Interpretación de resultados

Los gráficos permiten observar características generales del corpus y visualizar las representaciones obtenidas por cada modelo. Una proyección PCA muestra una reducción a dos dimensiones: **la cercanía visual de los puntos no demuestra por sí sola calidad semántica superior**. Para evaluar las diferencias entre CBOW y Skip-Gram deben considerarse también las similitudes y los resultados de las consultas realizadas.

### Solución de problemas frecuentes

- **`FileNotFoundError`:** revisar que `data/resenas_mongodb.csv` y la carpeta `resultados/` estén en las rutas indicadas y que Jupyter se haya abierto desde la raíz.
- **`ModuleNotFoundError`:** instalar los paquetes en el mismo entorno de Python seleccionado como kernel del notebook.
- **Error al leer modelos o vectores:** verificar que los archivos estén completos y que no se haya cambiado su nombre.
- **Resultados distintos tras entrenar:** es posible obtener pequeñas variaciones entre ejecuciones o entornos; conservar los archivos originales si se necesita reproducir el análisis presentado.

### Conclusión

El proyecto integra técnicas clásicas de vectorización y modelos de embeddings para explorar reseñas de películas. La comparación entre BoW, TF-IDF, CBOW y Skip-Gram permite reconocer las diferencias entre representar frecuencias de palabras y aprender relaciones a partir del contexto. Su organización separa el análisis en Jupyter del procesamiento reutilizable en Python.

---

## 5. Proyecto 3 · Chatbot de reseñas de cine con RAG

### 5.1 Pipeline RAG · Persona 1

Implementado **a mano**, sin LangChain ni LlamaIndex. La lógica vive en `src/rag_utils.py` y el flujo completo está en `notebooks/02_rag_pipeline.ipynb`.

```text
corpus  →  chunking  →  embeddings  →  índice FAISS  →  búsqueda Top-K  →  generación con Qwen3
```

| Etapa | Descripción |
|---|---|
| **Limpieza** | Se descartan reseñas sin letras, con menos de 5 palabras y duplicadas, solo al leer para el RAG |
| **Chunking** | Dos estrategias: **A** reseña completa y **B** ventanas de 4 oraciones con solapamiento de 1 |
| **Embeddings** | `multilingual-e5-small`, con caché en disco (`data/embeddings_cache/`) |
| **Índice** | FAISS `IndexFlatIP` con `normalize_L2` (similitud coseno) y metadatos en paralelo |
| **Búsqueda** | Top-K con filtros opcionales por género, origen y spoilers |
| **Generación** | Qwen3 local mediante Ollama; el modelo se cambia con la variable `OLLAMA_MODEL` |
| **Evaluación** | 20 preguntas con criterio de acierto automático; métricas **precision@K** y **hit@K** por estrategia |

**Ejecución**

```bash
pip install pandas numpy scikit-learn matplotlib jupyter sentence-transformers faiss-cpu ollama
ollama pull qwen3:4b                 # o qwen3:1.7b si el equipo tiene 8 GB de RAM
jupyter notebook notebooks/02_rag_pipeline.ipynb
```

Para cambiar de modelo: `OLLAMA_MODEL=qwen3:1.7b` (variable de entorno).

### 5.2 Clasificador de polaridad · Persona 2

Se ajustó **DistilBETO** (`dccuchile/distilbert-base-spanish-uncased`, máximo 512 tokens y 3 épocas) para clasificar la polaridad de una reseña (`negativa`, `intermedia`, `positiva`). En el chatbot, la función `enriquecer_resultados` filtra y enriquece las reseñas que recupera el RAG.

**Resultados en el conjunto de prueba**

| Modelo | Accuracy | F1 macro |
|---|:---:|:---:|
| Zero-Shot NLI | 0.625 | 0.566 |
| TF-IDF + Regresión Logística (Proyecto 2) | 0.723 | 0.649 |
| **DistilBETO fine-tuned** | **0.788** | **0.696** |

- Partición del corpus limpio (16.857 reseñas): 70 % entrenamiento, 15 % validación y 15 % prueba, sin fuga de información.
- La clase `intermedia` es la más difícil (F1 0.455), y los errores graves (positiva ↔ negativa) son el 20,4 % de los errores.
- Las reseñas nativas rinden mejor (F1 macro 0.717) que las traducidas (0.650).
- El análisis completo y las limitaciones están en la sección 11 de `notebooks/03_finetuning_clasificador.ipynb`.

> **Modelo entrenado:** pesa unos 270 MB y no está en el repositorio. [**Descargar desde Google Drive**](PEGAR-AQUÍ-EL-ENLACE).

**Ejecución en Google Colab con GPU T4** (≈15–25 min con el corpus completo)

1. Abrir `notebooks/03_finetuning_clasificador.ipynb` y elegir *Entorno de ejecución → Cambiar tipo → T4 GPU*.
2. Subir `corpus_resenas.csv` y `finetuning_utils.py` en el panel de archivos.
3. Ejecutar todas las celdas.

En CPU funciona, pero conviene usar `LIMITE_MUESTRA` para una prueba rápida.

**Uso en el chatbot**

```python
from finetuning_utils import enriquecer_resultados, resumen_polaridad
```

---

## 6. Decisiones metodológicas y limitaciones

- La polaridad se **deriva de la calificación numérica**, no de un juicio sobre el texto: hay reseñas con texto positivo y nota baja, y viceversa.
- El corpus está **desbalanceado** (65 % positivas), por lo que se usa F1 macro además de accuracy.
- Las reseñas traducidas y las nativas difieren en fuente, longitud y estilo; la comparación entre ambas no aísla el efecto de la traducción.
- Las reseñas largas se truncan a 512 tokens.
- Los resultados provienen de **una sola partición y una sola semilla**, sin intervalos de confianza.
- Qwen3 puede incluir su razonamiento en la respuesta; `limpiar_pensamiento`, en `src/rag_utils.py`, lo elimina.
- Una proyección PCA o t-SNE es exploratoria: la cercanía visual no demuestra por sí sola calidad semántica.

## 7. Uso de inteligencia artificial

El detalle de cómo se utilizó Claude (Anthropic), qué se validó y qué no se delegó está en [`Uso de IA.md`](Uso%20de%20IA.md).

## 8. Equipo

| Integrante | Aporte |
|---|---|
| **Felipe Artavia** | Proyecto 3 · Persona 1: exploración del corpus y pipeline RAG |
| **Mariel Rodríguez** | Proyecto 3 · Persona 2: fine-tuning del clasificador de polaridad |
| **Tiffany Méndez** | Integración del proyecto |

---

<div align="center">

**Análisis de reseñas de cine · Big Data · 2026**
*Documentación para instalación, ejecución y consulta académica.*

</div>
