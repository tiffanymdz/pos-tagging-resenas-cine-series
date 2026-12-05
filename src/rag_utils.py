"""
rag_utils.py - Utilidades del pipeline RAG (Proyecto 3, Persona 1).

Todo se implementa a mano (sin LangChain ni LlamaIndex):
  1. Carga y limpieza del corpus
  2. Chunking (reseña completa / ventanas de oraciones con solapamiento)
  3. Embeddings con multilingual-e5-small y caché en disco (.npy)
  4. Índice FAISS (IndexFlatIP + normalize_L2) con metadatos en paralelo
  5. Búsqueda semántica Top-K (con filtros opcionales)
  6. Generación local con Qwen3 vía Ollama
  7. Evaluación de la recuperación

Las librerías pesadas (sentence_transformers, faiss, ollama) se importan
dentro de las funciones que las usan, para poder probar el resto sin ellas.
"""
import hashlib
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuración (se puede cambiar con variables de entorno)
# ----------------------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")      # o qwen3:1.7b con 8 GB
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
PREFIJO_PASSAGE = "passage: "
PREFIJO_QUERY = "query: "

COLUMNAS_META = ["id_resena", "titulo_obra", "genero_principal", "calificacion",
                 "polaridad", "origen_texto", "fuente", "is_spoiler",
                 "anio_estreno", "fecha_resena"]


# ----------------------------------------------------------------------------
# 1. Carga y limpieza
# ----------------------------------------------------------------------------
def cargar_corpus(ruta, min_palabras=5, limite=None, semilla=42):
    """Lee corpus_resenas.csv y deja solo reseñas utilizables para el RAG.

    Quita: textos sin ninguna letra (p. ej. '...'), textos con menos de
    `min_palabras` palabras y textos duplicados. Devuelve (df, informe)
    para poder documentar cuánto se descartó.
    `limite` toma una muestra aleatoria (útil para probar rápido).
    """
    df = pd.read_csv(ruta)
    informe = {"total_csv": len(df)}

    df["texto_es"] = df["texto_es"].fillna("").astype(str).str.strip()
    tiene_letras = df["texto_es"].str.contains(r"[A-Za-zÁÉÍÓÚÑáéíóúñü]", regex=True)
    informe["sin_letras"] = int((~tiene_letras).sum())
    df = df[tiene_letras]

    n_pal = df["texto_es"].str.split().str.len()
    informe["menos_de_%d_palabras" % min_palabras] = int((n_pal < min_palabras).sum())
    df = df[n_pal >= min_palabras]

    clave = df["texto_es"].str.lower().str.replace(r"\s+", " ", regex=True)
    dup = clave.duplicated()
    informe["duplicados"] = int(dup.sum())
    df = df[~dup]

    if limite is not None and limite < len(df):
        df = df.sample(limite, random_state=semilla)

    df = df.reset_index(drop=True)
    # is_spoiler solo existe en las traducidas; en las nativas queda vacío
    df["is_spoiler"] = df["is_spoiler"].map({True: True, False: False,
                                             "True": True, "False": False})
    informe["resenas_para_rag"] = len(df)
    return df, informe


# ----------------------------------------------------------------------------
# 2. Chunking
# ----------------------------------------------------------------------------
_PATRON_ORACION = re.compile(r'(?<=[\.\!\?…])\s+(?=[A-ZÁÉÍÓÚÑ¿¡"«\(\d])')


def dividir_oraciones(texto):
    """Divide un texto en oraciones con una expresión regular (sin NLTK)."""
    partes = _PATRON_ORACION.split(texto.strip())
    return [p.strip() for p in partes if p.strip()]


def _meta_de_fila(fila):
    meta = {c: fila[c] for c in COLUMNAS_META if c in fila.index}
    if pd.isna(meta.get("is_spoiler", None)):
        meta["is_spoiler"] = None
    return meta


def chunk_resena_completa(df):
    """Estrategia A: un chunk por reseña."""
    filas = []
    for _, fila in df.iterrows():
        meta = _meta_de_fila(fila)
        meta.update({"chunk_id": f"{fila['id_resena']}#0", "n_chunk": 0,
                     "texto": fila["texto_es"]})
        filas.append(meta)
    return pd.DataFrame(filas)


def chunk_ventanas(df, tam=4, solape=1):
    """Estrategia B: ventanas deslizantes de `tam` oraciones con `solape`.

    - tam debe estar entre 3 y 5 (lo que pide el enunciado).
    - solape debe ser menor que tam; si no, la ventana no avanzaría.
    - Una reseña con tam oraciones o menos produce un solo chunk.
    - La última ventana siempre llega al final de la reseña.
    """
    if not 3 <= tam <= 5:
        raise ValueError("tam debe estar entre 3 y 5 oraciones")
    if not 0 <= solape < tam:
        raise ValueError("solape debe ser >= 0 y menor que tam")
    paso = tam - solape
    filas = []
    for _, fila in df.iterrows():
        oraciones = dividir_oraciones(fila["texto_es"])
        if not oraciones:
            continue
        inicios = list(range(0, max(len(oraciones) - tam, 0) + 1, paso))
        if inicios[-1] + tam < len(oraciones):      # cubrir el final
            inicios.append(len(oraciones) - tam)
        meta_base = _meta_de_fila(fila)
        for n, i in enumerate(inicios):
            meta = dict(meta_base)
            meta.update({"chunk_id": f"{fila['id_resena']}#{n}", "n_chunk": n,
                         "texto": " ".join(oraciones[i:i + tam])})
            filas.append(meta)
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# 3. Embeddings con caché
# ----------------------------------------------------------------------------
def cargar_modelo_embeddings(nombre=EMBED_MODEL):
    from sentence_transformers import SentenceTransformer
    modelo = SentenceTransformer(nombre)
    modelo.max_seq_length = 512        # máximo de e5-small
    return modelo


def embeddings_con_cache(textos, estrategia, modelo, nombre_modelo=EMBED_MODEL,
                         prefijo=PREFIJO_PASSAGE, cache_dir="embeddings_cache",
                         batch_size=64):
    """Calcula embeddings de `textos` (con prefijo 'passage: ') o los lee del disco.

    El nombre del archivo incluye una huella del modelo, el prefijo y los textos:
    si cambian los chunks, se recalcula solo; si no, se reutiliza el .npy.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5()
    h.update((nombre_modelo + "|" + prefijo + "|" + str(len(textos))).encode())
    for t in textos:
        h.update(t.encode("utf-8", "ignore"))
    ruta = cache_dir / f"{estrategia}_{h.hexdigest()[:12]}.npy"

    if ruta.exists():
        print(f"[caché] {ruta.name} cargado del disco")
        return np.load(ruta)

    t0 = time.time()
    emb = modelo.encode([prefijo + t for t in textos], batch_size=batch_size,
                        normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True).astype("float32")
    np.save(ruta, emb)
    print(f"[nuevo] {ruta.name}: {emb.shape} en {time.time() - t0:.0f} s")
    return emb


# ----------------------------------------------------------------------------
# 4. Índice FAISS + metadatos en paralelo
# ----------------------------------------------------------------------------
def construir_indice(embeddings):
    """IndexFlatIP con vectores normalizados (L2): el producto interno = coseno."""
    import faiss
    emb = np.ascontiguousarray(embeddings, dtype="float32").copy()
    faiss.normalize_L2(emb)
    indice = faiss.IndexFlatIP(emb.shape[1])
    indice.add(emb)
    return indice


def guardar_indice(indice, ruta):
    import faiss
    faiss.write_index(indice, str(ruta))


# ----------------------------------------------------------------------------
# 5. Búsqueda semántica Top-K
# ----------------------------------------------------------------------------
def buscar(consulta, modelo, indice, meta, k=5, genero=None, polaridad=None,
           origen=None, excluir_spoilers=False, una_por_resena=False):
    """Devuelve un DataFrame con los Top-K chunks más parecidos a `consulta`.

    `meta` es el DataFrame de chunks, en el MISMO orden que los vectores del
    índice (la fila i de meta corresponde al vector i de FAISS).
    Los filtros se aplican después de buscar: FAISS FlatIP no filtra, así que
    se piden más candidatos y se amplía la búsqueda si no alcanzan.
    """
    import faiss
    q = modelo.encode([PREFIJO_QUERY + consulta], normalize_embeddings=True,
                      convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q)

    n = indice.ntotal
    pedir = min(max(k * 5, 50), n)
    while True:
        scores, idx = indice.search(q, pedir)
        res = meta.iloc[idx[0]].copy()
        res.insert(0, "score", scores[0])
        if genero:
            res = res[res["genero_principal"] == genero]
        if polaridad:
            res = res[res["polaridad"] == polaridad]
        if origen:
            res = res[res["origen_texto"] == origen]
        if excluir_spoilers:
            res = res[res["is_spoiler"] != True]       # noqa: E712 (puede ser None)
        if una_por_resena:
            res = res.drop_duplicates("id_resena")
        if len(res) >= k or pedir >= n:
            break
        pedir = min(pedir * 4, n)
    res = res.head(k).reset_index(drop=True)
    res.insert(0, "rank", range(1, len(res) + 1))
    return res


# ----------------------------------------------------------------------------
# 6. Generación local con Qwen3 (Ollama)
# ----------------------------------------------------------------------------
PROMPT_SISTEMA = """Eres un asistente que responde preguntas sobre películas usando SOLO reseñas de usuarios en español.

Reglas:
1. Usa únicamente la información de los fragmentos de reseñas del contexto.
2. Si el contexto no contiene la respuesta, responde exactamente: "No encuentro información sobre eso en el corpus de reseñas."
3. No inventes películas, actores, datos ni argumentos.
4. No cuentes spoilers: no reveles giros, muertes ni finales, aunque aparezcan en las reseñas.
5. Cita los fragmentos como [1], [2]... y menciona el título de la película.
6. Si la pregunta no trata de cine o reseñas, di que está fuera de tu dominio.
7. Responde en español, en un máximo de 6 oraciones."""


def formatear_contexto(resultados, max_chars=900):
    """Convierte los chunks recuperados en el bloque de contexto del prompt."""
    bloques = []
    for _, r in resultados.iterrows():
        texto = r["texto"]
        if len(texto) > max_chars:
            texto = texto[:max_chars].rsplit(" ", 1)[0] + " [...]"
        bloques.append(f"[{r['rank']}] {r['titulo_obra']} ({r['genero_principal']}, "
                       f"{r['calificacion']}/10, reseña {r['origen_texto']}): {texto}")
    return "\n\n".join(bloques)


def limpiar_pensamiento(texto):
    """Quita los bloques <think>...</think> que Qwen3 puede devolver."""
    texto = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL)
    return re.sub(r"</?think>", "", texto).strip()


def _chat(mensajes, modelo, host, temperatura):
    import ollama
    cliente = ollama.Client(host=host)
    opciones = {"temperature": temperatura, "num_ctx": 4096}
    try:                                    # ollama >= 0.5 permite apagar el razonamiento
        r = cliente.chat(model=modelo, messages=mensajes, options=opciones, think=False)
    except TypeError:
        r = cliente.chat(model=modelo, messages=mensajes, options=opciones)
    return limpiar_pensamiento(r["message"]["content"])


def responder(pregunta, resultados, modelo=OLLAMA_MODEL, host=OLLAMA_HOST,
              temperatura=0.2):
    """Respuesta con RAG: el modelo ve solo los chunks recuperados."""
    contexto = formatear_contexto(resultados)
    usuario = f"Fragmentos de reseñas:\n{contexto}\n\nPregunta: {pregunta}"
    return _chat([{"role": "system", "content": PROMPT_SISTEMA},
                  {"role": "user", "content": usuario}], modelo, host, temperatura)


def responder_sin_rag(pregunta, modelo=OLLAMA_MODEL, host=OLLAMA_HOST, temperatura=0.2):
    """Línea base: el mismo modelo, sin reseñas recuperadas."""
    return _chat([{"role": "user", "content": pregunta}], modelo, host, temperatura)


def ollama_disponible(modelo=OLLAMA_MODEL, host=OLLAMA_HOST):
    """True si el servidor de Ollama responde y el modelo está descargado."""
    try:
        import ollama
        lista = ollama.Client(host=host).list()
        modelos = lista["models"] if isinstance(lista, dict) else lista.models
        nombres = [getattr(m, "model", None) or m.get("model") or m.get("name") for m in modelos]
        return any(n and n.split(":")[0] == modelo.split(":")[0] and
                   (":" not in modelo or n == modelo) for n in nombres)
    except Exception as e:
        print("Ollama no disponible:", e)
        return False


# ----------------------------------------------------------------------------
# 7. Evaluación de la recuperación
# ----------------------------------------------------------------------------
def _sin_tildes(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower())
                   if unicodedata.category(c) != "Mn")


# Cada pregunta define el criterio de acierto de un chunk recuperado:
#   genero    -> genero_principal debe coincidir
#   polaridad -> polaridad debe coincidir
#   palabras  -> el texto debe contener alguna de estas raíces (sin tildes)
# Si hay varios criterios, el chunk debe cumplirlos todos.
PREGUNTAS_EVALUACION = [
    {"pregunta": "película de terror muy asustadora", "genero": "Terror",
     "palabras": r"asust|miedo|susto|terror|escalofr|aterr"},
    {"pregunta": "comedia que me hizo reír a carcajadas", "genero": "Comedia",
     "palabras": r"\bri[aeo]|risa|carcajad|divertid|gracios|humor"},
    {"pregunta": "película de acción con escenas espectaculares", "genero": "Acción",
     "palabras": r"accion|espectacul|persecuc|pelea|explosi|secuencias"},
    {"pregunta": "película de animación para ver en familia con niños", "genero": "Animación",
     "palabras": r"ninos|familia|infantil|pequenos|peques|hijos"},
    {"pregunta": "drama muy emotivo que me hizo llorar", "genero": "Drama",
     "palabras": r"llor|emoci|lagrim|emotiv|conmov"},
    {"pregunta": "película aburrida y lenta que no recomiendo", "polaridad": "negativa",
     "palabras": r"aburr|lent|pesad|no recomiendo|tedio"},
    {"pregunta": "excelente actuación del protagonista", "polaridad": "positiva",
     "palabras": r"actua|interpreta|actor|protagonista"},
    {"pregunta": "guion original y bien escrito",
     "palabras": r"guion|argumento|historia|trama|escrit"},
    {"pregunta": "banda sonora memorable",
     "palabras": r"banda sonora|musica|soundtrack|cancion|melodi"},
    {"pregunta": "efectos especiales y apartado visual impresionante",
     "palabras": r"efectos|visual|imagen|fotografia|animacion|espectacul"},
    {"pregunta": "final decepcionante", "polaridad": "negativa",
     "palabras": r"final|desenlace|decepcion|termina"},
    {"pregunta": "película de miedo con mucha sangre y violencia", "genero": "Terror",
     "palabras": r"sangre|gore|violen|sangrient|brutal"},
    {"pregunta": "mala película con mal guion y malas actuaciones", "polaridad": "negativa",
     "palabras": r"mala|malo|guion|actua|pesim|horrible|fatal"},
    {"pregunta": "película de superhéroes", "genero": "Acción",
     "palabras": r"superheroe|marvel|spider|batman|avengers|vengadores|dc\b|hombre arana"},
    {"pregunta": "personajes carismáticos y divertidos en una película animada", "genero": "Animación",
     "palabras": r"personaj|divert|carism|simpatic|gracios"},
    {"pregunta": "película con humor negro e ironía",
     "palabras": r"humor|ironi|sarcas|negro|satir"},
    {"pregunta": "drama familiar sobre relaciones y pérdida", "genero": "Drama",
     "palabras": r"famil|padre|madre|hij|perdida|muerte|relaci"},
    {"pregunta": "película de suspense con mucha tensión",
     "palabras": r"tension|suspens|intriga|angusti|inquiet"},
    {"pregunta": "película sobrevalorada que no merece tanta fama", "polaridad": "negativa",
     "palabras": r"sobrevalor|fama|hype|decepc|esperaba|exagerad"},
    {"pregunta": "la mejor película que he visto, una obra maestra", "polaridad": "positiva",
     "palabras": r"obra maestra|mejor|genial|magistral|maravill|joya"},
]


def acierto_chunk(chunk, criterio):
    """True si el chunk cumple TODOS los criterios definidos en la pregunta."""
    if criterio.get("genero") and chunk["genero_principal"] != criterio["genero"]:
        return False
    if criterio.get("polaridad") and chunk["polaridad"] != criterio["polaridad"]:
        return False
    if criterio.get("palabras") and not re.search(criterio["palabras"],
                                                  _sin_tildes(chunk["texto"])):
        return False
    return True


def evaluar_estrategia(nombre, modelo, indice, meta, preguntas=PREGUNTAS_EVALUACION, k=5):
    """Corre las preguntas y mide, por pregunta y por chunk recuperado:
    precision@K, hit@K, % de traducidas en el Top-K y similitud media.

    Devuelve (resumen_por_pregunta, detalle_por_chunk).
    """
    resumen, detalle = [], []
    for crit in preguntas:
        res = buscar(crit["pregunta"], modelo, indice, meta, k=k, una_por_resena=True)
        res["acierto"] = [acierto_chunk(r, crit) for _, r in res.iterrows()]
        res["pregunta"] = crit["pregunta"]
        res["estrategia"] = nombre
        detalle.append(res)
        resumen.append({
            "estrategia": nombre,
            "pregunta": crit["pregunta"],
            "precision_at_k": res["acierto"].mean(),
            "hit_at_k": bool(res["acierto"].any()),
            "pct_traducidas": (res["origen_texto"] == "traducido").mean(),
            "score_medio": res["score"].mean(),
        })
    return pd.DataFrame(resumen), pd.concat(detalle, ignore_index=True)
