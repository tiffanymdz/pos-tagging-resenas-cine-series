"""
finetuning_utils.py - Fine-tuning y evaluación del clasificador de polaridad
(Proyecto 3, Persona 2).

Tarea: clasificar la polaridad de una reseña en español
        {negativa, intermedia, positiva}
  (etiqueta derivada de la calificación: 1-4 negativa, 5-6 intermedia, 7-10 positiva).

Contenido
  1. Preparación del dataset (limpieza, deduplicación, etiquetas)
  2. División 70/15/15 reproducible, estratificada y SIN fuga (por película)
  3. Entrenamiento con Hugging Face (DistilBETO, máx. 512 tokens, máx. 3 épocas)
  4. Métricas (accuracy, F1 macro, matriz de confusión, traducidas vs nativas)
  5. Baseline Zero-Shot (NLI multilingüe, y opcionalmente Qwen3 vía Ollama)
  6. Baseline del Proyecto 2 (TF-IDF + Regresión Logística) sobre la MISMA partición
  7. API para el chatbot: ClasificadorPolaridad / clasificar_resenas / enriquecer_resultados
  8. Utilidades para metricas.json (se fusiona con lo que escribe la Persona 3)

Las librerías pesadas (torch, transformers) se importan dentro de las funciones
que las usan, para poder importar el módulo y probar la lógica de datos sin ellas.
"""
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Configuración (se puede sobrescribir con variables de entorno)
# ----------------------------------------------------------------------------
SEMILLA = 42
MODELO_BASE = os.getenv("MODELO_BASE", "dccuchile/distilbert-base-spanish-uncased")  # DistilBETO
MODELO_ZEROSHOT = os.getenv("MODELO_ZEROSHOT", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
RUTA_MODELO_DEFECTO = os.getenv("RUTA_CLASIFICADOR", "models/clasificador_polaridad")
MAX_TOKENS = 512          # máximo exigido por el enunciado
MAX_EPOCAS = 3            # máximo exigido por el enunciado

ETIQUETAS = ["negativa", "intermedia", "positiva"]          # orden fijo: id 0, 1, 2
LABEL2ID = {e: i for i, e in enumerate(ETIQUETAS)}
ID2LABEL = {i: e for e, i in LABEL2ID.items()}


def fijar_semilla(semilla=SEMILLA):
    """Fija todas las semillas relevantes para reproducibilidad."""
    random.seed(semilla)
    np.random.seed(semilla)
    os.environ["PYTHONHASHSEED"] = str(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
    except ImportError:
        pass


# ----------------------------------------------------------------------------
# 1. Preparación del dataset
# ----------------------------------------------------------------------------
def polaridad_desde_calificacion(c):
    """Misma regla que el corpus: 1-4 negativa, 5-6 intermedia, 7-10 positiva."""
    if c <= 4:
        return "negativa"
    if c <= 6:
        return "intermedia"
    return "positiva"


def _clave_pelicula(titulo):
    """Normaliza el título para agrupar (sin tildes, minúsculas, sin signos)."""
    t = unicodedata.normalize("NFKD", str(titulo)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def preparar_dataset(ruta_csv, min_palabras=5, limite=None, semilla=SEMILLA):
    """Carga corpus_resenas.csv y devuelve (df, informe) listo para el fine-tuning.

    Columnas resultantes: id_resena, texto, etiqueta, label, origen_texto,
    genero_principal, grupo (película, para evitar fuga) y calificacion.

    Limpieza: sin texto / sin letras, < min_palabras palabras, duplicados exactos
    (los duplicados con etiquetas distintas se eliminan por completo porque son
    ruido de etiqueta). Verifica además que la etiqueta coincida con la
    calificación.
    `limite` toma una muestra estratificada (origen x polaridad), útil para
    pruebas rápidas; None usa todo el corpus.
    """
    df = pd.read_csv(ruta_csv)
    informe = {"total_csv": int(len(df))}

    df["texto"] = df["texto_es"].fillna("").astype(str).str.strip()
    sin_letras = ~df["texto"].str.contains(r"[A-Za-zÁÉÍÓÚÑáéíóúñü]", regex=True)
    informe["sin_letras"] = int(sin_letras.sum())
    df = df[~sin_letras]

    corto = df["texto"].str.split().str.len() < min_palabras
    informe[f"menos_de_{min_palabras}_palabras"] = int(corto.sum())
    df = df[~corto]

    # Etiqueta: se recalcula desde la calificación y se comprueba contra la del CSV
    df["etiqueta"] = df["calificacion"].astype(int).map(polaridad_desde_calificacion)
    informe["etiquetas_inconsistentes"] = int((df["etiqueta"] != df["polaridad"]).sum())
    df = df[df["etiqueta"].isin(ETIQUETAS)]

    # Duplicados (misma reseña repetida en train y test = fuga directa)
    clave = df["texto"].str.lower().str.replace(r"\s+", " ", regex=True)
    dup_total = clave.duplicated(keep=False)
    conflicto = df[dup_total].groupby(clave[dup_total])["etiqueta"].transform("nunique") > 1
    informe["duplicados_eliminados"] = int(clave.duplicated(keep="first").sum())
    informe["duplicados_con_etiqueta_conflictiva"] = int(conflicto.sum())
    df = df[~clave.duplicated(keep="first")]
    df = df.drop(index=conflicto[conflicto].index.intersection(df.index))

    df["label"] = df["etiqueta"].map(LABEL2ID)
    df["grupo"] = df["titulo_obra"].map(_clave_pelicula)
    df = df[["id_resena", "texto", "etiqueta", "label", "origen_texto",
             "genero_principal", "grupo", "calificacion"]].reset_index(drop=True)

    if limite is not None and limite < len(df):
        estrato = df["origen_texto"] + "|" + df["etiqueta"]
        df = (df.groupby(estrato, group_keys=False)
                .apply(lambda g: g.sample(max(1, round(limite * len(g) / len(df))),
                                          random_state=semilla))
                .reset_index(drop=True))
    informe["dataset_final"] = int(len(df))
    return df, informe


# ----------------------------------------------------------------------------
# 2. División 70 / 15 / 15 reproducible y sin fuga
# ----------------------------------------------------------------------------
def dividir_dataset(df, semilla=SEMILLA, n_pliegues=20):
    """Devuelve (train, val, test) con ~70/15/15.

    - Reproducible: StratifiedGroupKFold con semilla fija.
    - Sin fuga: todas las reseñas de una misma película van al MISMO conjunto
      (si no, el modelo podría aprender el título/vocabulario de la película).
    - Estratificada por origen_texto x etiqueta para que traducidas/nativas y
      las tres polaridades queden representadas en cada conjunto.
    Con 20 pliegues: 14 -> train (70 %), 3 -> val (15 %), 3 -> test (15 %).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    estrato = (df["origen_texto"] + "|" + df["etiqueta"]).values
    sgkf = StratifiedGroupKFold(n_splits=n_pliegues, shuffle=True, random_state=semilla)
    pliegue = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, estrato, groups=df["grupo"].values)):
        pliegue[idx] = k
    # Mezclar el orden de los pliegues con la misma semilla (no siempre los mismos al final)
    orden = np.random.RandomState(semilla).permutation(n_pliegues)
    rango = {p: r for r, p in enumerate(orden)}
    r = np.array([rango[p] for p in pliegue])
    train = df[r < 14].reset_index(drop=True)
    val = df[(r >= 14) & (r < 17)].reset_index(drop=True)
    test = df[r >= 17].reset_index(drop=True)
    return train, val, test


def verificar_division(train, val, test):
    """Comprueba que no hay fuga y resume tamaños y distribuciones. Devuelve dict."""
    g = {n: set(d["grupo"]) for n, d in [("train", train), ("val", val), ("test", test)]}
    t = {n: set(d["texto"].str.lower()) for n, d in [("train", train), ("val", val), ("test", test)]}
    i = {n: set(d["id_resena"]) for n, d in [("train", train), ("val", val), ("test", test)]}
    pares = [("train", "val"), ("train", "test"), ("val", "test")]
    res = {
        "tamanos": {"train": len(train), "val": len(val), "test": len(test)},
        "proporciones": {n: round(len(d) / (len(train) + len(val) + len(test)), 4)
                         for n, d in [("train", train), ("val", val), ("test", test)]},
        "peliculas_compartidas": {f"{a}-{b}": len(g[a] & g[b]) for a, b in pares},
        "textos_compartidos": {f"{a}-{b}": len(t[a] & t[b]) for a, b in pares},
        "ids_compartidos": {f"{a}-{b}": len(i[a] & i[b]) for a, b in pares},
    }
    res["sin_fuga"] = all(v == 0 for k in ("peliculas_compartidas", "textos_compartidos",
                                           "ids_compartidos") for v in res[k].values())
    return res


# ----------------------------------------------------------------------------
# 3. Entrenamiento (Hugging Face Trainer)
# ----------------------------------------------------------------------------
class _DatasetTokenizado:
    """Dataset mínimo para el Trainer: tokeniza una vez (truncando a MAX_TOKENS)
    y deja el padding para el collator (padding dinámico por lote)."""

    def __init__(self, textos, labels, tokenizer, max_tokens=MAX_TOKENS):
        enc = tokenizer(list(textos), truncation=True, max_length=max_tokens)
        self.enc = enc
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def calcular_pesos_clase(labels):
    """Pesos inversamente proporcionales a la frecuencia (corrige el desbalance:
    ~69 % positivas). Se calculan SOLO con entrenamiento."""
    cuentas = np.bincount(labels, minlength=len(ETIQUETAS)).astype(float)
    return (len(labels) / (len(ETIQUETAS) * cuentas)).tolist()


def entrenar_clasificador(train, val, dir_salida="models/clasificador_polaridad",
                          modelo_base=MODELO_BASE, epocas=MAX_EPOCAS, lr=3e-5,
                          batch=16, semilla=SEMILLA, usar_pesos=True,
                          dir_checkpoints="models/checkpoints"):
    """Fine-tuning de DistilBETO. Devuelve (trainer, historial_df).

    - max 512 tokens (truncation), máx. 3 épocas (se valida con assert).
    - Selección del mejor checkpoint por F1 macro en VALIDACIÓN (nunca en test).
    - Pérdida con pesos de clase (opcional).
    - Guarda modelo + tokenizador + label_map en `dir_salida`.
    """
    import inspect
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments,
                              set_seed)

    assert epocas <= MAX_EPOCAS, f"El enunciado permite como máximo {MAX_EPOCAS} épocas"
    fijar_semilla(semilla)
    set_seed(semilla)

    tok = AutoTokenizer.from_pretrained(modelo_base)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        modelo_base, num_labels=len(ETIQUETAS), id2label=ID2LABEL, label2id=LABEL2ID)

    ds_train = _DatasetTokenizado(train["texto"], train["label"], tok)
    ds_val = _DatasetTokenizado(val["texto"], val["label"], tok)

    pesos = torch.tensor(calcular_pesos_clase(train["label"].values), dtype=torch.float) \
        if usar_pesos else None

    class TrainerPonderado(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            salida = model(**inputs)
            w = pesos.to(salida.logits.device) if pesos is not None else None
            perdida = torch.nn.functional.cross_entropy(salida.logits, labels, weight=w)
            return (perdida, salida) if return_outputs else perdida

    def metricas(pred):
        return metricas_basicas(pred.label_ids, pred.predictions.argmax(-1))

    kwargs = dict(
        output_dir=dir_checkpoints, num_train_epochs=epocas, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch * 2,
        weight_decay=0.01, warmup_ratio=0.1, seed=semilla, data_seed=semilla,
        save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="f1_macro", greater_is_better=True,
        logging_strategy="epoch", report_to="none",
        fp16=torch.cuda.is_available(), group_by_length=True,
    )
    # El argumento se renombró en transformers >= 4.41
    nombre_eval = "eval_strategy" if "eval_strategy" in inspect.signature(
        TrainingArguments.__init__).parameters else "evaluation_strategy"
    kwargs[nombre_eval] = "epoch"
    args = TrainingArguments(**kwargs)

    trainer = TrainerPonderado(model=modelo, args=args, train_dataset=ds_train,
                               eval_dataset=ds_val, data_collator=DataCollatorWithPadding(tok),
                               compute_metrics=metricas)
    trainer.train()

    Path(dir_salida).mkdir(parents=True, exist_ok=True)
    trainer.save_model(dir_salida)
    tok.save_pretrained(dir_salida)
    with open(Path(dir_salida) / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"etiquetas": ETIQUETAS, "max_tokens": MAX_TOKENS,
                   "modelo_base": modelo_base, "semilla": semilla}, f, ensure_ascii=False, indent=2)

    hist = pd.DataFrame(trainer.state.log_history)
    return trainer, hist


# ----------------------------------------------------------------------------
# 4. Métricas
# ----------------------------------------------------------------------------
def metricas_basicas(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def evaluar_predicciones(y_true, y_pred):
    """Métricas completas: accuracy, F1 macro/weighted, por clase y matriz."""
    from sklearn.metrics import (classification_report, confusion_matrix, f1_score)
    labels = list(range(len(ETIQUETAS)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=ETIQUETAS,
                                output_dict=True, zero_division=0)
    out = metricas_basicas(y_true, y_pred)
    out["f1_weighted"] = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    out["por_clase"] = {e: {k: float(rep[e][k]) for k in ("precision", "recall", "f1-score", "support")}
                        for e in ETIQUETAS}
    out["matriz_confusion"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    out["n"] = int(len(y_true))
    return out


def metricas_por_origen(df_test, y_pred):
    """Métricas diferenciadas para reseñas traducidas vs nativas.

    Cuidado al interpretar: 'traducido' = IMDb (inglés traducido a español),
    'nativo' = SensaCine/FilmAffinity. Origen y fuente están confundidos, así
    que la diferencia mezcla traducción + dominio + estilo.
    """
    y_pred = np.asarray(y_pred)
    res = {}
    for origen in sorted(df_test["origen_texto"].unique()):
        m = (df_test["origen_texto"] == origen).values
        r = evaluar_predicciones(df_test["label"].values[m], y_pred[m])
        res[origen] = r
    return res


def graficar_matriz_confusion(matriz, titulo, ruta=None, normalizar=True):
    import matplotlib
    import matplotlib.pyplot as plt
    m = np.array(matriz, dtype=float)
    mostrar = m / m.sum(axis=1, keepdims=True).clip(min=1) if normalizar else m
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(mostrar, cmap="Blues", vmin=0, vmax=1 if normalizar else None)
    ax.set_xticks(range(len(ETIQUETAS)), ETIQUETAS)
    ax.set_yticks(range(len(ETIQUETAS)), ETIQUETAS)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(titulo, fontsize=10)
    for i in range(len(ETIQUETAS)):
        for j in range(len(ETIQUETAS)):
            txt = f"{mostrar[i, j]:.0%}\n({int(m[i, j])})" if normalizar else f"{int(m[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    color="white" if mostrar[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if ruta:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=150)
    return fig


def predecir(modelo, tokenizer, textos, batch=32, max_tokens=MAX_TOKENS, dispositivo=None):
    """Probabilidades (n, 3) para una lista de textos. Ordena por longitud para
    acelerar y restaura el orden original."""
    import torch
    dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    modelo = modelo.to(dispositivo).eval()
    textos = list(textos)
    orden = np.argsort([len(t) for t in textos])
    probs = np.zeros((len(textos), len(ETIQUETAS)), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(textos), batch):
            idx = orden[i:i + batch]
            enc = tokenizer([textos[j] for j in idx], truncation=True, max_length=max_tokens,
                            padding=True, return_tensors="pt").to(dispositivo)
            p = torch.softmax(modelo(**enc).logits, dim=-1).cpu().numpy()
            probs[idx] = p
    return probs


# ----------------------------------------------------------------------------
# 5. Baseline Zero-Shot
# ----------------------------------------------------------------------------
HIPOTESIS_ZS = {
    "negativa": "La opinión sobre la película es negativa.",
    "intermedia": "La opinión sobre la película es mixta o regular.",
    "positiva": "La opinión sobre la película es positiva.",
}


def zeroshot_nli(textos, modelo=MODELO_ZEROSHOT, batch=16, max_tokens=MAX_TOKENS):
    """Zero-Shot con un modelo NLI multilingüe (sin ver ni una reseña etiquetada).

    Cada reseña es la 'premisa' y cada etiqueta una 'hipótesis' en español; se
    elige la etiqueta con mayor probabilidad de entailment. Devuelve array de
    ids (0/1/2) y matriz de puntajes.
    """
    import torch
    from transformers import pipeline
    zs = pipeline("zero-shot-classification", model=modelo,
                  device=0 if torch.cuda.is_available() else -1)
    candidatas = [HIPOTESIS_ZS[e] for e in ETIQUETAS]
    textos = [t[:4000] for t in textos]          # recorte de caracteres previo (el pipeline trunca tokens)
    preds, scores = [], []
    for i in range(0, len(textos), batch):
        r = zs(textos[i:i + batch], candidate_labels=candidatas,
               hypothesis_template="{}", multi_label=False,
               batch_size=batch)
        r = [r] if isinstance(r, dict) else r
        for x in r:
            orden = {lab: s for lab, s in zip(x["labels"], x["scores"])}
            fila = [orden[h] for h in candidatas]
            scores.append(fila)
            preds.append(int(np.argmax(fila)))
    return np.array(preds), np.array(scores)


def zeroshot_ollama(textos, modelo=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
                    host=os.getenv("OLLAMA_HOST", "http://localhost:11434")):
    """Zero-Shot opcional con el LLM local (Qwen3 vía Ollama). Lento: usar sobre
    una submuestra. Devuelve ids; si la salida no es válida marca -1."""
    import ollama
    cli = ollama.Client(host=host)
    preds = []
    for t in textos:
        prompt = ("Clasifica la polaridad de esta reseña de cine como exactamente una de: "
                  "negativa, intermedia, positiva. Responde solo con la palabra.\n\n"
                  f"Reseña: {t[:2000]}\n\nPolaridad:")
        r = cli.chat(model=modelo, messages=[{"role": "user", "content": prompt}],
                     options={"temperature": 0}, think=False)
        txt = re.sub(r"<think>.*?</think>", "", r["message"]["content"], flags=re.S).lower()
        hallada = [e for e in ETIQUETAS if e in txt]
        preds.append(LABEL2ID[hallada[0]] if len(hallada) == 1 else -1)
    return np.array(preds)


# ----------------------------------------------------------------------------
# 6. Baseline del Proyecto 2 (TF-IDF + Regresión Logística) en la MISMA partición
# ----------------------------------------------------------------------------
# Resultados reportados por el Proyecto 2 (resumen_comparacion.csv; partición
# 80/20 aleatoria sobre 12.368 reseñas). NO son directamente comparables con la
# partición actual, por eso también se reentrena el baseline aquí.
PROYECTO2_REPORTADO = {
    "TF-IDF": {"accuracy": 0.7652, "f1_macro": 0.6618},
    "BoW": {"accuracy": 0.7724, "f1_macro": 0.6376},
    "BETO (CLS + LogReg)": {"accuracy": 0.6880, "f1_macro": 0.5909},
    "Word2Vec Skip-Gram": {"accuracy": 0.6435, "f1_macro": 0.5663},
    "Word2Vec CBOW": {"accuracy": 0.6330, "f1_macro": 0.5513},
}


def baseline_tfidf(train, test, semilla=SEMILLA):
    """Mejor clasificador del Proyecto 2 (por F1 macro): TF-IDF (10.000 términos)
    + Regresión Logística con class_weight='balanced'. Se ajusta solo con train."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(max_features=10000, token_pattern=r"(?u)\b\w+\b")
    Xtr = vec.fit_transform(train["texto"])
    clf = LogisticRegression(max_iter=1500, class_weight="balanced", solver="lbfgs",
                             random_state=semilla).fit(Xtr, train["label"])
    return clf.predict(vec.transform(test["texto"])), (vec, clf)


# ----------------------------------------------------------------------------
# 7. API para el chatbot (Persona 3)
# ----------------------------------------------------------------------------
class ClasificadorPolaridad:
    """Carga el modelo guardado y clasifica reseñas. Funciona en local, sin red.

    >>> clf = ClasificadorPolaridad("models/clasificador_polaridad")
    >>> clf.clasificar(["Una obra maestra", "Aburrida y sin ritmo"])
    [{'etiqueta': 'positiva', 'confianza': 0.97, 'probabilidades': {...}}, ...]
    """

    def __init__(self, ruta=RUTA_MODELO_DEFECTO, dispositivo=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        ruta = Path(ruta)
        if not (ruta / "config.json").exists():
            raise FileNotFoundError(
                f"No hay un modelo guardado en '{ruta}'. Ejecute 03_finetuning_clasificador.ipynb "
                "o descargue la carpeta models/ del repositorio.")
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(ruta), local_files_only=True)
        self.modelo = AutoModelForSequenceClassification.from_pretrained(
            str(ruta), local_files_only=True).to(self.dispositivo).eval()

    def clasificar(self, textos, batch=16):
        if isinstance(textos, str):
            textos = [textos]
        textos = [t if isinstance(t, str) and t.strip() else "." for t in textos]
        if not textos:
            return []
        probs = predecir(self.modelo, self.tokenizer, textos, batch=batch,
                         dispositivo=self.dispositivo)
        salida = []
        for p in probs:
            k = int(p.argmax())
            salida.append({"etiqueta": ID2LABEL[k], "confianza": float(p[k]),
                           "probabilidades": {e: float(p[i]) for i, e in enumerate(ETIQUETAS)}})
        return salida


_CLASIFICADOR = None


def cargar_clasificador(ruta=RUTA_MODELO_DEFECTO):
    """Singleton: carga el modelo una sola vez por proceso."""
    global _CLASIFICADOR
    if _CLASIFICADOR is None:
        _CLASIFICADOR = ClasificadorPolaridad(ruta)
    return _CLASIFICADOR


def clasificar_resenas(textos, ruta=RUTA_MODELO_DEFECTO):
    """Función simple para el chatbot: lista de textos -> lista de dicts."""
    return cargar_clasificador(ruta).clasificar(textos)


def enriquecer_resultados(resultados, polaridad=None, confianza_min=0.0,
                          columna_texto="texto", ruta=RUTA_MODELO_DEFECTO):
    """Enriquece (y opcionalmente filtra) el DataFrame que devuelve rag_utils.buscar().

    Añade las columnas:
      - polaridad_pred      etiqueta predicha por el modelo
      - confianza_pred      probabilidad de esa etiqueta
      - coincide_calificacion  True si la predicción coincide con la polaridad
                               derivada de la calificación del usuario (si existe)
    Parámetros:
      polaridad      'positiva' | 'intermedia' | 'negativa' | None  -> filtra
      confianza_min  descarta predicciones por debajo de este umbral (0-1)
    Devuelve un DataFrame nuevo; el original no se modifica.
    """
    if resultados is None or len(resultados) == 0:
        return resultados
    res = resultados.copy()
    preds = clasificar_resenas(res[columna_texto].tolist(), ruta=ruta)
    res["polaridad_pred"] = [p["etiqueta"] for p in preds]
    res["confianza_pred"] = [round(p["confianza"], 4) for p in preds]
    if "polaridad" in res.columns:
        res["coincide_calificacion"] = res["polaridad_pred"] == res["polaridad"]
    if polaridad:
        res = res[res["polaridad_pred"] == polaridad]
    if confianza_min:
        res = res[res["confianza_pred"] >= confianza_min]
    return res.reset_index(drop=True)


def resumen_polaridad(resultados_enriquecidos):
    """Conteo de polaridades en los chunks recuperados; útil para el prompt
    ('3 de 5 reseñas son positivas')."""
    if resultados_enriquecidos is None or len(resultados_enriquecidos) == 0:
        return {e: 0 for e in ETIQUETAS}
    c = resultados_enriquecidos["polaridad_pred"].value_counts()
    return {e: int(c.get(e, 0)) for e in ETIQUETAS}


# ----------------------------------------------------------------------------
# 8. metricas.json (compartido con la Persona 3)
# ----------------------------------------------------------------------------
def actualizar_metricas_json(ruta, clave, valor):
    """Escribe `valor` bajo `clave` SIN borrar las demás claves del archivo.

    La Persona 3 añade 'conversaciones_prueba' al mismo metricas.json, así que
    siempre se lee, se fusiona y se vuelve a escribir (nunca se sobrescribe todo).
    """
    ruta = Path(ruta)
    datos = {}
    if ruta.exists():
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
    datos[clave] = valor
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    return datos
