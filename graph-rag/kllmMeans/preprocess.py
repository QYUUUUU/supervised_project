"""
preprocess.py
-------------
Génère les embeddings et le corpus de phrases pour un dataset connu
ou pour une liste de documents custom.

Usage basique :
    from preprocess import run_preprocessing
    run_preprocessing(data_name='goemo')                          # dataset connu
    run_preprocessing(documents=my_docs, data_name='my_corpus')  # custom
"""

import os
import pickle
from tqdm import tqdm

from kllm import get_embeddings, build_sentence_corpus, embed_sentences


# ---------------------------------------------------------------------------
# Constantes par défaut
# ---------------------------------------------------------------------------

DEFAULT_EMB_TYPES = ['ollama','bge-m3']   # ajouter 'openai', 'sbert', etc. si besoin
PROCESSED_DIR = "processed_data"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_known_dataset(data_name: str):
    """
    Charge un dataset via experiment_utils.load_dataset.
    Retourne (labels, documents, num_clusters, prompt, text_type).
    """
    from experiment_utils import load_dataset
    labels, documents, num_clusters, prompt, text_type, _ = load_dataset(
        data_name, opt=data_name[-1]
    )
    return labels, documents, num_clusters, prompt, text_type


def _build_embeddings(documents: list, emb_types: list) -> dict:
    """Calcule les embeddings pour chaque type demandé."""
    embeddings = {}
    for emb_type in emb_types:
        print(f"  → embeddings [{emb_type}]")
        embeddings[emb_type] = get_embeddings(
            documents, emb_type=emb_type, instructor_prompt=""
        )
    return embeddings


def _build_sentence_dicts(documents: list, emb_types: list) -> dict:
    """Construit le corpus de phrases avec leurs embeddings par type."""
    sentences_dict = {}
    for emb_type in emb_types:
        print(f"  → sentences [{emb_type}]")
        sents, index_map = build_sentence_corpus(documents)
        X, _ = embed_sentences(sents, emb_type=emb_type)

        text_sentences = {i: [] for i in range(len(documents))}
        for i in tqdm(range(len(sents)), desc="  mapping phrases"):
            doc_idx = index_map[i][0]
            text_sentences[doc_idx].append([sents[i], X[i]])

        sentences_dict[emb_type] = text_sentences
    return sentences_dict


# ---------------------------------------------------------------------------
# Fonction principale
# ---------------------------------------------------------------------------

def run_preprocessing(
    data_name: str = None,
    documents: list = None,
    labels: list = None,
    num_clusters: int = None,
    prompt: str = "",
    text_type: str = "text",
    emb_types: list = None,
    output_dir: str = PROCESSED_DIR,
) -> dict:
    """
    Lance le préprocessing complet et sauvegarde les fichiers .pkl.

    Paramètres
    ----------
    data_name    : nom du dataset connu ('goemo', 'bank77', etc.)
                   OU identifiant libre pour un corpus custom.
    documents    : liste de strings (documents). Si None, charge via data_name.
    labels       : liste d'entiers (optionnel pour corpus custom).
    num_clusters : nombre de clusters (obligatoire en mode custom si labels=None).
    prompt       : prompt de description du domaine (utilisé par kLLMmeans).
    text_type    : type de texte ('text', 'sentence', ...).
    emb_types    : liste de modèles d'embedding (défaut : DEFAULT_EMB_TYPES).
    output_dir   : dossier de sortie des .pkl.

    Retourne
    --------
    dict avec clés 'data_dict' et 'sentences_dict'.
    """

    if emb_types is None:
        emb_types = DEFAULT_EMB_TYPES

    _ensure_dir(output_dir)

    # ------------------------------------------------------------------
    # 1. Chargement des données
    # ------------------------------------------------------------------
    if documents is None:
        # Mode dataset connu
        if data_name is None:
            raise ValueError("Fournir data_name ou documents.")
        print(f"[preprocess] Chargement dataset : {data_name}")
        labels, documents, num_clusters, prompt, text_type = _load_known_dataset(data_name)
        print(f"[preprocess] Troncature des textes à 300 mots...")
        documents = [' '.join(t.split()[:300]) for t in documents]
    else:
        # Mode custom
        if data_name is None:
            data_name = "custom"
        print(f"[preprocess] Mode custom — {len(documents)} documents, nom='{data_name}'")

        if labels is not None and num_clusters is None:
            num_clusters = len(set(labels))
        elif labels is None and num_clusters is None:
            raise ValueError(
                "En mode custom sans labels, spécifier num_clusters."
            )
        if labels is None:
            labels = [-1] * len(documents)   # placeholder

    print(f"  Documents : {len(documents)} | Clusters : {num_clusters}")

    # ------------------------------------------------------------------
    # 2. Embeddings des documents
    # ------------------------------------------------------------------
    print("[preprocess] Calcul des embeddings documents...")
    embeddings = _build_embeddings(documents, emb_types)

    data_dict = {
        'data': data_name,
        'labels': labels,
        'num_clusters': num_clusters,
        'documents': documents,
        'embeddings': embeddings,
        'prompt': prompt,
        'text_type': text_type,
    }

    data_path = os.path.join(output_dir, f"data_{data_name}.pkl")
    with open(data_path, "wb") as f:
        pickle.dump(data_dict, f)
    print(f"  Sauvegardé → {data_path}")

    # ------------------------------------------------------------------
    # 3. Corpus de phrases
    # ------------------------------------------------------------------
    print("[preprocess] Construction du corpus de phrases...")
    sentences_dict = _build_sentence_dicts(documents, emb_types)

    sent_path = os.path.join(output_dir, f"data_sentences_{data_name}.pkl")
    with open(sent_path, "wb") as f:
        pickle.dump(sentences_dict, f)
    print(f"  Sauvegardé → {sent_path}")

    print("[preprocess] ✓ Terminé.")
    return {"data_dict": data_dict, "sentences_dict": sentences_dict}
