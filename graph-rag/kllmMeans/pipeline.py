"""
pipeline.py
-----------
Applique kLLMmeans ou kNLPmeans sur un corpus préprocessé.

Usage basique :
    from pipeline import run_clustering
    results = run_clustering(data_name='goemo', algo='kllm', llm_type='gemma3:1b')
    results = run_clustering(data_name='goemo', algo='knlp', nlp_type='lsa')
"""

import os
import pickle
import numpy as np

from kllm import kLLMmeans, kNLPmeans


# ---------------------------------------------------------------------------
# Constantes par défaut
# ---------------------------------------------------------------------------

PROCESSED_DIR = "processed_data"
RESULTS_DIR   = "results"

DEFAULT_EMB_TYPE         = 'ollama'
DEFAULT_MAX_ITER         = 120
DEFAULT_TOL              = 1e-4


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _load_data(data_name: str, processed_dir: str, emb_type: str):
    """Charge data_dict et sentences_dict depuis les .pkl."""
    data_path = os.path.join(processed_dir, f"data_{data_name}.pkl")
    sent_path = os.path.join(processed_dir, f"data_sentences_{data_name}.pkl")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Fichier non trouvé : {data_path}\n"
            "Lance d'abord run_preprocessing()."
        )

    with open(data_path, "rb") as f:
        data_dict = pickle.load(f)
    with open(sent_path, "rb") as f:
        sentences_dict = pickle.load(f)

    if emb_type not in data_dict['embeddings']:
        available = list(data_dict['embeddings'].keys())
        raise KeyError(
            f"emb_type='{emb_type}' absent des embeddings disponibles : {available}"
        )

    return data_dict, sentences_dict


def _oracle_centroids(emb_data: np.ndarray, labels: list, num_clusters: int):
    """Calcule les centroïdes oracles à partir des vrais labels."""
    clustered = {i: [] for i in range(num_clusters)}
    for emb, lbl in zip(emb_data, labels):
        if lbl >= 0:
            clustered[lbl].append(emb)
    return [
        np.mean(clustered[i], axis=0) if clustered[i] else None
        for i in range(num_clusters)
    ]


def _display_clusters(assignments, summaries, documents, num_clusters, max_docs=5):
    """Affiche un aperçu lisible des clusters et leurs summaries."""
    print("\n" + "=" * 60)
    print("RÉSULTATS DU CLUSTERING")
    print("=" * 60)
    for c in range(num_clusters):
        indices = [i for i, a in enumerate(assignments) if a == c]
        summary = summaries[c] if summaries and c < len(summaries) else "—"
        print(f"\n── Cluster {c} ({len(indices)} docs) ──")
        print(f"   Summary : {summary}")
        print(f"   Exemples :")
        for idx in indices[:max_docs]:
            print(f"     • {documents[idx][:120]}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Fonction principale
# ---------------------------------------------------------------------------

def run_clustering(
    data_name: str,
    algo: str = 'kllm',
    # --- kLLMmeans params ---
    llm_type: str = 'gemma3:1b',
    force_context_length: int = 0,
    max_llm_iter: int = 5,
    # --- kNLPmeans params ---
    nlp_type: str = 'lsa',
    top_k: int = 5,
    # --- params communs ---
    emb_type: str = DEFAULT_EMB_TYPE,
    random_state: int = 0,
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
    processed_dir: str = PROCESSED_DIR,
    results_dir: str = RESULTS_DIR,
    display: bool = True,
    save: bool = True,
) -> dict:
    """
    Applique kLLMmeans ou kNLPmeans sur un corpus préprocessé.

    Paramètres
    ----------
    data_name            : identifiant du dataset (doit avoir un .pkl dans processed_dir).
    algo                 : 'kllm' ou 'knlp'.
    llm_type             : modèle LLM pour kLLMmeans (ex: 'gemma3:1b', 'gpt-4o').
    force_context_length : 0 = contexte complet, N = tronqué à N docs par résumé.
    max_llm_iter         : nb max d'itérations LLM/NLP.
    nlp_type             : algorithme NLP pour kNLPmeans ('lsa', 'centroid', 'textrank').
    top_k                : nb de phrases extraites par doc pour kNLPmeans.
    emb_type             : type d'embedding ('ollama', 'openai', ...).
    random_state         : graine aléatoire.
    max_iter             : nb max d'itérations k-means internes.
    tol                  : tolérance de convergence.
    processed_dir        : dossier contenant les .pkl de préprocessing.
    results_dir          : dossier de sauvegarde des résultats.
    display              : affiche un aperçu des clusters en sortie.
    save                 : sauvegarde les résultats en .pkl.

    Retourne
    --------
    dict avec assignments, summaries, embeddings, centroids et métadonnées.
    """

    algo = algo.lower()
    if algo not in ('kllm', 'knlp'):
        raise ValueError("algo doit être 'kllm' ou 'knlp'.")

    # ------------------------------------------------------------------
    # 1. Chargement
    # ------------------------------------------------------------------
    print(f"[pipeline] Chargement de '{data_name}' (emb={emb_type})...")
    data_dict, sentences_dict = _load_data(data_name, processed_dir, emb_type)

    documents    = data_dict['documents']
    labels       = data_dict['labels']
    num_clusters = data_dict['num_clusters']
    prompt       = data_dict['prompt']
    text_type    = data_dict['text_type']
    emb_data     = data_dict['embeddings'][emb_type]
    text_sentences = sentences_dict[emb_type]

    # ------------------------------------------------------------------
    # 2. Clustering
    # ------------------------------------------------------------------
    print(f"[pipeline] Algo : {algo.upper()} | clusters : {num_clusters} | seed : {random_state}")

    if algo == 'kllm':
        print(f"           LLM : {llm_type} | context_length : {force_context_length} | llm_iter : {max_llm_iter}")
        (assignments, final_summaries, final_summary_embeddings,
         final_centroids, summaries_evolution, centroids_evolution) = kLLMmeans(
            documents,
            prompt=prompt,
            text_type=text_type,
            num_clusters=num_clusters,
            force_context_length=force_context_length,
            max_llm_iter=max_llm_iter,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            emb_type=emb_type,
            text_features=emb_data,
            model=llm_type,
        )
        algo_params = {
            'llm_type': llm_type,
            'force_context_length': force_context_length,
            'max_llm_iter': max_llm_iter,
        }

    else:  # knlp
        print(f"           NLP : {nlp_type} | top_k : {top_k} | llm_iter : {max_llm_iter}")
        (assignments, final_summaries, final_summary_embeddings,
         final_centroids, summaries_evolution, centroids_evolution) = kNLPmeans(
            documents,
            num_clusters=num_clusters,
            force_context_length=0,
            max_llm_iter=max_llm_iter,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            emb_type=emb_type,
            text_features=emb_data,
            top_k=top_k,
            text_sentences=text_sentences,
            nlp=nlp_type,
        )
        algo_params = {
            'nlp_type': nlp_type,
            'top_k': top_k,
            'max_llm_iter': max_llm_iter,
        }

    # ------------------------------------------------------------------
    # 3. Résultats
    # ------------------------------------------------------------------
    results = {
        'data_name': data_name,
        'algo': algo,
        'algo_params': algo_params,
        'emb_type': emb_type,
        'random_state': random_state,
        'num_clusters': num_clusters,
        'assignments': assignments,
        'final_summaries': final_summaries,
        'final_summary_embeddings': final_summary_embeddings,
        'final_centroids': final_centroids,
        'summaries_evolution': summaries_evolution,
        'centroids_evolution': centroids_evolution,
        'documents': documents,
        'labels': labels,
    }

    # ------------------------------------------------------------------
    # 4. Affichage
    # ------------------------------------------------------------------
    if display:
        _display_clusters(assignments, final_summaries, documents, num_clusters)

    # ------------------------------------------------------------------
    # 5. Sauvegarde
    # ------------------------------------------------------------------
    if save:
        _ensure_dir(results_dir)
        tag = f"{algo}_{emb_type}_{data_name}_seed{random_state}"
        out_path = os.path.join(results_dir, f"pipeline_results_{tag}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(results, f)
        print(f"[pipeline] ✓ Résultats sauvegardés → {out_path}")

    return results
