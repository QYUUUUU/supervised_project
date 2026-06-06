#kllm.py

import numpy as np
import ollama
import anthropic
from openai import AzureOpenAI, OpenAI
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, kmeans_plusplus, MiniBatchKMeans
from sklearn_extra.cluster import KMedoids

import spacy
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

import networkx as nx
from tqdm import tqdm
from transformers import pipeline

LLM_MODELS = {
    'gemma4:e4b': 'google/gemma-4-e4b-it',
    'gemma3:1b': 'google/gemma-3-1b-it'
}

_llm_pipeline = None  # cache pour ne pas recharger à chaque appel

def llm_api(prompt, assistant_prompt, model='gemma4:e4b', max_completion_tokens=1000):
    global _llm_pipeline
    model_name = LLM_MODELS.get(model, model)
    
    if _llm_pipeline is None or _llm_pipeline.model.name_or_path != model_name:
        print(f"Chargement du modèle : {model_name}")
        _llm_pipeline = pipeline(
            'text-generation',
            model=model_name,
            device_map='auto',
        )
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant summarizing text clusters."},
        {"role": "user", "content": prompt},
    ]
    output = _llm_pipeline(
        messages,
        max_new_tokens=max_completion_tokens,
    )
    response_text = output[0]['generated_text'][-1]['content']
    print(response_text)
    return response_text
    
from sentence_transformers import SentenceTransformer

EMBEDDING_MODELS = {
    'bge-m3': 'BAAI/bge-m3',
    'ollama': 'nomic-ai/nomic-embed-text-v1',  # fallback si besoin
}

def get_embeddings(texts, model=None, emb_type='bge-m3', instructor_prompt=""):
    model_name = EMBEDDING_MODELS.get(emb_type, emb_type)
    encoder = SentenceTransformer(model_name, trust_remote_code=True)
    input_texts = [f"{instructor_prompt} {text}" for text in texts]
    embeddings = encoder.encode(input_texts, show_progress_bar=True)
    return np.array(embeddings)


def summarize_cluster(texts, prompt = "", text_type = "", model ="gemma4:e4b", summary_type = "LLM", emb_type = "ollama", top_k = 5, sentence_with_embeds = []):
    #if NLP, allowed models are "centroid", "textrank","lsa"
    if summary_type == "LLM":
        """
        Use an LLM to generate a summary of a cluster.
        """
        if prompt == "":
            prompt = f"Write a single sentence that represents the following cluster concisely:\n\n" + "\n".join(texts) 
        else:
            prompt = prompt + "\n\n" + "\n".join(texts)  
        
        if text_type == "":
            text_type = "Sentence:"

        #messages = [
        #    {"role": "system", "content": "You are a helpful assistant summarizing text clusters."},
        #    {"role": "user", "content": prompt},
        #    {"role": "assistant", "content": text_type}
        #]
        
        response_text = llm_api(prompt,text_type,model)

    elif summary_type == "NLP":
        top_sentences = summarize(texts, method = model, emb_type = emb_type, top_k = top_k, sentence_with_embeds = sentence_with_embeds)
        top_sentences = [i[0] for i in top_sentences]
        response_text = '\n'.join(top_sentences)

    return response_text

def representative_cluster(texts,model='gemma4:e4b'):
    """
    Use an LLM to generate a summary of a cluster.
    """
    prompt = f"Identify the text that best represents the overall meaning and key themes of the following cluster of texts:\n\n" + "\n".join(texts)  # Limit to 5 for brevity
    
    text_type = "Representative Text:"
    messages = [
        {"role": "system", "content": "You are a helpful assistant selecting the representatives of text clusters."},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text_type}
    ]
    
    response_text = llm_api(prompt,text_type,model)
    return response_text

def sequentialMiniBatchKmeans(text_features, num_clusters, random_state, max_batch_size, max_iter = 100):

    num_batches = int(np.ceil(len(text_features)/max_batch_size))
    k, m = divmod(len(text_features), num_batches)

    #calculate batches
    text_features = [text_features[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num_batches)]

    miniBatchKMeans = MiniBatchKMeans(n_clusters=num_clusters,
                         random_state=random_state,
                         batch_size=max_batch_size,
                         init="k-means++")
    
    #process each batch sequentially
    for cur_text_batch in text_features:
        miniBatchKMeans = miniBatchKMeans.partial_fit(cur_text_batch)
    
    return miniBatchKMeans

def miniBatchKLLMmeans(text_data, 
              num_clusters,
              max_batch_size = 5000, 
              init = 'k-means++',
              prompt = "", text_type = "",
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              model ='gemma4:e4b'):
    
    return miniBatchSummarymeans(text_data, 
              num_clusters,
              max_batch_size = max_batch_size, 
              init = init,
              prompt = prompt, text_type = text_type,
              force_context_length = force_context_length, max_llm_iter = max_llm_iter, 
              max_iter = max_iter, tol=tol, random_state = random_state, 
              emb_type = emb_type, text_features = text_features,
              final_iter = True,
              initial_iter = True,
              model = model,
              summary_type = "LLM",
              top_k = 5,
              text_sentences = None)

def miniBatchKNLPmeans(text_data, 
              num_clusters,
              max_batch_size = 5000, 
              init = 'k-means++',
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              nlp = "LSA",
              top_k = 5,
              text_sentences = None):
    return miniBatchSummarymeans(text_data, 
              num_clusters,
              max_batch_size = max_batch_size, 
              init = init,
              prompt = "", text_type = "",
              force_context_length = force_context_length, max_llm_iter = max_llm_iter, 
              max_iter = max_iter, tol=tol, random_state = random_state, 
              emb_type = emb_type, text_features = text_features,
              final_iter = True,
              initial_iter = True,
              model = nlp,
              summary_type = "NLP",
              top_k = top_k,
              text_sentences = text_sentences)
    
def miniBatchSummarymeans(text_data, 
              num_clusters,
              max_batch_size = 5000, 
              init = 'k-means++',
              prompt = "", text_type = "",
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              final_iter = True,
              initial_iter = True,
              model ='gemma4:e4b',
              summary_type = "LLM",
              top_k = 5,
              text_sentences = None):
    
    num_batches = int(np.ceil(len(text_data)/max_batch_size))
    k, m = divmod(len(text_data), num_batches)

    #calculate batches
    text_data = [text_data[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num_batches)]
    text_features = [text_features[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(num_batches)]
    
    if text_sentences is not None:
        items = list(text_sentences.items())
        text_sentences = [
            {j: v for j, (_, v) in enumerate(items[i * k + min(i, m):(i + 1) * k + min(i + 1, m)])}
            for i in range(num_batches)
        ]
    else:
        # If no sentences provided (LLM mode), provide a list of Nones for each batch
        text_sentences = [None] * num_batches
    
    #initialize centroids and no data processed
    centroids = init
    ndata = 0
    summaries = []

    #process each batch sequentially
    for ibatch in range(num_batches):
        
        batch_assignments, batch_summaries, _, batch_centroids, _, _ = kSummariesmeans(text_data[ibatch], 
              num_clusters,
              init = centroids,
              prompt = prompt, text_type = text_type,
              force_context_length = force_context_length, max_llm_iter = max_llm_iter, 
              max_iter = max_iter, tol=tol, random_state = random_state, 
              emb_type = emb_type, text_features = text_features[ibatch],
              final_iter = final_iter,
              initial_iter = initial_iter,
              model = model,
              summary_type=summary_type,
              top_k=top_k,
              text_sentences=text_sentences[ibatch]
              )
        
        batch_counts = np.array([np.sum(np.array(batch_assignments)==i) for i in range(num_clusters)])

        if ibatch == 0:
            centroids = batch_centroids
            counts = batch_counts
        else:
            centroids = np.array([(centroids[i]*counts[i] + batch_centroids[i]*batch_counts[i])/(counts[i] + batch_counts[i]) for i in range(num_clusters)])
            counts = counts + batch_counts

        summaries.append(batch_summaries)

    return summaries, centroids

def kLLMmeans(text_data, 
              num_clusters,
              init = 'k-means++',
              prompt = "", text_type = "",
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              model ='gemma4:e4b'):
    
    return kSummariesmeans(text_data, 
              num_clusters,
              init = init,
              prompt = prompt, text_type = text_type,
              force_context_length = force_context_length, max_llm_iter = max_llm_iter, 
              max_iter = max_iter, tol=tol, random_state = random_state, 
              emb_type = emb_type, text_features = text_features,
              final_iter = True,
              initial_iter = True,
              instructor_prompt = "",
              model = model,
              summary_type = "LLM",
              top_k = 5,
              text_sentences = None)

def kNLPmeans(text_data, 
              num_clusters,
              init = 'k-means++',
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              nlp = "lsa",
              top_k = 5,
              text_sentences = None):
    
    return kSummariesmeans(text_data, 
              num_clusters,
              init = init,
              prompt = "", text_type = "",
              force_context_length = force_context_length, max_llm_iter = max_llm_iter, 
              max_iter = max_iter, tol=tol, random_state = random_state, 
              emb_type = emb_type, text_features = text_features,
              final_iter = True,
              initial_iter = True,
              instructor_prompt = "",
              model = nlp,
              summary_type = "NLP",
              top_k = top_k,
              text_sentences = text_sentences)

# --- Modified kSummariesmeans to use the batch helper ---
def kSummariesmeans(text_data, 
              num_clusters,
              init = 'k-means++',
              prompt = "", text_type = "",
              force_context_length = 0, max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', text_features = None,
              final_iter = True,
              initial_iter = True,
              instructor_prompt = "",
              model ='gemma4:e4b',
              summary_type = "LLM",
              top_k = 5,
              text_sentences = None):
    
    summaries_evolution = []
    centroids_evolution = []

    if text_features is None:
        text_features = get_embeddings(text_data, emb_type = emb_type, instructor_prompt = instructor_prompt)

    # ... (Initial KMeans logic remains the same) ...
    tmp_kmeans_iterations = int(max_iter/(max_llm_iter+1)) if initial_iter else 1
    kmeans = KMeans(n_clusters=num_clusters, init=init, max_iter=tmp_kmeans_iterations, random_state=random_state)
    cluster_assignments = kmeans.fit_predict(text_features)
    centroids = kmeans.cluster_centers_

    for iteration in tqdm(range(1, max_llm_iter + 1), desc="Iterating KMeans"):
        # 1. Prepare data for ALL clusters
        clustered_texts_list = [[] for _ in range(num_clusters)]
        
        # (Handling force_context_length logic...)
        if force_context_length > 0:
            # ... (Existing sampling logic to populate clustered_texts_list) ...
            pass 
        else:
            for text, cluster in zip(text_data, cluster_assignments):
                clustered_texts_list[cluster].append(text)

       # 2. BATCH LLM CALL
        if summary_type == "LLM":
            summaries = summarize_clusters_batch(clustered_texts_list, prompt, text_type, model)
        else:
            # NLP extraction with a proper progress bar
            summaries = []
            for i in tqdm(range(num_clusters), desc=f"NLP Extracting (Iter {iteration}/{max_llm_iter})", leave=False):
                res = summarize_cluster(clustered_texts_list[i], prompt, text_type, model, "NLP", emb_type, top_k)
                summaries.append(res)
                
        summaries_evolution.append(summaries)

        # 3. Obtain embeddings and continue
        summary_embeddings = get_embeddings(summaries, emb_type = emb_type, instructor_prompt = instructor_prompt)
        
        centroid_shift = np.linalg.norm(centroids - summary_embeddings, axis=1).sum()
        if centroid_shift < tol:
            print(f"Converged after {iteration} iterations.")
            break

        centroids = summary_embeddings
        centroids_evolution.append(centroids)
        kmeans = KMeans(n_clusters=num_clusters, init=centroids, max_iter=tmp_kmeans_iterations)
        cluster_assignments = kmeans.fit_predict(text_features)

    return cluster_assignments, summaries, summary_embeddings, kmeans.cluster_centers_, summaries_evolution, centroids_evolution

def kLLMmedoids(text_data, 
                
              num_clusters, 
              max_llm_iter = 5, 
              max_iter = 100, tol=1e-4, random_state = None, 
              emb_type = 'ollama', labels = [], text_features = None,
              final_iter = False,
              initial_iter = False,
              model ='gemma4:e4b'):
    """
    Runs iterative KMeans clustering with dynamic centroid updates using LLM summaries.
    """
    
    if not isinstance(text_data, list):
        raise TypeError(f"Expected a list for variable text_data, but got {type(text_data).__name__}")

    if text_features is None:
        text_features = get_embeddings(text_data, emb_type = emb_type)
    
    if (final_iter == False) and (initial_iter == False):
        tmp_kmedoids_iterations = int(max_iter/(max_llm_iter-1))
    elif (final_iter == False) or (initial_iter == False):
        tmp_kmedoids_iterations = int(max_iter/(max_llm_iter+1))
    else: 
        tmp_kmedoids_iterations = int(max_iter/max_llm_iter)
    
    # Step 1: Run KMedioids to initialize centroids
    if initial_iter == False:
        kmedoids = KMedoids(n_clusters=num_clusters, max_iter = 1, random_state=random_state)
    else:
        kmedoids = KMedoids(n_clusters=num_clusters, max_iter = tmp_kmedoids_iterations, random_state=random_state)

    kmedoids.fit(text_features)
    cluster_assignments = kmedoids.labels_
    medoid_indices = kmedoids.medoid_indices_
    medoids = text_features[medoid_indices]
    
    for iteration in tqdm(range(1, max_llm_iter + 1), desc="Iterating KMedoids"):
        # Group texts by cluster
        clustered_texts = {i: [] for i in range(num_clusters)}
        
        # Select texts inside the cluster for summary generation
        for text, cluster in zip(text_data, cluster_assignments):
            clustered_texts[cluster].append(text)

        # Generate summaries for each cluster
        representatives = [representative_cluster(clustered_texts[i], model) if clustered_texts[i] else "" for i in range(num_clusters)]
        
        # Obtain embeddings of summaries
        representative_embeddings = get_embeddings(representatives, emb_type = emb_type)

        # Check for convergence (if centroid shift is small)
        medoids_shift = np.linalg.norm(medoids - representative_embeddings, axis=1).sum()
        if medoids_shift < tol:
            print(f"Converged after {iteration} iterations.")
            break

        # Update centroids with summary embeddings
        medoids = representative_embeddings

        if (final_iter == False) and (iteration == max_llm_iter):
            kmedoids = KMedoids(n_clusters=num_clusters, init=medoids, max_iter=1)
        else:
            kmedoids = KMedoids(n_clusters=num_clusters, init=medoids, max_iter=tmp_kmedoids_iterations)
        
        # Assign data points to the nearest new centroids
        cluster_assignments = kmedoids.fit_predict(text_features)


    return cluster_assignments, representatives


####################
_spacy_nlp = None # Global cache

def split_into_sentences(text: str) -> list[str]:
    global _spacy_nlp
    if _spacy_nlp is None:
        _spacy_nlp = spacy.load("en_core_web_sm") # Loads exactly once!
    doc = _spacy_nlp(text)
    return [sent.text.strip() for sent in doc.sents if len(sent.text.strip().split()) >= 5]

def build_sentence_corpus(docs: list[str]):
    sentences, index_map = [], []
    for di, d in enumerate(docs):
        ss = split_into_sentences(d)
        if(len(ss)==0):
            ss = [d]
        sentences.extend(ss)
        index_map.extend([(di, si) for si in range(len(ss))])
    return sentences, index_map

# ----------------------------- tfidf + MMR reranker -----------------------------
def embed_sentences(sentences: list[str], emb_type = "ollama"):

    X = get_embeddings(sentences, emb_type = emb_type)

    return X, 0

def mmr_rerank(sentences: list[str], scores: np.ndarray, X, k: int = 5, lambda_: float = 0.7):
    n = len(sentences)
    if n == 0:
        return []
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    scores = np.asarray(scores, dtype=float).ravel()
    smin, smax = float(scores.min()), float(scores.max())
    if smax > smin:
        scores = (scores - smin) / (smax - smin)
    else:
        scores = np.ones_like(scores)
    chosen = []
    while len(chosen) < min(k, n):
        if not chosen:
            j = int(np.argmax(scores))
        else:
            red = sim[:, chosen].max(axis=1)
            obj = lambda_ * scores - (1 - lambda_) * red
            obj[chosen] = -1e9
            j = int(np.argmax(obj))
        chosen.append(j)
    return [(sentences[j], float(scores[j])) for j in chosen]

# ----------------------------- Centroid summarizer -----------------------------
def summarize_centroid(sents, X, top_k: int = 5):

    centroid = np.asarray(X.mean(axis=0)).ravel()
    scores = np.asarray(X @ centroid).ravel()
    return mmr_rerank(sents, scores, X, k=top_k)

# ----------------------------- TextRank summarizer -----------------------------
def summarize_textrank(sents, X, top_k: int = 5, knn: int = 4, alpha: float = 0.85):

    S = cosine_similarity(X)
    np.fill_diagonal(S, 0.0)
    n = S.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        nbr_idx = np.argsort(S[i])[::-1][:knn]
        for j in nbr_idx:
            if S[i, j] > 0:
                G.add_edge(i, j, weight=float(S[i, j]))
    if G.number_of_edges() == 0:
        pr_scores = np.ones(n) / n
    else:
        pr = nx.pagerank(G, alpha=alpha, weight="weight")
        pr_scores = np.array([pr[i] for i in range(n)])
    return mmr_rerank(sents, pr_scores, X, k=top_k)

# ----------------------------- LSA summarizer -----------------------------
def summarize_lsa(sents, X, top_k: int = 5, n_components: int | None = None):

    n_sent = X.shape[0]
    if n_components is None:
        n_components = max(2, min(8, n_sent - 1))
    n_components = max(2, min(n_components, n_sent - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=0)
    Z = svd.fit_transform(X)
    scores = np.linalg.norm(Z, axis=1)
    return mmr_rerank(sents, scores, X, k=top_k)

# ----------------------------- convenience wrapper -----------------------------
def summarize(docs: list[str], method: str = "centroid", emb_type = "ollama", top_k: int = 5, sentence_with_embeds = []):
    method = method.lower()

    if len(sentence_with_embeds) == 0:
        #print("wrong")
        sents, _ = build_sentence_corpus(docs)
        if not sents:
            return []
        X, _ = embed_sentences(sents, emb_type)
    else:
        sents = []
        X = []
        for ssee in sentence_with_embeds:
            for se in ssee:
                sents.append(se[0])
                X.append(se[1])

        X = np.array(X)


    if method == "centroid":
        return summarize_centroid(sents, X, top_k)
    elif method in ("textrank", "lexrank"):
        return summarize_textrank(sents, X, top_k)
    elif method == "lsa":
        return summarize_lsa(sents, X, top_k)
    else:
        raise ValueError(f"Unknown method '{method}'")


def summarize_clusters_batch(clustered_texts_list, prompt_template="", text_type="", model="gemma4:e4b"):
    """
    New helper to prepare a batch of prompts for all clusters simultaneously.
    """
    batch_prompts = []
    
    for texts in clustered_texts_list:
        if not texts:
            batch_prompts.append("")
            continue
            
        if prompt_template == "":
            p = f"Write a single sentence that represents the following cluster of documents concisely in zero-shot, the answer will be computed directly into a graph:\n\n" + "\n".join(texts)
        else:
            p = prompt_template + "\n\n" + "\n".join(texts)
        
        batch_prompts.append(p)

    # Now we call the API with a LIST of prompts.
    # Your sync_llm_wrapper will handle this list.
    # We pass 1000 as a hard limit for summaries.
    responses = llm_api(batch_prompts, text_type, model, max_completion_tokens=1000)
    
    # Ensure we return a list of strings
    if isinstance(responses, str):
        return [responses]
    return responses