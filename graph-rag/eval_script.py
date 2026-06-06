import json
import os
import pickle
import re
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# =========================================================
# 1. Configuration & Global Setup
# =========================================================
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
print(f"[INFO] Using device: {DEVICE}")

print("[INFO] Loading BGE-M3 for Evaluation Metrics...")
# We use normalize_embeddings=True to allow simple dot-product for cosine similarity
embedder = SentenceTransformer("BAAI/bge-m3", device=DEVICE)

# Files configuration
GOLD_DATASET_FILE = "mix.jsonl"
OUTPUT_SUMMARY_FILE = "flat_rag_evaluation_summary.json"

SYSTEMS_TO_EVALUATE = {
    "knlp_rag": {
        "pickle": "pipeline_results_knlp_bge-m3_mix_seed0.pkl",
        "answers": "gemma_rag_results_knlp.jsonl"
    },
    "kllm_rag": {
        "pickle": "pipeline_results_kllm_bge-m3_mix_seed0.pkl",
        "answers": "gemma_rag_results_kllm.jsonl"
    }
}

# =========================================================
# 2. Recreated Retrieval Engine
# =========================================================
def load_cluster_data(pickle_path):
    if not os.path.exists(pickle_path):
        print(f"[WARN] Pickle file not found: {pickle_path}")
        return None
    with open(pickle_path, "rb") as f:
        return pickle.load(f)

def retrieve_context(query, cluster_data, top_k_clusters=2):
    """Recreates the exact retrieval string from your generation script."""
    if not cluster_data:
        return ""
        
    summary_embeddings = cluster_data['final_summary_embeddings']
    summaries = cluster_data['final_summaries']                  
    assignments = cluster_data['assignments']                    
    documents = cluster_data['documents']                        

    # Encode query and calculate similarities
    query_embedding = embedder.encode(query)
    similarities = cosine_similarity([query_embedding], summary_embeddings)[0]
    top_cluster_indices = np.argsort(similarities)[::-1][:top_k_clusters]
    
    retrieved_context = ""
    for cluster_idx in top_cluster_indices:
        retrieved_context += f"--- CLUSTER THEME ---\n{summaries[cluster_idx]}\n\n"
        doc_indices_in_cluster = np.where(assignments == cluster_idx)[0]
        
        retrieved_context += "--- SUPPORTING DOCUMENTS ---\n"
        for doc_idx in doc_indices_in_cluster:
            retrieved_context += f"{documents[doc_idx]}\n\n"
            
    return retrieved_context.strip()

# =========================================================
# 3. Evaluation Metrics Engine
# =========================================================
def chunk_text(text: str) -> list:
    """Splits noisy text roughly into sentences/chunks for granular comparison."""
    if not text:
        return []
    chunks = re.split(r'\.\s+|\n+|\s{3,}', text)
    return [c.strip() for c in chunks if len(c.strip()) > 10]

def compute_context_metrics(gold_ctx: str, retrieved_ctx: str) -> tuple:
    gold_chunks = chunk_text(gold_ctx)
    ret_chunks = chunk_text(retrieved_ctx)
    
    if not gold_chunks or not ret_chunks:
        return 0.0, 0.0
        
    # Embed chunks (normalized for fast dot product)
    gold_embs = embedder.encode(gold_chunks, normalize_embeddings=True)
    ret_embs = embedder.encode(ret_chunks, normalize_embeddings=True)
    
    # Calculate similarity matrix between all gold and retrieved chunks
    sim_matrix = np.dot(gold_embs, ret_embs.T)
    
    # Recall: Average of best matches for each gold chunk (Did we find what was needed?)
    recall = float(sim_matrix.max(axis=1).mean())
    # Precision: Average of best matches for each retrieved chunk (How much fluff is there?)
    precision = float(sim_matrix.max(axis=0).mean())
    
    return precision, recall

def compute_answer_similarity(gold_ans: str, model_ans: str) -> float:
    if not gold_ans or not model_ans:
        return 0.0
    embs = embedder.encode([gold_ans, model_ans], normalize_embeddings=True)
    sim = np.dot(embs[0], embs[1])
    return float(sim)

# =========================================================
# 4. Data Loaders
# =========================================================
def load_gold_dataset(path: str) -> list:
    queries = []
    if not os.path.exists(path):
        print(f"[ERROR] Gold dataset {path} not found.")
        return queries
        
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line.strip())
            
            qtext = obj.get("input") or obj.get("question") or obj.get("query")
            true_ans = obj.get("answer") or obj.get("answers") or obj.get("true_answer") or obj.get("reference")
            gold_ctx = obj.get("context") or ""
            
            if isinstance(true_ans, list) and true_ans:
                true_ans = true_ans[-1]
            if isinstance(gold_ctx, list):
                gold_ctx = " ".join(gold_ctx)
                
            queries.append({
                "query": qtext, 
                "true_answer": true_ans,
                "gold_context": gold_ctx
            })
    return queries

def load_generated_answers(path: str) -> dict:
    """Loads generated answers into a dictionary mapping query -> answer."""
    answers_dict = {}
    if not os.path.exists(path):
        print(f"[WARN] Generated answers file {path} not found.")
        return answers_dict
        
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line.strip())
            q = obj.get("query", "")
            ans = obj.get("answer", "")
            if q:
                answers_dict[q] = ans
    return answers_dict

# =========================================================
# 5. Main Execution Loop
# =========================================================
def main():
    print(f"\n[INFO] Loading gold queries from {GOLD_DATASET_FILE}...")
    gold_queries = load_gold_dataset(GOLD_DATASET_FILE)
    if not gold_queries:
        return
    print(f"[INFO] Loaded {len(gold_queries)} queries.")

    all_eval_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "query_file": GOLD_DATASET_FILE,
            "total_queries_evaluated": len(gold_queries)
        },
        "systems": {}
    }

    for sys_name, paths in SYSTEMS_TO_EVALUATE.items():
        print(f"\n" + "="*50)
        print(f"🚀 Evaluating System: {sys_name}")
        print(f"   Pickle: {paths['pickle']}")
        print(f"   Answers: {paths['answers']}")
        print("="*50)
        
        # Load cluster data and generated answers
        cluster_data = load_cluster_data(paths["pickle"])
        if cluster_data is None:
            continue
            
        generated_answers = load_generated_answers(paths["answers"])
        
        ans_sims, precisions, recalls = [], [], []
        detailed_metrics = []
        
        for idx, q_data in enumerate(tqdm(gold_queries, desc=f"Evaluating {sys_name}")):
            query = q_data["query"]
            gold_ans = q_data["true_answer"]
            gold_ctx = q_data["gold_context"]
            
            # Recreate the retrieved context
            retrieved_ctx = retrieve_context(query, cluster_data, top_k_clusters=2)
            
            # Fetch the matching answer generated by the LLM
            mod_ans = generated_answers.get(query, "")
            if not mod_ans:
                # Fallback if query strings have slight whitespace differences
                # Try to map by index if dictionary lookup fails
                print(f"[WARN] Answer for query {idx} not found by exact string match.")
                
            # Compute Metrics
            ans_sim = compute_answer_similarity(gold_ans, mod_ans)
            ctx_prec, ctx_rec = compute_context_metrics(gold_ctx, retrieved_ctx)
            
            ans_sims.append(ans_sim)
            precisions.append(ctx_prec)
            recalls.append(ctx_rec)
            
            detailed_metrics.append({
                "query_index": idx,
                "query": query,
                "metrics": {
                    "answer_similarity": ans_sim,
                    "context_precision": ctx_prec,
                    "context_recall": ctx_rec
                }
            })
            
        # Calculate Aggregates
        avg_ans_sim = float(np.mean(ans_sims)) if ans_sims else 0.0
        avg_prec = float(np.mean(precisions)) if precisions else 0.0
        avg_rec = float(np.mean(recalls)) if recalls else 0.0

        print(f"\n🏆 RESULTS FOR: {sys_name}")
        print(f"  Answer Semantic Similarity: {avg_ans_sim:.4f}")
        print(f"  Context Precision (Fluff):  {avg_prec:.4f}")
        print(f"  Context Recall (Missing):   {avg_rec:.4f}")

        # Store in global JSON structure
        all_eval_results["systems"][sys_name] = {
            "summary": {
                "answer_semantic_similarity": avg_ans_sim,
                "context_precision": avg_prec,
                "context_recall": avg_rec
            },
            "details": detailed_metrics
        }

    # Save Results
    with open(OUTPUT_SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(all_eval_results, f, indent=4, ensure_ascii=False)
        
    print(f"\n✅ All evaluation results successfully saved to: {OUTPUT_SUMMARY_FILE}")

if __name__ == "__main__":
    main()