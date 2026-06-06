import asyncio
import json
import os
import sys
import numpy as np
import yaml
import re
from datetime import datetime

# ── Ensure the project root is on sys.path so 'hirag' is importable ──
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from hirag import HiRAG, QueryParam
import torch
from transformers import AutoTokenizer, AutoModel
from dataclasses import dataclass as _dataclass

# Disable tokenizer parallelism
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOCAL EMBEDDING ENGINE (BGE-M3)
# ─────────────────────────────────────────────────────────────────────────────

@_dataclass
class _EmbeddingFunc:
    embedding_dim: int
    max_token_size: int
    func: object

    async def __call__(self, *args, **kwargs) -> np.ndarray:
        return await self.func(*args, **kwargs)

def _wrap_embedding_func(**kwargs):
    def decorator(func):
        return _EmbeddingFunc(**kwargs, func=func)
    return decorator

_BGE_MODEL = None
_BGE_TOKENIZER = None

def get_bge_embedding():
    global _BGE_MODEL, _BGE_TOKENIZER
    if _BGE_MODEL is None:
        print("[INFO] Loading BGE-M3 for Semantic Evaluation & Retrieval...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _BGE_TOKENIZER = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        _BGE_MODEL = AutoModel.from_pretrained("BAAI/bge-m3").eval().to(device)

    @_wrap_embedding_func(embedding_dim=1024, max_token_size=8192)
    async def bge_embedding(texts: list) -> np.ndarray:
        # --- THE FIX: Batching the inputs to prevent CUDA OOM ---
        batch_size = 16
        all_embs = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Lowered max_length to 1024 since we are embedding sentence/paragraph chunks
            inputs = _BGE_TOKENIZER(
                batch, padding=True, truncation=True,
                max_length=1024, return_tensors="pt"
            )
            inputs = {k: v.to(_BGE_MODEL.device) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = _BGE_MODEL(**inputs)
                emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                all_embs.append(emb)
                
        # Stack all the batches back together
        final_emb = np.vstack(all_embs)
        return final_emb / np.linalg.norm(final_emb, axis=1, keepdims=True)

    return bge_embedding

async def compute_answer_similarity(gold_ans: str, model_ans: str) -> float:
    if not gold_ans or not model_ans:
        return 0.0
    embed_func = get_bge_embedding().func
    embs = await embed_func([gold_ans, model_ans])
    sim = np.dot(embs[0], embs[1])
    return float(sim)

# ─────────────────────────────────────────────────────────────────────────────
# 2. CONTEXT INTERCEPTOR
# ─────────────────────────────────────────────────────────────────────────────

class ContextInterceptor:
    def __init__(self):
        self.captured_context = ""

    async def __call__(self, prompt_or_prompts, system_prompt=None, **kwargs):
        full_prompt = ""
        if system_prompt:
            full_prompt += f"[System]\n{system_prompt}\n"
            
        if isinstance(prompt_or_prompts, list):
            for msg in prompt_or_prompts:
                if isinstance(msg, dict):
                    full_prompt += f"[{msg.get('role', 'user')}]: {msg.get('content', '')}\n"
                else:
                    full_prompt += f"{str(msg)}\n"
        else:
            full_prompt += str(prompt_or_prompts)
            
        self.captured_context = full_prompt
        return "Early exit: Context successfully intercepted."

# ─────────────────────────────────────────────────────────────────────────────
# 3. EVALUATION METRICS ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def chunk_text(text: str) -> list:
    """Splits noisy text roughly into sentences/chunks for granular comparison."""
    if not text:
        return []
    chunks = re.split(r'\.\s+|\n+|\s{3,}', text)
    return [c.strip() for c in chunks if len(c.strip()) > 10]

async def compute_context_metrics(gold_ctx: str, retrieved_ctx: str) -> tuple:
    gold_chunks = chunk_text(gold_ctx)
    ret_chunks = chunk_text(retrieved_ctx)
    
    if not gold_chunks or not ret_chunks:
        return 0.0, 0.0
        
    embed_func = get_bge_embedding().func
    gold_embs = await embed_func(gold_chunks)
    ret_embs = await embed_func(ret_chunks)
    
    sim_matrix = np.dot(gold_embs, ret_embs.T)
    
    # Recall: Average of best matches for each gold chunk
    recall = float(sim_matrix.max(axis=1).mean())
    # Precision: Average of best matches for each retrieved chunk
    precision = float(sim_matrix.max(axis=0).mean())
    
    return precision, recall

# ─────────────────────────────────────────────────────────────────────────────
# 4. CONFIG AND DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = None) -> dict:
    if path is None:
        path = os.path.join(_SCRIPT_DIR, "eval_config.yaml")
    if os.path.exists(path):
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}

def load_queries_from_jsonl(path: str, max_q: int = None) -> list:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            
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
            if max_q and len(queries) >= max_q:
                break
    return queries

def load_answers_from_result(file_path: str) -> list:
    answers = []
    if not os.path.exists(file_path):
        return answers
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            obj = json.loads(line)
            ans = obj.get("answer") or obj.get("result") or ""
            answers.append(ans)
    return answers

# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

async def async_main():
    cfg = load_config()
    odir = cfg.get("output_dir", "./eval_local_out")
    max_q = cfg.get("max_queries", 100)
    query_mode = cfg.get("hirag_mode", "hi")
    
    # Ensure output directory exists
    os.makedirs(odir, exist_ok=True)
    
    q_file = cfg.get("query_file", "mix.jsonl")
    queries = load_queries_from_jsonl(q_file, max_q=max_q)
    print(f"[INFO] Loaded {len(queries)} queries from {q_file}.")

    working_dirs = cfg.get("working_dirs", [])
    if not working_dirs:
        print("❌ Error: No 'working_dirs' found in eval_config.yaml.")
        return

    # Dictionary to store all aggregated results
    all_eval_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "query_file": q_file,
            "max_queries": max_q,
            "total_queries_evaluated": len(queries)
        },
        "systems": {}
    }

    for idx, entry in enumerate(working_dirs):
        wd = entry.get("path", "") if isinstance(entry, dict) else entry
        name = entry.get("name", f"graph_{idx}") if isinstance(entry, dict) else f"graph_{idx}"
        
        print(f"\n" + "="*50)
        print(f"🚀 Evaluating System: {name}")
        print(f"   Graph Path: {wd}")
        print("="*50)
        
        ans_file = os.path.join(odir, f"{name}_result.jsonl")
        model_answers = load_answers_from_result(ans_file)
        if not model_answers:
            print(f"[WARN] No pre-computed answers found in {ans_file}. Skipping Answer Similarity.")
            
        spy = ContextInterceptor()
        grag = HiRAG(
            working_dir=wd,
            enable_hierachical_mode=True,
            embedding_func=get_bge_embedding(),
            best_model_func=spy,
            cheap_model_func=spy
        )
        
        ans_sims, precisions, recalls = [], [], []
        detailed_metrics = []
        
        for k, q in enumerate(queries):
            gold_ans = q["true_answer"]
            gold_ctx = q["gold_context"]
            mod_ans = model_answers[k] if k < len(model_answers) else ""
            
            spy.captured_context = ""
            try:
                param = QueryParam(mode=query_mode)
                await grag.aquery(query=q["query"], param=param)
            except Exception:
                pass 
                
            retrieved_ctx = spy.captured_context
            
            ans_sim = await compute_answer_similarity(gold_ans, mod_ans)
            ctx_prec, ctx_rec = await compute_context_metrics(gold_ctx, retrieved_ctx)
            
            ans_sims.append(ans_sim)
            precisions.append(ctx_prec)
            recalls.append(ctx_rec)
            
            # Save detail per query
            detailed_metrics.append({
                "query_index": k,
                "query": q["query"],
                "metrics": {
                    "answer_similarity": ans_sim,
                    "context_precision": ctx_prec,
                    "context_recall": ctx_rec
                }
            })
            
            if (k + 1) % 10 == 0 or (k + 1) == len(queries):
                print(f"  Processed {k + 1}/{len(queries)}...")
                
        # Calculate averages for this system
        avg_ans_sim = float(np.mean(ans_sims)) if ans_sims else 0.0
        avg_prec = float(np.mean(precisions)) if precisions else 0.0
        avg_rec = float(np.mean(recalls)) if recalls else 0.0

        print(f"\n🏆 RESULTS FOR: {name}")
        if model_answers:
            print(f"  Answer Semantic Similarity: {avg_ans_sim:.4f}")
        print(f"  Context Precision (Fluff):  {avg_prec:.4f}")
        print(f"  Context Recall (Missing):   {avg_rec:.4f}")

        # Store in global results dict
        all_eval_results["systems"][name] = {
            "summary": {
                "answer_semantic_similarity": avg_ans_sim,
                "context_precision": avg_prec,
                "context_recall": avg_rec
            },
            "details": detailed_metrics
        }

    # Save all results to a JSON file
    summary_file_path = os.path.join(odir, "evaluation_summary.json")
    with open(summary_file_path, "w", encoding="utf-8") as f:
        json.dump(all_eval_results, f, indent=4, ensure_ascii=False)
        
    print(f"\n✅ All evaluation results successfully saved to: {summary_file_path}")

if __name__ == "__main__":
    asyncio.run(async_main())