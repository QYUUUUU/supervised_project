"""
eval_local.py — GraphRAG evaluation script
  • All LLM judge calls use a local HuggingFace model (no OpenAI key needed)
  • All configuration lives in eval_config.yaml (no CLI args required)
  • Full checkpointing: any Ctrl-C / crash is safe; re-run to resume
"""

import json
import os
import re
import sys
import time
import yaml
from collections import Counter
from typing import List, Dict, Optional

# Disable HuggingFace's internal Rust tokenizer threading to prevent silent deadlocks
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Defensive import for Jupyter environments
import nest_asyncio
nest_asyncio.apply()

# ── Ensure the project root (parent of this script's directory) is on
#    sys.path so that `hirag` and other project packages are importable
#    regardless of which directory the user invokes the script from.
_SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))   # …/HiRAG/eval
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)                # …/HiRAG
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tiktoken

# ── HuggingFace local model ────────────────────────────────────────────────
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ── Optional HiRAG ────────────────────────────────────────────────────────
try:
    from hirag import HiRAG, QueryParam
    print(f"[INFO] HiRAG imported from {_PROJECT_ROOT}")
except Exception as _e:
    HiRAG = None
    QueryParam = None
    print(f"[WARN] HiRAG import failed ({_e}). Inference will not be available.")

# ── Async LLM wrapper (Qwen via HuggingFace, used as HiRAG's model_func) ──
import asyncio as _asyncio

_QWEN_MODEL      = None
_QWEN_TOKENIZER  = None

def _load_qwen_model(model_name: str):
    global _QWEN_MODEL, _QWEN_TOKENIZER
    if _QWEN_MODEL is not None:
        return
    print(f"[INFO] Loading Qwen model '{model_name}' for HiRAG synthesis …")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _QWEN_TOKENIZER = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _QWEN_MODEL = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16, # UPGRADE: Optimized for A40 / Gemma
        device_map="auto" if _device == "cuda" else None,
        trust_remote_code=True,
        attn_implementation="eager", 
    )
    if _device == "cpu":
        _QWEN_MODEL = _QWEN_MODEL.to(_device)
    _QWEN_MODEL.eval()
    print(f"[INFO] Qwen model loaded on {_device}.")

def make_qwen_model_func(model_name: str, max_new_tokens: int = 1024):
    """
    Returns an async function matching HiRAG's expected signature exactly.
    """
    _load_qwen_model(model_name)

    def _generate_batch_sync(full_prompts: list, tok_budget: int) -> list:
        _QWEN_TOKENIZER.padding_side = "left"
        if _QWEN_TOKENIZER.pad_token is None:
            _QWEN_TOKENIZER.pad_token = _QWEN_TOKENIZER.eos_token

        inputs = _QWEN_TOKENIZER(
            full_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(_QWEN_MODEL.device)

        input_length = inputs.input_ids.shape[1]

        eos_tokens = [_QWEN_TOKENIZER.eos_token_id]
        for special in ["<|im_end|>", "<end_of_turn>", "<eos>"]:
            if special in _QWEN_TOKENIZER.vocab:
                eos_tokens.append(_QWEN_TOKENIZER.convert_tokens_to_ids(special))
        eos_tokens = list(set(t for t in eos_tokens if t is not None))

        try:
            with torch.no_grad():
                outputs = _QWEN_MODEL.generate(
                    **inputs,
                    max_new_tokens=tok_budget,
                    do_sample=False,
                    repetition_penalty=1.1,
                    eos_token_id=eos_tokens,
                    pad_token_id=_QWEN_TOKENIZER.eos_token_id,
                )
        except Exception as e:
            import logging as _log
            print(f"\n[CRITICAL QWEN GENERATE ERROR]: {e}\n") 
            _log.error(f"[Qwen generate error] {e}")
            del inputs
            torch.cuda.empty_cache()
            return [""] * len(full_prompts)

        results = []
        for output in outputs:
            new_ids = output[input_length:]
            results.append(
                _QWEN_TOKENIZER.decode(new_ids, skip_special_tokens=True).strip()
            )

        del inputs, outputs
        torch.cuda.empty_cache()
        return results

    async def qwen_model_func(
        prompt_or_prompts,
        system_prompt=None,
        history_messages=None,
        **kwargs,
    ):
        kwargs.pop("hashing_kv", None)

        is_batch = isinstance(prompt_or_prompts, list)
        prompts = prompt_or_prompts if is_batch else [prompt_or_prompts]
        force_start = kwargs.get("force_start", "")
        tok_budget = kwargs.get("max_tokens", max_new_tokens)

        full_prompts = []
        for p in prompts:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            for m in (history_messages or []):
                messages.append(m)
            messages.append({"role": "user", "content": p})

            if hasattr(_QWEN_TOKENIZER, "apply_chat_template"):
                text = _QWEN_TOKENIZER.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                sep = "\n"
                text = sep.join(f"{m['role']}: {m['content']}" for m in messages) + sep + "assistant:"
            full_prompts.append(text + force_start)

        # Run directly on the main event loop to serialize GPU access safely
        raw_results = _generate_batch_sync(full_prompts, tok_budget)

        results = [force_start + r for r in raw_results]
        return results if is_batch else results[0]

    return qwen_model_func

_bpe = tiktoken.get_encoding("cl100k_base")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "query_file": "mix.jsonl",
    "output_dir": "./eval_local_out",
    "max_queries": 100,
    "judge_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "judge_max_new_tokens": 1024,
    "run_hirag": False,
    "hirag_mode": "hi",
    "hirag_top_k": 5,
    "gt_judge_system": "",
    "working_dirs": [],
    "result_files": [],
    "force_reset_checkpoint": False,
}

def load_config(path: str = None) -> dict:
    if path is None:
        path = os.path.join(_SCRIPT_DIR, "eval_config.yaml")
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        with open(path, "r") as f:
            user = yaml.safe_load(f) or {}
        cfg.update(user)
    else:
        with open(path, "w") as f:
            yaml.dump(DEFAULT_CONFIG, f, default_flow_style=False, sort_keys=False)
        print(f"[INFO] No {path} found — wrote a template. Edit it and re-run.")
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINTING
# ─────────────────────────────────────────────────────────────────────────────

class Checkpoint:
    def __init__(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        self._path = os.path.join(output_dir, ".checkpoint.json")
        self._data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self._path):
            try:
                with open(self._path, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"hirag_answers": {}, "judge_pairs": {}, "judge_gt": {}}

    def _save(self):
        tmp = self._path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._data, f)
        os.replace(tmp, self._path)

    def get_hirag_answers(self, name: str) -> Optional[List[str]]:
        return self._data["hirag_answers"].get(name)

    def save_hirag_answer(self, name: str, idx: int, answer: str):
        bucket = self._data["hirag_answers"].setdefault(name, {})
        bucket[str(idx)] = answer
        self._save()

    def hirag_answers_as_list(self, name: str, total: int) -> List[str]:
        bucket = self._data["hirag_answers"].get(name, {})
        return [bucket.get(str(i), "") for i in range(total)]

    def hirag_done_indices(self, name: str) -> set:
        return set(int(k) for k in self._data["hirag_answers"].get(name, {}).keys())

    def pair_key(self, name_i: str, name_j: str) -> str:
        return f"{name_i}_vs_{name_j}"

    def get_pair_result(self, name_i: str, name_j: str, idx: int) -> Optional[dict]:
        key = self.pair_key(name_i, name_j)
        return self._data["judge_pairs"].get(key, {}).get(str(idx))

    def save_pair_result(self, name_i: str, name_j: str, idx: int, result: dict):
        key = self.pair_key(name_i, name_j)
        self._data["judge_pairs"].setdefault(key, {})[str(idx)] = result
        self._save()

    def pair_done_indices(self, name_i: str, name_j: str) -> set:
        key = self.pair_key(name_i, name_j)
        return set(int(k) for k in self._data["judge_pairs"].get(key, {}).keys())

    def get_gt_result(self, name: str, idx: int) -> Optional[dict]:
        return self._data["judge_gt"].get(name, {}).get(str(idx))

    def save_gt_result(self, name: str, idx: int, result: dict):
        self._data["judge_gt"].setdefault(name, {})[str(idx)] = result
        self._save()

    def gt_done_indices(self, name: str) -> set:
        return set(int(k) for k in self._data["judge_gt"].get(name, {}).keys())


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL MODEL WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

class LocalJudge:
    def __init__(self, model_name: str, max_new_tokens: int = 1024):
        print(f"[INFO] Loading local model '{model_name}' …")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16, # UPGRADE: Optimized for A40 / Gemma
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
            attn_implementation="eager", 
        )
        if device == "cpu":
            self.model = self.model.to(device)
        self.model.eval()
        print(f"[INFO] Model loaded on {device}.")

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"

        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_ids = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_queries_from_jsonl(path: str, max_q: Optional[int] = None) -> List[Dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qtext = obj.get("input") or obj.get("question") or obj.get("query")
            true  = obj.get("answer") or obj.get("answers") or obj.get("true_answer") or obj.get("reference")
            if isinstance(true, list) and true:
                true = true[-1]
            queries.append({"query": qtext, "true_answer": true})
            if max_q and len(queries) >= max_q:
                break
    return queries

def load_answers_from_result(file_path: str) -> List[str]:
    answers = []
    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [
                d.get("answer") or d.get("result") or d.get("text") or ""
                for d in data
            ]
    except Exception:
        pass
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        ans = obj.get("answer") or obj.get("result") or obj.get("text") or obj.get("A")
        if ans is None and isinstance(obj, dict) and len(obj) == 1:
            ans = list(obj.values())[0]
        answers.append(ans if ans is not None else "")
    return answers


# ─────────────────────────────────────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────────────────────────────────────

def _clean(s: str) -> str:
    s = (s or "").strip().lower()
    s = " ".join(s.split())
    s = re.sub(r"[^\w\s]", "", s)
    return s

def compute_em(pred: str, true: str) -> float:
    p, t = _clean(pred), _clean(true)
    return 1.0 if p == t and p != "" else 0.0

def compute_f1(pred: str, true: str) -> float:
    p, t = _clean(pred), _clean(true)
    pt = _bpe.encode(p) if p else []
    tt = _bpe.encode(t) if t else []
    if not pt or not tt:
        return 0.0
    common = Counter(pt) & Counter(tt)
    overlap = sum(common.values())
    prec = overlap / len(pt)
    rec  = overlap / len(tt)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def score_against_ground(queries: List[Dict], answers: List[str]):
    ems, f1s = [], []
    for i, q in enumerate(queries):
        true = q.get("true_answer") or ""
        pred = answers[i] if i < len(answers) else ""
        ems.append(compute_em(pred, true))
        f1s.append(compute_f1(pred, true))
    em = float(sum(ems) / len(ems)) if ems else 0.0
    f1 = float(sum(f1s) / len(f1s)) if f1s else 0.0
    return em, f1


# ─────────────────────────────────────────────────────────────────────────────
# JSON EXTRACTION (robust)
# ─────────────────────────────────────────────────────────────────────────────

def extract_json(text: str) -> dict:
    # NEW: Strip Gemma reasoning blocks before parsing
    text = re.sub(r"<\|channel\|>thought.*?<channel\|>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|think\|>.*?</\|think\|>", "", text, flags=re.DOTALL)

    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        inner = "\n".join(text.strip().splitlines()[1:-1])
        return json.loads(inner)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {"raw_response": text, "error": "json_parse_failed"}

# ─────────────────────────────────────────────────────────────────────────────
# JUDGE: PAIRWISE
# ─────────────────────────────────────────────────────────────────────────────

PAIRWISE_SYSTEM = (
    "---Role---\n"
    "You are an expert tasked with evaluating two answers to the same question "
    "based on three criteria: Comprehensiveness, Diversity, and Empowerment."
)

PAIRWISE_TEMPLATE = """You will evaluate two answers to the same question based on three criteria:
- Comprehensiveness: How much detail does the answer provide?
- Diversity: How varied and rich are the perspectives offered?
- Empowerment: How well does the answer help the reader make informed judgments?

For each criterion choose the better answer (Answer 1 or Answer 2) and explain why.
Then pick an overall winner.

Question:
{question}

Answer 1:
{a1}

Answer 2:
{a2}

Output ONLY valid JSON in the following format (no prose outside the JSON):
{{
    "Comprehensiveness": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Diversity":         {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Empowerment":       {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Overall Winner":    {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}}
}}"""

def pairwise_judge(
    queries: List[Dict],
    systems: Dict[str, List[str]],
    judge: LocalJudge,
    ckpt: Checkpoint,
    output_dir: str,
    max_q: Optional[int] = None,
):
    os.makedirs(output_dir, exist_ok=True)
    names = list(systems.keys())
    n = len(names)
    aggregate = {
        name: {"Comprehensiveness": 0, "Diversity": 0, "Empowerment": 0, "Overall": 0}
        for name in names
    }

    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    for (i, j) in pairs:
        name_i, name_j = names[i], names[j]
        ans_i, ans_j   = systems[name_i], systems[name_j]
        done           = ckpt.pair_done_indices(name_i, name_j)
        out_path       = os.path.join(output_dir, f"judge_{name_i}_vs_{name_j}.jsonl")
        limit          = min(len(queries), max_q) if max_q else len(queries)

        if os.path.exists(out_path):
            _reload_pair_aggregate(out_path, name_i, name_j, aggregate)

        with open(out_path, "a", encoding="utf-8") as writer:
            for k in range(limit):
                if k in done:
                    continue 

                qtext = queries[k]["query"]
                a1    = ans_i[k] if k < len(ans_i) else ""
                a2    = ans_j[k] if k < len(ans_j) else ""

                prompt = PAIRWISE_TEMPLATE.format(question=qtext, a1=a1, a2=a2)
                try:
                    raw      = judge(PAIRWISE_SYSTEM, prompt)
                    eval_json = extract_json(raw)
                except Exception as e:
                    eval_json = {"error": str(e)}

                record = {"query": qtext, "query_idx": k, "evaluation": eval_json}
                writer.write(json.dumps(record) + "\n")
                writer.flush()

                ckpt.save_pair_result(name_i, name_j, k, eval_json)
                _update_pair_aggregate(eval_json, name_i, name_j, aggregate)

                print(f"  [{name_i} vs {name_j}] query {k+1}/{limit} done.")

        print(f"[INFO] Pair results written to {out_path}")

    print("\n=== Aggregate wins per system (pairwise) ===")
    for name, stats in aggregate.items():
        print(f"  {name}: {stats}")

def _update_pair_aggregate(eval_json, name_i, name_j, aggregate):
    try:
        for key in ["Comprehensiveness", "Diversity", "Empowerment"]:
            winner = eval_json.get(key, {}).get("Winner", "")
            if "1" in winner:
                aggregate[name_i][key] += 1
            elif "2" in winner:
                aggregate[name_j][key] += 1
        overall = eval_json.get("Overall Winner", {}).get("Winner", "")
        if "1" in overall:
            aggregate[name_i]["Overall"] += 1
        elif "2" in overall:
            aggregate[name_j]["Overall"] += 1
    except Exception:
        pass

def _reload_pair_aggregate(out_path, name_i, name_j, aggregate):
    try:
        with open(out_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                _update_pair_aggregate(obj.get("evaluation", {}), name_i, name_j, aggregate)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# JUDGE: SYSTEM VS GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────

GT_SYSTEM = (
    "---Role---\n"
    "You are an expert tasked with evaluating an answer against the ground truth "
    "based on three criteria: Comprehensiveness, Diversity, and Empowerment."
)

GT_TEMPLATE = """Evaluate the model answer (Answer 1) against the ground-truth (Answer 2).

Criteria:
- Comprehensiveness: coverage of all aspects
- Diversity: variety of perspectives
- Empowerment: helps the reader form informed judgments

Question:
{question}

Answer 1 (model):
{a1}

Answer 2 (ground truth):
{a2}

Output ONLY valid JSON:
{{
    "Comprehensiveness": {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Diversity":         {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Empowerment":       {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}},
    "Overall Winner":    {{"Winner": "Answer 1 or Answer 2", "Explanation": "..."}}
}}"""

def judge_system_vs_ground(
    queries: List[Dict],
    system_name: str,
    system_answers: List[str],
    judge: LocalJudge,
    ckpt: Checkpoint,
    output_path: str,
    max_q: Optional[int] = None,
):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    done  = ckpt.gt_done_indices(system_name)
    limit = min(len(queries), max_q) if max_q else len(queries)

    with open(output_path, "a", encoding="utf-8") as writer:
        for k in range(limit):
            if k in done:
                continue

            qtext = queries[k]["query"]
            a1    = system_answers[k] if k < len(system_answers) else ""
            a2    = queries[k].get("true_answer") or ""

            prompt = GT_TEMPLATE.format(question=qtext, a1=a1, a2=a2)
            try:
                raw       = judge(GT_SYSTEM, prompt)
                eval_json = extract_json(raw)
            except Exception as e:
                eval_json = {"error": str(e)}

            record = {"query": qtext, "query_idx": k, "evaluation": eval_json}
            writer.write(json.dumps(record) + "\n")
            writer.flush()

            ckpt.save_gt_result(system_name, k, eval_json)
            print(f"  [GT judge / {system_name}] query {k+1}/{limit} done.")

    print(f"[INFO] GT-judge results written to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# BGE-M3 EMBEDDING
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
from dataclasses import dataclass as _dataclass

@_dataclass
class _EmbeddingFunc:
    embedding_dim: int
    max_token_size: int
    func: object

    async def __call__(self, *args, **kwargs) -> np.ndarray:
        return await self.func(*args, **kwargs)

def _wrap_embedding_func(**kwargs):
    def decorator(func) -> _EmbeddingFunc:
        return _EmbeddingFunc(**kwargs, func=func)
    return decorator

def _make_bge_embedding():
    from transformers import AutoTokenizer, AutoModel

    BGE_MODEL_NAME = "BAAI/bge-m3"
    print(f"[INFO] Loading BGE-M3 embedding model ({BGE_MODEL_NAME}) …")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _bge_tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL_NAME)
    _bge_model = AutoModel.from_pretrained(BGE_MODEL_NAME).eval().to(device)
    print(f"[INFO] BGE-M3 loaded on {device}.")

    @_wrap_embedding_func(embedding_dim=1024, max_token_size=8192)
    async def bge_embedding(texts: list) -> np.ndarray:
        # Run directly on the main event loop.
        inputs = _bge_tokenizer(
            texts, padding=True, truncation=True,
            max_length=8192, return_tensors="pt"
        )
        inputs = {k: v.to(_bge_model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = _bge_model(**inputs)
            emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)

    return bge_embedding

_BGE_EMBEDDING_FUNC = None

def get_bge_embedding():
    global _BGE_EMBEDDING_FUNC
    if _BGE_EMBEDDING_FUNC is None:
        _BGE_EMBEDDING_FUNC = _make_bge_embedding()
    return _BGE_EMBEDDING_FUNC


# ─────────────────────────────────────────────────────────────────────────────
# HIRAG INFERENCE
# ─────────────────────────────────────────────────────────────────────────────

def run_hirag(
    working_dir: str,
    name: str,
    queries: List[Dict],
    mode: str,
    top_k: int,
    ckpt: Checkpoint,
    output_dir: str,
    judge_model_name: str,
    judge_max_new_tokens: int,
) -> List[str]:
    if HiRAG is None:
        raise RuntimeError("HiRAG import failed; ensure it is in PYTHONPATH.")

    embedding_func = get_bge_embedding()
    model_func = make_qwen_model_func(judge_model_name, judge_max_new_tokens)
    grag = HiRAG(
        working_dir=working_dir,
        enable_hierachical_mode=True,
        embedding_func=embedding_func,
        best_model_func=model_func,
        cheap_model_func=model_func,
    )
    done = ckpt.hirag_done_indices(name)

    out_file = os.path.join(output_dir, f"{name}_result.jsonl")
    with open(out_file, "a", encoding="utf-8") as wf:
        for idx, q in enumerate(queries):
            if idx in done:
                continue
            try:
                answer = grag.query(
                    query=q["query"],
                    param=QueryParam(mode=mode, top_k=top_k),
                )
            except Exception as e:
                answer = f"[ERROR: {e}]"

            wf.write(json.dumps({"query": q["query"], "answer": answer}) + "\n")
            wf.flush()
            ckpt.save_hirag_answer(name, idx, answer)
            print(f"  [HiRAG / {name}] query {idx+1}/{len(queries)} done.")

    answers = ckpt.hirag_answers_as_list(name, len(queries))
    print(f"[INFO] HiRAG answers for '{name}' saved to {out_file}")
    return answers


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cfg  = load_config()
    odir = cfg["output_dir"]
    os.makedirs(odir, exist_ok=True)

    if cfg.get("force_reset_checkpoint", False):
        ckpt_path = os.path.join(odir, ".checkpoint.json")
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            print("[INFO] Checkpoint deleted for a fresh start.")

    ckpt    = Checkpoint(odir)
    queries = load_queries_from_jsonl(cfg["query_file"], max_q=cfg["max_queries"])
    print(f"[INFO] Loaded {len(queries)} queries from {cfg['query_file']}")

    systems: Dict[str, List[str]] = {}

    if cfg.get("run_hirag"):
        for idx, entry in enumerate(cfg.get("working_dirs", [])):
            if isinstance(entry, str):
                wd, name = entry, f"graph_{idx}"
            else:
                wd   = entry.get("path", "")
                name = entry.get("name", f"graph_{idx}")

            print(f"\n[INFO] Running HiRAG for '{name}' (working_dir={wd}) …")
            answers = run_hirag(
                working_dir=wd,
                name=name,
                queries=queries,
                mode=cfg["hirag_mode"],
                top_k=cfg["hirag_top_k"],
                ckpt=ckpt,
                output_dir=odir,
                judge_model_name=cfg["judge_model"],
                judge_max_new_tokens=cfg["judge_max_new_tokens"],
            )
            systems[name] = answers

    elif cfg.get("working_dirs"):
        for idx, entry in enumerate(cfg["working_dirs"]):
            if isinstance(entry, str):
                name = f"graph_{idx}"
            else:
                name = entry.get("name", f"graph_{idx}")

            candidate = os.path.join(odir, f"{name}_result.jsonl")
            if os.path.exists(candidate):
                answers = load_answers_from_result(candidate)
                systems[name] = answers
                print(f"[INFO] Loaded pre-computed answers for '{name}' from {candidate}")
            else:
                print(f"[WARN] No result file found for '{name}' at {candidate}; skipping.")

    for entry in cfg.get("result_files", []):
        if isinstance(entry, str):
            path, name = entry, os.path.splitext(os.path.basename(entry))[0]
        else:
            path = entry.get("path", "")
            name = entry.get("name", os.path.splitext(os.path.basename(path))[0])
        if os.path.exists(path):
            systems[name] = load_answers_from_result(path)
            print(f"[INFO] Loaded '{name}' from {path}")
        else:
            print(f"[WARN] Result file not found: {path}")

    if not systems:
        print("[WARN] No systems loaded. Check your eval_config.yaml.")
        return

    print("\n=== EM / F1 against ground truth ===")
    for name, ans in systems.items():
        em, f1 = score_against_ground(queries, ans)
        print(f"  {name}: EM={em:.4f}  F1={f1:.4f}")

    needs_judge = len(systems) >= 2 or bool(cfg.get("gt_judge_system"))
    judge = LocalJudge(cfg["judge_model"], cfg["judge_max_new_tokens"]) if needs_judge else None

    gt_name = cfg.get("gt_judge_system", "")
    if gt_name and gt_name in systems:
        print(f"\n[INFO] Running GT judge for '{gt_name}' …")
        out_file = os.path.join(odir, f"judge_{gt_name}_vs_ground.jsonl")
        judge_system_vs_ground(
            queries       = queries,
            system_name   = gt_name,
            system_answers= systems[gt_name],
            judge         = judge,
            ckpt          = ckpt,
            output_path   = out_file,
            max_q         = cfg["max_queries"],
        )
    elif gt_name:
        print(f"[WARN] gt_judge_system='{gt_name}' not found in loaded systems.")

    if len(systems) >= 2:
        print("\n[INFO] Running pairwise judge …")
        pairwise_judge(
            queries    = queries,
            systems    = systems,
            judge      = judge,
            ckpt       = ckpt,
            output_dir = odir,
            max_q      = cfg["max_queries"],
        )
    else:
        print("[INFO] Only one system loaded — skipping pairwise judge.")

    print("\n[INFO] Evaluation complete.")


if __name__ == "__main__":
    main()