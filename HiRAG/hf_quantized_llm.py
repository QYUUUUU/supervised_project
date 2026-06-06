import os
# [CRITICAL FIX 1]: This MUST be at the absolute top before transformers is imported!
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Set OpenAI API key as environment variable before any OpenAI/HiRAG import
os.environ["OPENAI_API_KEY"] = ""  # <-- Replace with your actual key

os.environ["HF_TOKEN"] =""



import sys
import logging

LOG_FILE = "run.log"

# Redirect print() to file (line-buffered = updates immediately)
log_file = open(LOG_FILE, "a", buffering=1)
sys.stdout = log_file
sys.stderr = log_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True  # This is the magic bullet
)


import json
import asyncio
import logging
import threading
import numpy as np
import yaml
import psutil
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel

from hirag import HiRAG, QueryParam
from openai import AsyncOpenAI, OpenAI
from dataclasses import dataclass
from hirag.base import BaseKVStorage
from hirag._utils import compute_args_hash
from hirag._storage import Neo4jStorage, NetworkXStorage

# --- Resource logging ---
def log_resource_usage():
    cpu = psutil.cpu_percent(interval=1)
    mem = psutil.virtual_memory()
    logging.info(f"[RESOURCE] CPU usage: {cpu}% | RAM: {mem.percent}% ({mem.used // (1024**2)}MB/{mem.total // (1024**2)}MB)")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_mem = torch.cuda.memory_allocated(i) // (1024**2)
            gpu_mem_total = torch.cuda.get_device_properties(i).total_memory // (1024**2)
            logging.info(f"[RESOURCE] GPU {i}: {gpu_name} | Mem: {gpu_mem}MB/{gpu_mem_total}MB")
    else:
        logging.info("[RESOURCE] No CUDA GPU detected.")

# Log at script start
logging.basicConfig(level=logging.INFO)
logging.info("[HiRAG] Starting hf_quantized_llm.py")
log_resource_usage()

# Load configuration from YAML file
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

# Download a very small quantized model from Hugging Face
MODEL_NAME = "google/gemma-4-E4B-it"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16, # Gemma 4 optimization
).to("cuda")


def build_prompt(prompt, system_prompt=None, history_messages=None):
    history = history_messages or []
    full_prompt = ""
    if system_prompt:
        full_prompt += system_prompt + "\n"
    for msg in history:
        full_prompt += f"{msg['role']}: {msg['content']}\n"
    full_prompt += f"user: {prompt}\nassistant:"
    return full_prompt

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, TextStreamer

# --- NEW: Custom Streamer for Batching ---
class BatchTargetStreamer(TextStreamer):
    """Safely streams a specific sequence in a batch to avoid ValueError."""
    def __init__(self, tokenizer, target_index=1, **kwargs):
        super().__init__(tokenizer, **kwargs)
        self.target_index = target_index # 0 for the first document, 1 for the second

    def put(self, value):
        if len(value.shape) > 1 and value.shape[0] > 1:
            # Safely slice out only the target index
            value = value[self.target_index : self.target_index + 1] 
        super().put(value)

import asyncio
import threading
import time
import torch
import logging

# 1. Async lock: Queues incoming tasks so they don't trigger simultaneous timeout timers
_llm_async_lock = asyncio.Lock()

# 2. Hard thread lock: Ensures exclusive physical GPU access
_gpu_thread_lock = threading.Lock()

# 3. Queue Counter: Gives you visual feedback so the pipeline doesn't look frozen
_queue_count = 0

def _safe_generate(generate_kwargs):
    """
    Executes generation inside a strict thread lock.
    """
    with _gpu_thread_lock:
        return model.generate(**generate_kwargs)

async def hf_quantized_func(prompt_or_prompts, system_prompt=None, history_messages=None, **kwargs):
    global _llm_async_lock, _queue_count
    if _llm_async_lock is None:
        _llm_async_lock = asyncio.Lock()

    is_batch = isinstance(prompt_or_prompts, list)
    prompts = prompt_or_prompts if is_batch else [prompt_or_prompts]
    
    force_start = kwargs.get("force_start", "")
    
    full_prompts = []
    for p in prompts:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": p})

        full_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        full_prompts.append(full_prompt + force_start)
        
    requested_max_tokens = kwargs.get("max_tokens", 4096)

    # --- VISIBILITY FIX: Update the queue counter as soon as a task arrives ---
    _queue_count += 1
    logging.info(f"[HiRAG Queue] Task arrived. Queue depth is now: {_queue_count}. Prompt length: {len(full_prompts[0])} chars.")

    # --- THE FIX: The Ultimate GPU Queue ---
    async with _llm_async_lock:
        
        # Task has made it to the front of the line
        _queue_count -= 1
        logging.info(f"[HiRAG Queue] Task acquired GPU lock! Remaining in line: {_queue_count}.")
        
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        inputs = tokenizer(
            full_prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=4096
        ).to(model.device)
        
        input_length = inputs.input_ids.shape[1]

        eos_tokens = [tokenizer.eos_token_id]
        for t in ["<end_of_turn>", "<eos>"]:
            if t in tokenizer.vocab:
                eos_tokens.append(tokenizer.convert_tokens_to_ids(t))

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=requested_max_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            eos_token_id=eos_tokens,
            pad_token_id=tokenizer.eos_token_id,
            tokenizer=tokenizer,
            stop_strings=["<|COMPLETE|>"]
        )
        
        start_time = time.perf_counter()
        logging.info("[LLM] generate() start")
        
        try:
            outputs = await asyncio.to_thread(_safe_generate, generate_kwargs)
        except Exception as e:
            logging.error(f"[ERROR] Generation failed: {str(e)}")
            del inputs
            torch.cuda.empty_cache()
            return [""] * len(prompts) if is_batch else ""
            
        end_time = time.perf_counter()
        logging.info("[LLM] generate() end")

        results = []
        for i, output in enumerate(outputs):
            new_tokens = output[input_length:]
            response_text = force_start + tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            results.append(response_text)
            # --- DEBUG LOGGING: Log only the first item of the batch to avoid log spam ---
            if i == 0 or i == 1:
                logging.info("--- DEBUG: PROMPT EXAMPLE ---")
                logging.info(prompts[i])
                logging.info("--- DEBUG: ANSWER EXAMPLE ---")
                logging.info(response_text)
                logging.info("-----------------------------")

        gen_len = outputs.shape[1] - input_length
        tps = (gen_len * len(prompts)) / (end_time - start_time)
        logging.info(f"[HiRAG] Batch size {len(prompts)} generated {gen_len} tokens/seq ({tps:.2f} total tok/s)")

        del inputs
        del outputs
        torch.cuda.empty_cache()

    return results if is_batch else results[0]
    
# Extract configurations
OPENAI_EMBEDDING_MODEL = config['openai']['embedding_model']
OPENAI_MODEL = config['openai']['model']
OPENAI_API_KEY = config['openai']['api_key']
OPENAI_URL = config['openai']['base_url']
GLM_API_KEY = config['glm']['api_key']
GLM_MODEL = config['glm']['model']
GLM_URL = config['glm']['base_url']

@dataclass
class EmbeddingFunc:
    embedding_dim: int
    max_token_size: int
    func: callable

    async def __call__(self, *args, **kwargs) -> np.ndarray:
        return await self.func(*args, **kwargs)

def wrap_embedding_func_with_attrs(**kwargs):
    def final_decro(func) -> EmbeddingFunc:
        new_func = EmbeddingFunc(**kwargs, func=func)
        return new_func
    return final_decro

# BGE-M3 supports dense, sparse, and multi-vector embeddings, 100+ languages, and 8192 context length.
BGE_EMBEDDING_MODEL = "BAAI/bge-m3"
bge_tokenizer = AutoTokenizer.from_pretrained(BGE_EMBEDDING_MODEL)
bge_model = AutoModel.from_pretrained(BGE_EMBEDDING_MODEL)
bge_model = bge_model.eval().to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

# Notice: embedding_dim is now 1024. max_token_size is bumped up to 8192.
@wrap_embedding_func_with_attrs(embedding_dim=1024, max_token_size=8192)
async def BGE_embedding(texts: list[str]) -> np.ndarray:
    # Take advantage of M3's massive context window
    inputs = bge_tokenizer(texts, padding=True, truncation=True, max_length=8192, return_tensors="pt")
    inputs = {k: v.to(bge_model.device) for k, v in inputs.items()}
    
    with torch.inference_mode():
        outputs = bge_model(**inputs)
        # BGE models use the CLS token (index 0) for their dense vector representations
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        # BGE-M3 embeddings should be L2-normalized for optimal cosine similarity
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        
    return embeddings

async def OPENAI_model_if_cache(prompt, system_prompt=None, history_messages=[], **kwargs) -> str:
    openai_async_client = AsyncOpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_URL)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    hashing_kv: BaseKVStorage = kwargs.pop("hashing_kv", None)
    messages.extend(history_messages)
    messages.append({"role": "user", "content": prompt})
    if hashing_kv is not None:
        args_hash = compute_args_hash(OPENAI_MODEL, messages)
        if_cache_return = await hashing_kv.get_by_id(args_hash)
        if if_cache_return is not None:
            return if_cache_return["return"]

    response = await openai_async_client.chat.completions.create(
        model=OPENAI_MODEL, messages=messages, **kwargs
    )

    if hashing_kv is not None:
        await hashing_kv.upsert(
            {args_hash: {"return": response.choices[0].message.content, "model": OPENAI_MODEL}}
        )
    return response.choices[0].message.content

# Example usage for HiRAG:
graph_func = HiRAG(
    working_dir="./eval/datasets/mix/work_dir_hf_quantized_k_LLM_means_leiden",
    enable_llm_cache=True,
    enable_hierachical_mode=True,
    best_model_func=hf_quantized_func,
    cheap_model_func=hf_quantized_func,
    embedding_func=BGE_embedding,
)

logging.info("[HiRAG] HiRAG instance created.")
log_resource_usage()

DATASET= "mix"
file_path = f"./eval/datasets/{DATASET}/{DATASET}_unique_contexts.json"

with open(file_path, mode="r") as f:
    unique_contexts = json.load(f)[:100]
    logging.info(f"[HiRAG] Inserting {len(unique_contexts)} contexts...")
    log_resource_usage()
    # Limit the number of chunks processed for testing
    graph_func.insert(unique_contexts, chunk_limit=None)

logging.info("[HiRAG] Starting query...")
log_resource_usage()
print("Perform hi search:")
print(graph_func.query("What are the top themes in this story?", param=QueryParam(mode="hi")))
logging.info("[HiRAG] Query finished.")
log_resource_usage()