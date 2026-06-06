import asyncio
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Callable, Dict, List, Optional, Type, Union, cast

import tiktoken


from ._llm import (
    gpt_4o_complete,
    gpt_4o_mini_complete,
    gpt_35_turbo_complete,
    openai_embedding,
    azure_gpt_4o_complete,
    azure_openai_embedding,
    azure_gpt_4o_mini_complete,
)
from ._op import (
    chunking_by_token_size,
    extract_entities,
    extract_hierarchical_entities,
    generate_community_report,
    get_chunks,
    hierarchical_query,
    hierarchical_bridge_query,
    hierarchical_local_query,
    hierarchical_global_query,
    hierarchical_nobridge_query,
    naive_query,
)
from ._storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NetworkXStorage,
    Neo4jStorage,
)
from ._utils import (
    EmbeddingFunc,
    compute_mdhash_id,
    limit_async_func_call,
    convert_response_to_json,
    always_get_an_event_loop,
    logger,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    StorageNameSpace,
    QueryParam,
)

import json
import asyncio
import concurrent.futures
import numpy as np
from collections import defaultdict
import sys
import importlib.util



async def kllm_clustering_and_reporting(
    knowledge_graph_inst,
    entity_vdb,
    community_report_kv,
    global_config
):
    logger.info("\033[92m[K-LLM-Means] Starting Recursive Hierarchical Clustering & Reporting...\033[0m")
    
    import os
    import pickle
    
    # Load your custom kllm module
    KLLM_FILE_PATH = "/home/chalexand/projects/graph-rag/kllmMeans/kllm.py"
    spec = importlib.util.spec_from_file_location("kllm", KLLM_FILE_PATH)
    kllm = importlib.util.module_from_spec(spec)
    sys.modules["kllm"] = kllm
    spec.loader.exec_module(kllm)

    # Setup thread-safe wrappers for K-LLM-Means
    use_llm_func = global_config["best_model_func"]
    use_emb_func = entity_vdb.embedding_func
    loop = asyncio.get_running_loop()

    def sync_llm_wrapper(prompt_or_prompts, assistant_prompt, model=None, **kwargs):
        max_tokens = 150
        if isinstance(prompt_or_prompts, list):
            GPU_BATCH_LIMIT = 30
            all_results = []
            for i in range(0, len(prompt_or_prompts), GPU_BATCH_LIMIT):
                batch = prompt_or_prompts[i : i + GPU_BATCH_LIMIT]
                future = asyncio.run_coroutine_threadsafe(
                    use_llm_func(batch, max_tokens=max_tokens), loop
                )
                all_results.extend(future.result())
            return all_results
        else:
            future = asyncio.run_coroutine_threadsafe(
                use_llm_func(prompt_or_prompts, max_tokens=max_tokens), loop
            )
            return future.result()

    def sync_emb_wrapper(texts, model=None, emb_type=None, instructor_prompt=""):
        # FIX: Batched to prevent CUDA OOM from inside kllm.py
        emb_batch_size = 128
        all_embs = []
        for i in range(0, len(texts), emb_batch_size):
            batch = texts[i : i + emb_batch_size]
            future = asyncio.run_coroutine_threadsafe(use_emb_func(batch), loop)
            all_embs.extend(future.result())
        return np.array(all_embs)

    kllm.llm_api = sync_llm_wrapper
    kllm.get_embeddings = sync_emb_wrapper

    # ---------------------------------------------------------
    # INTERNAL CHECKPOINTING SETUP
    # ---------------------------------------------------------
    working_dir = global_config.get("working_dir", ".")
    state_file = os.path.join(working_dir, "kllm_clustering_state.pkl")
    
    if os.path.exists(state_file):
        logger.info(f"\033[93m[K-LLM-Means] Resuming from checkpoint: {state_file}\033[0m")
        with open(state_file, "rb") as f:
            saved_state = pickle.load(f)
        level = saved_state["level"]
        current_layer = saved_state["current_layer"]
        node_clusters_mapping = saved_state["node_clusters_mapping"]
        all_cluster_summaries = saved_state["all_cluster_summaries"]
        graph = knowledge_graph_inst._graph
    else:
        # Initial Setup (No Checkpoint Found)
        graph = knowledge_graph_inst._graph
        base_nodes = list(graph.nodes(data=True))

        current_layer = []
        descriptions = []
        for node_id, data in base_nodes:
            desc = data.get("description", str(node_id))
            current_layer.append({
                "entity_name": node_id,
                "description": desc,
                "base_nodes": [node_id] 
            })
            descriptions.append(desc)

        logger.info(f"[K-LLM-Means] Embedding {len(descriptions)} base nodes in batches...")
        embeddings = []
        emb_batch_size = 128 
        for i in range(0, len(descriptions), emb_batch_size):
            batch = descriptions[i : i + emb_batch_size]
            batch_emb = await use_emb_func(batch)
            embeddings.extend(batch_emb)
            print(f"Embedded {min(i + emb_batch_size, len(descriptions))}/{len(descriptions)} nodes...\r", end="", flush=True)
        print() 
            
        for i, emb in enumerate(embeddings):
            current_layer[i]["embedding"] = emb

        node_clusters_mapping = defaultdict(list)
        all_cluster_summaries = {}
        level = 0

    # ---------------------------------------------------------
    # 3. RECURSIVE PYRAMID LOOP
    # ---------------------------------------------------------
    while len(current_layer) > 1:
        n_samples = len(current_layer)
        text_features = np.array([n["embedding"] for n in current_layer])
        
        # DYNAMICALLY FIND THE OPTIMAL 'K' (Constrained Pyramid Scout)
        if n_samples <= 3:
            num_clusters = 1
        else:
            from sklearn.cluster import MiniBatchKMeans
            from sklearn.metrics import silhouette_score
            
            # 1. Enforce a target reduction (shrink by ~10x per layer)
            target_k = max(1, n_samples // 10)
            
            # 2. Constrain the scout to only search AROUND the target
            # It can halve or double the target, but it can't collapse the pyramid
            min_k = max(2, target_k // 2)
            max_k = min(n_samples - 1, target_k * 2) 
            
            best_k = target_k 
            best_score = -1.0
            
            k_candidates = np.unique(np.linspace(min_k, max_k, num=8, dtype=int))
            
            for k in k_candidates:
                if k < 2 or k >= n_samples: continue
                km = MiniBatchKMeans(n_clusters=k, batch_size=min(256, n_samples), n_init='auto', random_state=42)
                labels = km.fit_predict(text_features)
                
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(text_features, labels)
                    if score > best_score:
                        best_score = score
                        best_k = k
            
            num_clusters = best_k
            logger.info(f"[Silhouette Scout] Optimal clusters found: {best_k} (Search range: {min_k}-{max_k}, Score: {best_score:.3f})")

        if num_clusters == n_samples or num_clusters == 0:
            break

        logger.info(f"[K-LLM-Means] Level {level}: Grouping {n_samples} entities into {num_clusters} clusters.")
        documents = [f"{n['entity_name']}: {n['description']}" for n in current_layer]
        
        with concurrent.futures.ThreadPoolExecutor() as pool:
            # USING miniBatchKLLMmeans INSTEAD OF kLLMmeans
            cluster_assignments, final_summaries, summary_embeddings, _, _, _ = await loop.run_in_executor(
                pool,
                lambda: kllm.miniBatchKLLMmeans(
                    text_data=documents,
                    num_clusters=num_clusters,
                    max_batch_size=global_config.get("max_batch_size", 5000), # Added batch size
                    text_features=text_features,
                    model=global_config.get("llm_model", "gemma4:e4b"),
                    emb_type=global_config.get("emb_type", "bge-m3"),
                    max_llm_iter=global_config.get("max_llm_iter", 3)
                )
            )

        next_layer = []
        for cluster_idx in range(num_clusters):
            member_indices = [i for i, c in enumerate(cluster_assignments) if c == cluster_idx]
            if not member_indices: continue

            cluster_name = f"KLLM_L{level}_C{cluster_idx}"
            summary = final_summaries[cluster_idx]
            all_cluster_summaries[cluster_name] = summary

            aggregated_base_nodes = []
            for idx in member_indices:
                aggregated_base_nodes.extend(current_layer[idx]["base_nodes"])

            for base_node in aggregated_base_nodes:
                node_clusters_mapping[base_node].append({
                    "level": level,
                    "cluster": cluster_name
                })

            next_layer.append({
                "entity_name": cluster_name,
                "description": summary,
                "embedding": summary_embeddings[cluster_idx],
                "base_nodes": aggregated_base_nodes
            })

        current_layer = next_layer
        level += 1
        
        # ---------------------------------------------------------
        # SAVE INTERNAL CHECKPOINT AFTER EACH LEVEL
        # ---------------------------------------------------------
        with open(state_file, "wb") as f:
            pickle.dump({
                "level": level,
                "current_layer": current_layer,
                "node_clusters_mapping": node_clusters_mapping,
                "all_cluster_summaries": all_cluster_summaries
            }, f)
        logger.info(f"\033[93m[K-LLM-Means] Checkpoint saved for Level {level-1}\033[0m")

    # 4. Push clustering metadata into NetworkX base nodes
    for node_id, clusters in node_clusters_mapping.items():
        if graph.has_node(node_id):
            graph.nodes[node_id]["clusters"] = json.dumps(clusters)

    # 5. Extract HiRAG schema and push directly to KV Store
    communities_schema = await knowledge_graph_inst.community_schema()
    community_datas = {}
    
    for cluster_key, schema in communities_schema.items():
        summary_text = all_cluster_summaries.get(cluster_key, "Semantic cluster generated by K-LLM-Means.")
        
        report_json = {
            "title": f"Community {cluster_key}",
            "summary": summary_text,
            "rating": 5.0,
            "rating_explanation": "K-LLM-Means mathematically derived group.",
            "findings": [{"summary": "Semantic Grouping", "explanation": summary_text}]
        }
        report_string = f"# Community {cluster_key}\n\n{summary_text}\n\n## Semantic Grouping\n\n{summary_text}"
        
        community_datas[cluster_key] = {
            "report_string": report_string,
            "report_json": report_json,
            **schema
        }

    await community_report_kv.upsert(community_datas)
    
    # ---------------------------------------------------------
    # CLEAN UP CHECKPOINT ON SUCCESS
    # ---------------------------------------------------------
    if os.path.exists(state_file):
        os.remove(state_file)
        
    logger.info(f"\033[92m[SUCCESS] K-LLM-Means built {level} levels and seamlessly mapped {len(community_datas)} reports to KV!\033[0m")


async def knlp_clustering_and_reporting(
    knowledge_graph_inst,
    entity_vdb,
    community_report_kv,
    global_config
):
    logger.info("\033[96m[K-NLP-Means] Starting Recursive Hierarchical Clustering & NLP Reporting...\033[0m")
    
    import os
    import pickle
    import sys
    import importlib.util
    import numpy as np
    import asyncio
    import concurrent.futures
    from collections import defaultdict
    
    # Load your custom kllm module (which contains kNLPmeans)
    KLLM_FILE_PATH = "/home/chalexand/projects/graph-rag/kllmMeans/kllm.py"
    spec = importlib.util.spec_from_file_location("kllm", KLLM_FILE_PATH)
    kllm = importlib.util.module_from_spec(spec)
    sys.modules["kllm"] = kllm
    spec.loader.exec_module(kllm)

    use_emb_func = entity_vdb.embedding_func
    loop = asyncio.get_running_loop()

    def sync_emb_wrapper(texts, model=None, emb_type=None, instructor_prompt=""):
        # Batched to prevent CUDA OOM from inside kllm.py
        emb_batch_size = 128
        all_embs = []
        for i in range(0, len(texts), emb_batch_size):
            batch = texts[i : i + emb_batch_size]
            future = asyncio.run_coroutine_threadsafe(use_emb_func(batch), loop)
            all_embs.extend(future.result())
        return np.array(all_embs)

    kllm.get_embeddings = sync_emb_wrapper

    # ---------------------------------------------------------
    # INTERNAL CHECKPOINTING SETUP
    # ---------------------------------------------------------
    working_dir = global_config.get("working_dir", ".")
    state_file = os.path.join(working_dir, "knlp_clustering_state.pkl")
    
    if os.path.exists(state_file):
        logger.info(f"\033[93m[K-NLP-Means] Resuming from checkpoint: {state_file}\033[0m")
        with open(state_file, "rb") as f:
            saved_state = pickle.load(f)
        level = saved_state["level"]
        current_layer = saved_state["current_layer"]
        node_clusters_mapping = saved_state["node_clusters_mapping"]
        all_cluster_summaries = saved_state["all_cluster_summaries"]
        graph = knowledge_graph_inst._graph
    else:
        graph = knowledge_graph_inst._graph
        base_nodes = list(graph.nodes(data=True))

        current_layer = []
        descriptions = []
        for node_id, data in base_nodes:
            desc = data.get("description", str(node_id))
            current_layer.append({
                "entity_name": node_id,
                "description": desc,
                "base_nodes": [node_id] 
            })
            descriptions.append(desc)

        logger.info(f"[K-NLP-Means] Embedding {len(descriptions)} base nodes in batches...")
        embeddings = []
        emb_batch_size = 128 
        for i in range(0, len(descriptions), emb_batch_size):
            batch = descriptions[i : i + emb_batch_size]
            batch_emb = await use_emb_func(batch)
            embeddings.extend(batch_emb)
            print(f"Embedded {min(i + emb_batch_size, len(descriptions))}/{len(descriptions)} nodes...\r", end="", flush=True)
        print() 
            
        for i, emb in enumerate(embeddings):
            current_layer[i]["embedding"] = emb

        node_clusters_mapping = defaultdict(list)
        all_cluster_summaries = {}
        level = 0

    # ---------------------------------------------------------
    # 3. RECURSIVE PYRAMID LOOP
    # ---------------------------------------------------------
    while len(current_layer) > 1:
        n_samples = len(current_layer)
        text_features = np.array([n["embedding"] for n in current_layer])
        
        if n_samples <= 3:
            num_clusters = 1
        else:
            from sklearn.cluster import MiniBatchKMeans
            from sklearn.metrics import silhouette_score
            
            target_k = max(1, n_samples // 10)
            min_k = max(2, target_k // 2)
            max_k = min(n_samples - 1, target_k * 2) 
            
            best_k = target_k 
            best_score = -1.0
            
            k_candidates = np.unique(np.linspace(min_k, max_k, num=8, dtype=int))
            
            for k in k_candidates:
                if k < 2 or k >= n_samples: continue
                km = MiniBatchKMeans(n_clusters=k, batch_size=min(256, n_samples), n_init='auto', random_state=42)
                labels = km.fit_predict(text_features)
                
                if len(np.unique(labels)) > 1:
                    score = silhouette_score(text_features, labels)
                    if score > best_score:
                        best_score = score
                        best_k = k
            
            num_clusters = best_k
            logger.info(f"[Silhouette Scout] Optimal clusters found: {best_k} (Search range: {min_k}-{max_k}, Score: {best_score:.3f})")

        if num_clusters == n_samples or num_clusters == 0:
            break

        logger.info(f"[K-NLP-Means] Level {level}: Grouping {n_samples} entities into {num_clusters} clusters.")
        documents = [f"{n['entity_name']}: {n['description']}" for n in current_layer]
        
        with concurrent.futures.ThreadPoolExecutor() as pool:
            # Reverted back to kNLPmeans
            cluster_assignments, final_summaries, summary_embeddings, _, _, _ = await loop.run_in_executor(
                pool,
                lambda: kllm.kNLPmeans(
                    text_data=documents,
                    num_clusters=num_clusters,
                    text_features=text_features,
                    emb_type=global_config.get("emb_type", "bge-m3"),
                    nlp=global_config.get("nlp_method", "centroid"), # or "textrank"
                    max_llm_iter=global_config.get("max_llm_iter", 3),
                    top_k=global_config.get("nlp_top_k", 5) 
                )
            )
    
        next_layer = []
        for cluster_idx in range(num_clusters):
            member_indices = [i for i, c in enumerate(cluster_assignments) if c == cluster_idx]
            if not member_indices: continue

            cluster_name = f"KNLP_L{level}_C{cluster_idx}"
            summary = final_summaries[cluster_idx]
            all_cluster_summaries[cluster_name] = summary

            aggregated_base_nodes = []
            for idx in member_indices:
                aggregated_base_nodes.extend(current_layer[idx]["base_nodes"])

            for base_node in aggregated_base_nodes:
                node_clusters_mapping[base_node].append({
                    "level": level,
                    "cluster": cluster_name
                })

            next_layer.append({
                "entity_name": cluster_name,
                "description": summary,
                "embedding": summary_embeddings[cluster_idx],
                "base_nodes": aggregated_base_nodes
            })

        current_layer = next_layer
        level += 1
        
        with open(state_file, "wb") as f:
            pickle.dump({
                "level": level,
                "current_layer": current_layer,
                "node_clusters_mapping": node_clusters_mapping,
                "all_cluster_summaries": all_cluster_summaries
            }, f)
        logger.info(f"\033[93m[K-NLP-Means] Checkpoint saved for Level {level-1}\033[0m")

    # 4. Push clustering metadata into NetworkX base nodes
    for node_id, clusters in node_clusters_mapping.items():
        if graph.has_node(node_id):
            graph.nodes[node_id]["clusters"] = json.dumps(clusters)

    # 5. Extract HiRAG schema and push directly to KV Store
    communities_schema = await knowledge_graph_inst.community_schema()
    community_datas = {}
    
    for cluster_key, schema in communities_schema.items():
        summary_text = all_cluster_summaries.get(cluster_key, "Extractive cluster generated by K-NLP-Means.")
        
        report_json = {
            "title": f"Community {cluster_key}",
            "summary": summary_text,
            "rating": 5.0,
            "rating_explanation": "K-NLP-Means mathematically derived extractive group.",
            "findings": [{"summary": "Extractive Grouping", "explanation": summary_text}]
        }
        report_string = f"# Community {cluster_key}\n\n{summary_text}\n\n## Extractive Grouping\n\n{summary_text}"
        
        community_datas[cluster_key] = {
            "report_string": report_string,
            "report_json": report_json,
            **schema
        }

    await community_report_kv.upsert(community_datas)
    
    if os.path.exists(state_file):
        os.remove(state_file)
        
    logger.info(f"\033[96m[SUCCESS] K-NLP-Means built {level} levels and seamlessly mapped {len(community_datas)} reports to KV!\033[0m")

@dataclass
class HiRAG:
    working_dir: str = field(
        default_factory=lambda: f"./hirag_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    # graph mode
    enable_local: bool = True
    enable_naive_rag: bool = False
    enable_hierachical_mode: bool = True

    # text chunking
    chunk_func: Callable[
        [
            list[list[int]],
            List[str],
            tiktoken.Encoding,
            Optional[int],
            Optional[int],
        ],
        List[Dict[str, Union[str, int]]],
    ] = chunking_by_token_size
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "gpt-4o"

    # entity extraction
    entity_extract_max_gleaning: int = 1
    entity_summary_to_max_tokens: int = 500

    # graph clustering
    max_graph_cluster_size: int = 10
    graph_cluster_seed: int = 0xDEADBEEF
    graph_cluster_algorithm: str = "leiden"
    
    # reporting engine (Summarization)
    report_engine: str = "kllm" # "default", "kllm", or "knlp"
    
    # NLP Configuration for KNLP-Means
    nlp_method: str = "centroid" # Can be "lsa", "centroid", or "textrank"
    nlp_top_k: int = 5

    # node embedding
    node_embedding_algorithm: str = "node2vec"
    node2vec_params: dict = field(
        default_factory=lambda: {
            "dimensions": 1536,
            "num_walks": 10,
            "walk_length": 40,
            "num_walks": 10,
            "window_size": 2,
            "iterations": 3,
            "random_seed": 3,
        }
    )

    # community reports
    special_community_report_llm_kwargs: dict = field(
        default_factory=lambda: {"response_format": {"type": "json_object"}}
    )

    # text embedding
    embedding_func: EmbeddingFunc = field(default_factory=lambda: openai_embedding)
    embedding_batch_num: int = 32
    embedding_func_max_async: int = 8
    query_better_than_threshold: float = 0.2

    # LLM
    using_azure_openai: bool = False
    # best_model_func: callable = gpt_35_turbo_complete
    best_model_func: callable = gpt_4o_mini_complete
    best_model_max_token_size: int = 32768
    best_model_max_async: int = 8
    cheap_model_func: callable = gpt_35_turbo_complete
    cheap_model_max_token_size: int = 32768
    cheap_model_max_async: int = 8

    # entity extraction
    entity_extraction_func: callable = extract_entities
    hierarchical_entity_extraction_func: callable = extract_hierarchical_entities

    # storage
    key_string_value_json_storage_cls: Type[BaseKVStorage] = JsonKVStorage
    vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBStorage
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)
    graph_storage_cls: Type[BaseGraphStorage] = NetworkXStorage
    enable_llm_cache: bool = True

    # extension
    always_create_working_dir: bool = True
    addon_params: dict = field(default_factory=dict)
    convert_response_to_json_func: callable = convert_response_to_json

    def __post_init__(self):
        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"HiRAG init with param:\n\n  {_print_config}\n")

        if self.using_azure_openai:
            # If there's no OpenAI API key, use Azure OpenAI
            if self.best_model_func == gpt_4o_complete:
                self.best_model_func = azure_gpt_4o_complete
            if self.cheap_model_func == gpt_4o_mini_complete:
                self.cheap_model_func = azure_gpt_4o_mini_complete
            if self.embedding_func == openai_embedding:
                self.embedding_func = azure_openai_embedding
            logger.info(
                "Switched the default openai funcs to Azure OpenAI if you didn't set any of it"
            )

        if not os.path.exists(self.working_dir) and self.always_create_working_dir:
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        self.full_docs = self.key_string_value_json_storage_cls(
            namespace="full_docs", global_config=asdict(self)
        )

        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks", global_config=asdict(self)
        )

        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache", global_config=asdict(self)
            )
            if self.enable_llm_cache
            else None
        )

        self.community_reports = self.key_string_value_json_storage_cls(
            namespace="community_reports", global_config=asdict(self)
        )
        self.chunk_entity_relation_graph = self.graph_storage_cls(
            namespace="chunk_entity_relation", global_config=asdict(self)
        )

        self.embedding_func = limit_async_func_call(self.embedding_func_max_async)(
            self.embedding_func
        )
        self.entities_vdb = (
            self.vector_db_storage_cls(
                namespace="entities",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
                meta_fields={"entity_name"},
            )
            if self.enable_local
            else None
        )
        self.chunks_vdb = (
            self.vector_db_storage_cls(
                namespace="chunks",
                global_config=asdict(self),
                embedding_func=self.embedding_func,
            )
            if self.enable_naive_rag
            else None
        )

        self.best_model_func = limit_async_func_call(self.best_model_max_async)(
            partial(self.best_model_func, hashing_kv=self.llm_response_cache)
        )
        self.cheap_model_func = limit_async_func_call(self.cheap_model_max_async)(
            partial(self.cheap_model_func, hashing_kv=self.llm_response_cache)
        )

    def insert(self, string_or_strings, chunk_limit=None):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert(string_or_strings, chunk_limit=chunk_limit))

    def query(self, query: str, param: QueryParam = QueryParam()):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    async def aquery(self, query: str, param: QueryParam = QueryParam()):
        if param.mode == "naive" and not self.enable_naive_rag:
            raise ValueError("enable_naive_rag is False, cannot query in naive mode")
        if param.mode == "hi" and not self.enable_hierachical_mode:
            raise ValueError("enable_hierachical_mode is False, cannot query in hierarchical mode")
        if param.mode == "hi_nobridge" and not self.enable_hierachical_mode:
            raise ValueError("enable_hierachical_mode is False, cannot query in hierarchical_nobridge mode")
        if param.mode == "hi_bridge" and not self.enable_hierachical_mode:
            raise ValueError("enable_hierachical_mode is False, cannot query in hierarchical_bridge mode")
        if param.mode == "hi_local" and not self.enable_hierachical_mode:
            raise ValueError("enable_hierachical_mode is False, cannot query in hierarchical_local mode")
        if param.mode == "hi_global" and not self.enable_hierachical_mode:
            raise ValueError("enable_hierachical_mode is False, cannot query in hierarchical_global mode")

        if param.mode == "hi":                        # retrieve with hierarchical knowledge
            response = await hierarchical_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.community_reports,
                self.text_chunks,
                param,
                asdict(self),
            )
        elif param.mode == "hi_bridge":                 # retrieve with only bridge knowledge
            response = await hierarchical_bridge_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.community_reports,
                self.text_chunks,
                param,
                asdict(self),
            )
        elif param.mode == "hi_local":                  # retrieve with only local knowledge
            response = await hierarchical_local_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.community_reports,
                self.text_chunks,
                param,
                asdict(self),
            )
        elif param.mode == "hi_global":                 # retrieve with only global knowledge
            response = await hierarchical_global_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.community_reports,
                self.text_chunks,
                param,
                asdict(self),
            )
        elif param.mode == "hi_nobridge":               # retrieve with no bridge knowledge
            response = await hierarchical_nobridge_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.community_reports,
                self.text_chunks,
                param,
                asdict(self),
            )
        elif param.mode == "naive":                     # retrieve with only text units
            response = await naive_query(
                query,
                self.chunks_vdb,
                self.text_chunks,
                param,
                asdict(self),
            )
        else:
            raise ValueError(f"Unknown mode {param.mode}")
        await self._query_done()
        return response

    async def ainsert(self, string_or_strings, chunk_limit=None):
        await self._insert_start()
        try:
            if isinstance(string_or_strings, str):
                string_or_strings = [string_or_strings]
            # ---------- new docs
            new_docs = {    # dict: {hash: ori_content}
                compute_mdhash_id(c.strip(), prefix="doc-"): {"content": c.strip()}
                for c in string_or_strings
            }
            _add_doc_keys = await self.full_docs.filter_keys(list(new_docs.keys()))     # filter the docs that has already in the storage.
            new_docs = {k: v for k, v in new_docs.items() if k in _add_doc_keys}
            if not len(new_docs):
                logger.warning(f"All docs are already in the storage")
                return
            logger.info(f"[New Docs] inserting {len(new_docs)} docs")

            # ---------- chunking

            inserting_chunks = get_chunks(
                new_docs=new_docs,
                chunk_func=self.chunk_func,
                overlap_token_size=self.chunk_overlap_token_size,
                max_token_size=self.chunk_token_size,
                chunk_limit=chunk_limit,
            )

            _add_chunk_keys = await self.text_chunks.filter_keys(
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning(f"All chunks are already in the storage")
                return
            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")
            if self.enable_naive_rag:
                logger.info("Insert chunks for naive RAG")
                await self.chunks_vdb.upsert(inserting_chunks)

            # TODO: no incremental update for communities now, so just drop all
            await self.community_reports.drop()# empty the data

            # ---------- extract/summary entity and upsert to graph
            if not self.enable_hierachical_mode:
                logger.info("\033[94m[[Entity Extraction]...\033[0m")
                maybe_new_kg = await self.entity_extraction_func(
                    inserting_chunks,
                    knwoledge_graph_inst=self.chunk_entity_relation_graph,
                    entity_vdb=self.entities_vdb,
                    global_config=asdict(self),
                )
            else:
                logger.info("\033[94m[Hierachical Entity Extraction]...\033[0m")
                #Log the number of chunks to be extracted
                logger.info(f"Extracting entities from {len(inserting_chunks)} chunks")
                maybe_new_kg = await self.hierarchical_entity_extraction_func(
                    inserting_chunks,
                    knowledge_graph_inst=self.chunk_entity_relation_graph,
                    entity_vdb=self.entities_vdb,
                    global_config=asdict(self),
                )
            if maybe_new_kg is None:
                logger.warning("No new entities found")
                return
            self.chunk_entity_relation_graph = maybe_new_kg

            
           # # ---------- update clusterings of graph
           #  if self.graph_cluster_algorithm == "kllm":
           #      await kllm_clustering_and_reporting(
           #          self.chunk_entity_relation_graph,
           #          self.entities_vdb,
           #          self.community_reports,
           #          asdict(self)
           #      )
           #  elif self.graph_cluster_algorithm == "knlp":
           #      await knlp_clustering_and_reporting(
           #          self.chunk_entity_relation_graph,
           #          self.entities_vdb,
           #          self.community_reports,
           #          asdict(self)
           #      )
           #  else:
           #      logger.info("\033[94m[Community Report]...\033[0m")
           #      await self.chunk_entity_relation_graph.clustering(
           #          self.graph_cluster_algorithm
           #      )
           #      await generate_community_report(
           #          self.community_reports, self.chunk_entity_relation_graph, asdict(self)
           #      )


            # =========================================================
            # START BENCHMARKING (CLUSTERING & REPORTING ONLY)
            # =========================================================
            import time
            import psutil
            import torch
            from codecarbon import EmissionsTracker
            
            logger.info(f"\033[95m[Benchmark] Starting metrics for {self.report_engine} engine...\033[0m")
            
            # 1. Initialize trackers
            tracker = EmissionsTracker(project_name=f"hirag_{self.report_engine}")
            tracker.start()
            start_time = time.time()
            process = psutil.Process(os.getpid())
            ram_before = process.memory_info().rss / (1024 ** 2) # MB
            
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                vram_before = torch.cuda.memory_allocated() / (1024 ** 2) # MB

            # ---------------------------------------------------------
            # THE ACTUAL WORK (Clustering + Reporting)
            # ---------------------------------------------------------
            logger.info(f"\033[94m[Clustering] Running {self.graph_cluster_algorithm} algorithm...\033[0m")
            await self.chunk_entity_relation_graph.clustering(
                self.graph_cluster_algorithm
            )
            
            logger.info(f"\033[94m[Community Report] Running {self.report_engine} engine...\033[0m")
            # CAPTURE THE LLM CALLS HERE
            llm_calls = await generate_community_report(
                self.community_reports, self.chunk_entity_relation_graph, asdict(self)
            )
            # ---------------------------------------------------------

            # 2. Collect end metrics
            end_time = time.time()
            emissions = tracker.stop()
            ram_after = process.memory_info().rss / (1024 ** 2) # MB
            peak_ram = ram_after - ram_before
            
            vram_peak = 0
            if torch.cuda.is_available():
                vram_peak = (torch.cuda.max_memory_allocated() / (1024 ** 2)) - vram_before

            # 3. Print and Save the Benchmark Report (WITH LLM CALLS)
            benchmark_report = f"""
            \033[95m
            ==================================================
            BENCHMARK REPORT: {self.report_engine.upper()} ENGINE
            ==================================================
            Time Taken:        {end_time - start_time:.2f} seconds
            Peak RAM Added:    {peak_ram:.2f} MB
            Peak VRAM Added:   {vram_peak:.2f} MB
            Energy Consumed:   {tracker._total_energy.kWh * 1000:.4f} Wh (Watts)
            Carbon Emissions:  {emissions * 1000:.4f} gCO2eq
            Total LLM Calls:   {llm_calls}
            ==================================================
            \033[0m
            """
            
            print(benchmark_report)
            # Save it to a text file in your working directory for your final report
            with open(os.path.join(self.working_dir, f"benchmark_{self.report_engine}.txt"), "w") as f:
                f.write(benchmark_report)
                
            # =========================================================
            # END BENCHMARKING
            # =========================================================

            # ---------- commit upsertings and indexing
            await self.full_docs.upsert(new_docs)
            await self.text_chunks.upsert(inserting_chunks)
            
            # ---------- commit upsertings and indexing
            await self.full_docs.upsert(new_docs)
            await self.text_chunks.upsert(inserting_chunks)
        finally:
            await self._insert_done()

    async def _insert_start(self):
        tasks = []
        for storage_inst in [
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_start_callback())
        await asyncio.gather(*tasks)

    async def _insert_done(self):
        tasks = []
        for storage_inst in [
            self.full_docs,
            self.text_chunks,
            self.llm_response_cache,
            self.community_reports,
            self.entities_vdb,
            self.chunks_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
