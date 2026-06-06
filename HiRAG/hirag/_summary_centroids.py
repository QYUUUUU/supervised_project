import os
import sys
import importlib.util
import asyncio
import numpy as np
import logging
import nest_asyncio

nest_asyncio.apply()

KLLM_FILE_PATH = "/home/chalexand/projects/graph-rag/kllmMeans/kllm.py"

# Manual Module Loading
spec = importlib.util.spec_from_file_location("kllm", KLLM_FILE_PATH)
kllm = importlib.util.module_from_spec(spec)
sys.modules["kllm"] = kllm
spec.loader.exec_module(kllm)

import asyncio
import concurrent.futures

class summary_centroids:
    @staticmethod
    async def k_llm_mini_batch(entity_vdb, global_config, entities: dict):
        use_llm_func = global_config["best_model_func"]
        use_emb_func = entity_vdb.embedding_func # This must be defined here
        loop = asyncio.get_running_loop()

        def sync_llm_wrapper(prompt_or_prompts, assistant_prompt, model=None, **kwargs):
            max_tokens = 150
            
            if isinstance(prompt_or_prompts, list):
                # If your GPU crashes with 200 clusters, limit to 20 or 50 at a time
                GPU_BATCH_LIMIT = 30
                all_results = []
                
                for i in range(0, len(prompt_or_prompts), GPU_BATCH_LIMIT):
                    batch = prompt_or_prompts[i : i + GPU_BATCH_LIMIT]
                    future = asyncio.run_coroutine_threadsafe(
                        use_llm_func(batch, max_tokens=max_tokens), 
                        loop
                    )
                    all_results.extend(future.result())
                return all_results
            else:
                # Single prompt case
                future = asyncio.run_coroutine_threadsafe(
                    use_llm_func(prompt_or_prompts, max_tokens=max_tokens), 
                    loop
                )
            return future.result()
                
        def sync_emb_wrapper(texts, model=None, emb_type=None, instructor_prompt=""):
            # kllm passes instructor_prompt; HiRAG usually doesn't need it but we keep it
            future = asyncio.run_coroutine_threadsafe(use_emb_func(texts), loop)
            return np.array(future.result())

        # INJECTION
        kllm.llm_api = sync_llm_wrapper
        kllm.get_embeddings = sync_emb_wrapper # STOP RELOADING BGE-M3

        # Data Preparation
        nodes = list(entities.values())
        n_samples = len(nodes)

        documents = [f"{n['entity_name']}: {n['description']}" for n in nodes]
        text_features = np.array([n["embedding"] for n in nodes])
        
        # 1. Calculate num_clusters (e.g., 10% of total nodes)
        # Ensure we have at least 2 clusters<
        num_clusters = global_config.get("num_clusters", min(200, int(np.sqrt(n_samples * 10))))

        # 2. THE FIX: max_batch_size MUST be larger than num_clusters
        # We set it to at least 1.5x the number of clusters, or the default 5000
        max_batch_size = max(int(num_clusters * 1.5), global_config.get("max_batch_size", 2000))
        
        # If our total dataset is smaller than the required batch size, 
        # we just process everything in one batch
        if n_samples < max_batch_size:
            max_batch_size = n_samples
    
        logging.info(f"[k-LLM MiniBatch] Config: {n_samples} nodes, {num_clusters} clusters, {max_batch_size} batch size")
    
        with concurrent.futures.ThreadPoolExecutor() as pool:
            summaries_evolution, final_centroids = await loop.run_in_executor(
                pool,
                lambda: kllm.miniBatchKLLMmeans(
                    text_data=documents,
                    num_clusters=num_clusters, # Pass calculated value
                    max_batch_size=max_batch_size, # Pass fixed value
                    text_features=text_features,
                    model=global_config.get("llm_model", "gemma4:e4b"),
                    emb_type=global_config.get("emb_type", "bge-m3"),
                    max_llm_iter=global_config.get("max_llm_iter", 5),
                    random_state=global_config.get("random_state", 42)
                )
            )

        final_summaries = summaries_evolution[-1]

        # 3. Embedding computation (also potentially blocking, run in executor)
        with concurrent.futures.ThreadPoolExecutor() as pool:
            summary_embeddings = await loop.run_in_executor(
                pool,
                lambda: kllm.get_embeddings(final_summaries, emb_type=global_config.get("emb_type", "bge-m3"))
            )

        node_clusters = []
        for i, (summ, emb) in enumerate(zip(final_summaries, summary_embeddings)):
            node_clusters.append({
                "entity_name": f"Cluster_MB_{i}",
                "description": summ,
                "embedding": emb,
                "entity_type": "CONCEPT", 
                "source_id": "kllm-clustering"
            })
        
        # This returns [original_nodes, meta_entities]
        return [nodes, node_clusters]
                                                                                        
    @staticmethod
    async def k_nlp_means(entity_vdb, global_config, entities: dict):
        """
        HiRAG-compatible entry point for k-NLP-means.
        """
        nodes = list(entities.values())
        documents = [f"{n['entity_name']}: {n['description']}" for n in nodes]
        text_features = np.array([n["embedding"] for n in nodes])
        
        emb_type = global_config.get("emb_type", "bge-m3")
        num_clusters = global_config.get("num_clusters", max(2, len(nodes) // 10))

        # 1. k-NLP requires sentence-level processing
        # We build the sentence dict that kNLPmeans expects
        sents, index_map = build_sentence_corpus(documents)
        X, _ = embed_sentences(sents, emb_type=emb_type)
        
        text_sentences = {i: [] for i in range(len(documents))}
        for i in range(len(sents)):
            doc_idx = index_map[i][0]
            text_sentences[doc_idx].append([sents[i], X[i]])

        # 2. Call core algorithm (Extractive)
        assignments, summaries, summary_embeddings, cluster_centroids, _, _ = kSummariesmeans(
            text_data=documents,
            num_clusters=num_clusters,
            text_features=text_features,
            summary_type="NLP",
            model=global_config.get("nlp_type", "lsa"),
            emb_type=emb_type,
            text_sentences=text_sentences,
            top_k=global_config.get("top_k", 5),
            max_llm_iter=global_config.get("max_llm_iter", 5),
            random_state=global_config.get("random_state", 42)
        )

        return summary_centroids._format_hirag_output(summaries, summary_embeddings, assignments, nodes)

    @staticmethod
    def _format_hirag_output(summaries, summary_embeddings, assignments, original_nodes):
        """Helper to create the hierarchical list structure HiRAG expects."""
        node_clusters = []
        for i, (summary, embedding) in enumerate(zip(summaries, summary_embeddings)):
            node_clusters.append({
                "entity_name": f"Cluster_{i}",
                "description": summary,
                "embedding": embedding,
                "cluster_id": i
            })
        
        # HiRAG expects a list where the first element is the nodes 
        # and subsequent elements are the collapsed layers
        return [original_nodes, node_clusters]