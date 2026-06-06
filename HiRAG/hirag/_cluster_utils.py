import logging
import random
import re
import numpy as np
import tiktoken
import umap
import copy
import asyncio
from abc import ABC, abstractmethod
from typing import List, Optional
from sklearn.mixture import GaussianMixture
from tqdm import tqdm
from collections import Counter, defaultdict
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage
)
from ._utils import split_string_by_multi_markers, clean_str, is_float_regex
from .prompt import GRAPH_FIELD_SEP, PROMPTS

# Initialize logging
logging.basicConfig(format="%(asctime)s - %(message)s", level=logging.INFO)

# Set a random seed for reproducibility
RANDOM_SEED = 224
random.seed(RANDOM_SEED)


def global_cluster_embeddings(
    embeddings: np.ndarray,
    dim: int,
    n_neighbors: int = 15,
    metric: str = "cosine",
) -> np.ndarray:
    if n_neighbors is None:
        n_neighbors = int((len(embeddings) - 1) ** 0.5)
    reduced_embeddings = umap.UMAP(
        n_neighbors=n_neighbors, n_components=dim, metric=metric
    ).fit_transform(embeddings)
    return reduced_embeddings


def local_cluster_embeddings(
    embeddings: np.ndarray, dim: int, num_neighbors: int = 10, metric: str = "cosine"
) -> np.ndarray:
    reduced_embeddings = umap.UMAP(
        n_neighbors=num_neighbors, n_components=dim, metric=metric
    ).fit_transform(embeddings)
    return reduced_embeddings


def fit_gaussian_mixture(n_components, embeddings, random_state):
    gm = GaussianMixture(
        n_components=n_components,
        random_state=random_state,
        n_init=5,
        init_params='k-means++'
        )
    gm.fit(embeddings)
    return gm.bic(embeddings)


def get_optimal_clusters(embeddings, max_clusters=50, random_state=0, rel_tol=1e-3):
    max_clusters = min(len(embeddings), max_clusters)
    n_clusters = np.arange(1, max_clusters)
    bics = []
    prev_bic = float('inf')
    for n in tqdm(n_clusters):
        bic = fit_gaussian_mixture(n, embeddings, random_state)
        # print(bic)
        bics.append(bic)
        # early stop
        if (abs(prev_bic - bic) / abs(prev_bic)) < rel_tol:
            break
        prev_bic = bic
    optimal_clusters = n_clusters[np.argmin(bics)]
    return optimal_clusters


def GMM_cluster(embeddings: np.ndarray, threshold: float, random_state: int = 0):
    n_clusters = get_optimal_clusters(embeddings)
    gm = GaussianMixture(
        n_components=n_clusters, 
        random_state=random_state, 
        n_init=5,
        init_params='k-means++')
    gm.fit(embeddings)
    probs = gm.predict_proba(embeddings)        # [num, cluster_num]
    labels = [np.where(prob > threshold)[0] for prob in probs]
    return labels, n_clusters


def perform_clustering(
    embeddings: np.ndarray, dim: int, threshold: float, verbose: bool = False
) -> List[np.ndarray]:
    reduced_embeddings_global = global_cluster_embeddings(embeddings, min(dim, len(embeddings) -2))
    global_clusters, n_global_clusters = GMM_cluster(     # (num, 2)
        reduced_embeddings_global, threshold
    )

    if verbose:
        logging.info(f"Global Clusters: {n_global_clusters}")

    all_clusters = [[] for _ in range(len(embeddings))]
    embedding_to_index = {tuple(embedding): idx for idx, embedding in enumerate(embeddings)}
    for i in tqdm(range(n_global_clusters)):
        global_cluster_embeddings_ = embeddings[
            np.array([i in gc for gc in global_clusters])
        ]
        if verbose:
            logging.info(
                f"Nodes in Global Cluster {i}: {len(global_cluster_embeddings_)}"
            )
        if len(global_cluster_embeddings_) == 0:
            continue

        # embedding indices
        indices = [
            embedding_to_index[tuple(embedding)]
            for embedding in global_cluster_embeddings_
        ]

        # update
        for idx in indices:
            all_clusters[idx].append(i)

    all_clusters = [np.array(cluster) for cluster in all_clusters]

    if verbose:
        logging.info(f"Total Clusters: {len(n_global_clusters)}")
    return all_clusters


async def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 4 or record_attributes[0] != '"entity"':
        return None
    # add this record as a node in the G
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
    entity_type = clean_str(record_attributes[2].upper())
    entity_description = clean_str(record_attributes[3])
    entity_source_id = chunk_key
    return dict(
        entity_name=entity_name,
        entity_type=entity_type,
        description=entity_description,
        source_id=entity_source_id,
    )


async def _handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if len(record_attributes) < 5 or record_attributes[0] != '"relationship"':
        return None
    # add this record as edge
    source = clean_str(record_attributes[1].upper())
    target = clean_str(record_attributes[2].upper())
    edge_description = clean_str(record_attributes[3])
    edge_source_id = chunk_key
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 1.0
    )
    return dict(
        src_id=source,
        tgt_id=target,
        weight=weight,
        description=edge_description,
        source_id=edge_source_id,
    )


class ClusteringAlgorithm(ABC):
    @abstractmethod
    def perform_clustering(self, embeddings: np.ndarray, **kwargs) -> List[List[int]]:
        pass


class Hierarchical_Clustering(ClusteringAlgorithm):
    async def perform_clustering(
        self,
        entity_vdb: BaseVectorStorage,
        global_config: dict,
        entities: dict,
        layers: int = 50,
        max_length_in_cluster: int = 60000,
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        reduction_dimension: int = 2,
        cluster_threshold: float = 0.1,
        verbose: bool = False,
        threshold: float = 0.98,
        thredshold_change_rate: float = 0.05
    ) -> List[dict]: 
        use_llm_func = global_config["best_model_func"]
        nodes = list(entities.values())
        embeddings = np.array([x["embedding"] for x in nodes])
        
        hierarchical_clusters = [nodes]
        pre_cluster_sparsity = 0.01

        for layer in range(layers):
            logging.info(f"############ Layer[{layer}] Clustering ############")
            clusters = perform_clustering(embeddings, dim=reduction_dimension, threshold=cluster_threshold)
            
            node_clusters = []
            unique_clusters = np.unique(np.concatenate(clusters))
            cluster_sizes = Counter(np.concatenate(clusters))
            
            cluster_sparsity = 1 - sum([x * (x - 1) for x in cluster_sizes.values()])/(len(nodes) * (len(nodes) - 1) + 1e-8)
            cluster_sparsity_change_rate = (abs(cluster_sparsity - pre_cluster_sparsity) / (pre_cluster_sparsity + 1e-8))
            pre_cluster_sparsity = cluster_sparsity
            
            logging.info(f"[Layer {layer}] Sparsity: {cluster_sparsity:.4f}, Change: {cluster_sparsity_change_rate:.4f}")

            if cluster_sparsity >= threshold or cluster_sparsity_change_rate <= thredshold_change_rate:
                logging.info(f"Terminating clustering at layer {layer}")
                break

            batch_prompts = []
            batch_metadata = []

            for label in unique_clusters:
                indices = [i for i, cluster in enumerate(clusters) if label in cluster]
                cluster_nodes = [nodes[i] for i in indices]

                if len(cluster_nodes) == 1:
                    node_clusters += cluster_nodes
                    continue

                total_length = sum([len(tokenizer.encode(n["description"])) + len(tokenizer.encode(n["entity_name"])) for n in cluster_nodes])
                while total_length > max_length_in_cluster:
                    num_to_select = max(1, int(len(cluster_nodes) * 0.8))
                    cluster_nodes = random.sample(cluster_nodes, num_to_select)
                    total_length = sum([len(tokenizer.encode(n["description"])) + len(tokenizer.encode(n["entity_name"])) for n in cluster_nodes])

                entity_desc_list = [f"({x['entity_name']}, {x['description']})" for x in cluster_nodes]
                context_base = {
                    "tuple_delimiter": PROMPTS["DEFAULT_TUPLE_DELIMITER"],
                    "record_delimiter": PROMPTS["DEFAULT_RECORD_DELIMITER"],
                    "completion_delimiter": PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
                    "meta_attribute_list": PROMPTS["META_ENTITY_TYPES"],
                    "entity_description_list": ",".join(entity_desc_list)
                }
                hint_prompt = PROMPTS["summary_clusters"].format(**context_base)
                
                batch_prompts.append(hint_prompt)
                batch_metadata.append(context_base)

            if batch_prompts:
                logging.info(f"[HiRAG] Processing {len(batch_prompts)} clusters in batch...")
                summarize_results = await use_llm_func(batch_prompts)
                if isinstance(summarize_results, str):
                    summarize_results = [summarize_results]
            else:
                summarize_results = []

            for summarize_result, context_base in zip(summarize_results, batch_metadata):
                records = split_string_by_multi_markers(
                    summarize_result, 
                    [context_base["record_delimiter"], context_base["completion_delimiter"]]
                )
                for record in records:
                    match = re.search(r"\((.*)\)", record)
                    if not match: continue
                    attr = split_string_by_multi_markers(match.group(1), [context_base["tuple_delimiter"]])
                    
                    ent = await _handle_single_entity_extraction(attr, "")
                    if ent:
                        emb_res = await entity_vdb.embedding_func([ent["description"]])
                        ent["embedding"] = emb_res[0]
                        node_clusters.append(ent)

            hierarchical_clusters.append(node_clusters)
            nodes = [n for n in node_clusters if "entity_name" in n]
            
            seen = {}
            for n in nodes:
                seen[n['entity_name']] = n
            nodes = list(seen.values())
            
            if len(nodes) <= 2:
                break
            embeddings = np.array([x["embedding"] for x in nodes])

        return hierarchical_clusters