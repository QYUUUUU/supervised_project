import html
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Union, cast
import networkx as nx
import numpy as np

from .._utils import logger
from ..base import (
    BaseGraphStorage,
    SingleCommunitySchema,
)
from ..prompt import GRAPH_FIELD_SEP


@dataclass
class NetworkXStorage(BaseGraphStorage):
    @staticmethod
    def load_nx_graph(file_name) -> nx.Graph:
        if os.path.exists(file_name):
            return nx.read_graphml(file_name)
        return None

    @staticmethod
    def write_nx_graph(graph: nx.Graph, file_name):
        logger.info(
            f"Writing graph with {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges"
        )
        nx.write_graphml(graph, file_name)

    @staticmethod
    def stable_largest_connected_component(graph: nx.Graph) -> nx.Graph:
        """Refer to https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        Return the largest connected component of the graph, with nodes and edges sorted in a stable way.
        """
        from graspologic.utils import largest_connected_component

        graph = graph.copy()
        graph = cast(nx.Graph, largest_connected_component(graph))
        node_mapping = {node: html.unescape(node.upper().strip()) for node in graph.nodes()}  # type: ignore
        graph = nx.relabel_nodes(graph, node_mapping)
        return NetworkXStorage._stabilize_graph(graph)

    @staticmethod
    def _stabilize_graph(graph: nx.Graph) -> nx.Graph:
        """Refer to https://github.com/microsoft/graphrag/index/graph/utils/stable_lcc.py
        Ensure an undirected graph with the same relationships will always be read the same way.
        """
        fixed_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()

        sorted_nodes = graph.nodes(data=True)
        sorted_nodes = sorted(sorted_nodes, key=lambda x: x[0])

        fixed_graph.add_nodes_from(sorted_nodes)
        edges = list(graph.edges(data=True))

        if not graph.is_directed():

            def _sort_source_target(edge):
                source, target, edge_data = edge
                if source > target:
                    temp = source
                    source = target
                    target = temp
                return source, target, edge_data

            edges = [_sort_source_target(edge) for edge in edges]

        def _get_edge_key(source: Any, target: Any) -> str:
            return f"{source} -> {target}"

        edges = sorted(edges, key=lambda x: _get_edge_key(x[0], x[1]))

        fixed_graph.add_edges_from(edges)
        return fixed_graph

    def __post_init__(self):
        self._graphml_xml_file = os.path.join(
            self.global_config["working_dir"], f"graph_{self.namespace}.graphml"
        )
        preloaded_graph = NetworkXStorage.load_nx_graph(self._graphml_xml_file)
        if preloaded_graph is not None:
            logger.info(
                f"Loaded graph from {self._graphml_xml_file} with {preloaded_graph.number_of_nodes()} nodes, {preloaded_graph.number_of_edges()} edges"
            )
        self._graph = preloaded_graph or nx.Graph()
        self._clustering_algorithms = {
            "leiden": self._leiden_clustering,
            "kllm": self._kllm_clustering, # <--- ADD THIS LINE
        }
        self._node_embed_algorithms = {
            "node2vec": self._node2vec_embed,
        }

    async def index_done_callback(self):
        NetworkXStorage.write_nx_graph(self._graph, self._graphml_xml_file)

    async def has_node(self, node_id: str) -> bool:
        return self._graph.has_node(node_id)

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        return self._graph.has_edge(source_node_id, target_node_id)

    async def get_node(self, node_id: str) -> Union[dict, None]:
        return self._graph.nodes.get(node_id)

    async def node_degree(self, node_id: str) -> int:
        # [numberchiffre]: node_id not part of graph returns `DegreeView({})` instead of 0
        return self._graph.degree(node_id) if self._graph.has_node(node_id) else 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        return (self._graph.degree(src_id) if self._graph.has_node(src_id) else 0) + (
            self._graph.degree(tgt_id) if self._graph.has_node(tgt_id) else 0
        )

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> Union[dict, None]:
        return self._graph.edges.get((source_node_id, target_node_id))

    async def get_node_edges(self, source_node_id: str):
        if self._graph.has_node(source_node_id):
            return list(self._graph.edges(source_node_id))
        return None

    async def upsert_node(self, node_id: str, node_data: dict[str, str]):
        self._graph.add_node(node_id, **node_data)

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ):
        self._graph.add_edge(source_node_id, target_node_id, **edge_data)

    async def clustering(self, algorithm: str, **kwargs):
        if algorithm not in self._clustering_algorithms:
            raise ValueError(f"Clustering algorithm {algorithm} not supported")
        await self._clustering_algorithms[algorithm](**kwargs)

    async def community_schema(self) -> dict[str, SingleCommunitySchema]:
        results = defaultdict(
            lambda: dict(
                level=None,
                title=None,
                edges=set(),
                nodes=set(),
                chunk_ids=set(),
                occurrence=0.0,
                sub_communities=[],
            )
        )
        max_num_ids = 0
        levels = defaultdict(set)
        for node_id, node_data in self._graph.nodes(data=True):
            if "clusters" not in node_data:
                continue
            clusters = json.loads(node_data["clusters"])
            this_node_edges = self._graph.edges(node_id)

            for cluster in clusters:
                level = cluster["level"]
                cluster_key = str(cluster["cluster"])
                levels[level].add(cluster_key)
                results[cluster_key]["level"] = level
                results[cluster_key]["title"] = f"Cluster {cluster_key}"
                results[cluster_key]["nodes"].add(node_id)
                results[cluster_key]["edges"].update(
                    [tuple(sorted(e)) for e in this_node_edges]
                )
                results[cluster_key]["chunk_ids"].update(
                    node_data["source_id"].split(GRAPH_FIELD_SEP)
                )
                max_num_ids = max(max_num_ids, len(results[cluster_key]["chunk_ids"]))

        ordered_levels = sorted(levels.keys())
        for i, curr_level in enumerate(ordered_levels[:-1]):
            next_level = ordered_levels[i + 1]
            this_level_comms = levels[curr_level]
            next_level_comms = levels[next_level]
            # compute the sub-communities by nodes intersection
            for comm in this_level_comms:
                results[comm]["sub_communities"] = [
                    c
                    for c in next_level_comms
                    if results[c]["nodes"].issubset(results[comm]["nodes"])
                ]

        for k, v in results.items():
            v["edges"] = list(v["edges"])
            v["edges"] = [list(e) for e in v["edges"]]
            v["nodes"] = list(v["nodes"])
            v["chunk_ids"] = list(v["chunk_ids"])
            v["occurrence"] = len(v["chunk_ids"]) / max_num_ids
        return dict(results)

    def _cluster_data_to_subgraphs(self, cluster_data: dict[str, list[dict[str, str]]]):
        for node_id, clusters in cluster_data.items():
            self._graph.nodes[node_id]["clusters"] = json.dumps(clusters)

    async def _leiden_clustering(self):
        from graspologic.partition import hierarchical_leiden
        """
        It uses the hierarchical_leiden function from the graspologic library
        The Leiden algorithm is used in the HiRAG.ainsert method
        """
        graph = NetworkXStorage.stable_largest_connected_component(self._graph)
        community_mapping = hierarchical_leiden(
            graph,
            max_cluster_size=self.global_config["max_graph_cluster_size"],
            random_seed=self.global_config["graph_cluster_seed"],
        )

        node_communities: dict[str, list[dict[str, str]]] = defaultdict(list)
        __levels = defaultdict(set)
        for partition in community_mapping:
            level_key = partition.level
            cluster_id = partition.cluster
            node_communities[partition.node].append(
                {"level": level_key, "cluster": cluster_id}
            )
            __levels[level_key].add(cluster_id)
        node_communities = dict(node_communities)
        __levels = {k: len(v) for k, v in __levels.items()}
        logger.info(f"Each level has communities: {dict(__levels)}")
        self._cluster_data_to_subgraphs(node_communities)

    async def embed_nodes(self, algorithm: str) -> tuple[np.ndarray, list[str]]:
        if algorithm not in self._node_embed_algorithms:
            raise ValueError(f"Node embedding algorithm {algorithm} not supported")
        return await self._node_embed_algorithms[algorithm]()

    async def _node2vec_embed(self):
        from graspologic import embed

        embeddings, nodes = embed.node2vec_embed(
            self._graph,
            **self.global_config["node2vec_params"],
        )

        nodes_ids = [self._graph.nodes[node_id]["id"] for node_id in nodes]
        return embeddings, nodes_ids

    async def subgraph_edges(self, nodes: list) -> list:
        """get the edge list of the subgraph of the specified nodes"""
        if not nodes:
            return []
        
        subgraph = self._graph.subgraph(nodes)
        edges = []
        for edge in subgraph.edges(data=True):
            source, target, data = edge
            weight = data.get('weight', 0.0)
            edges.append((source, target, weight))
        return edges
        
    async def _kllm_clustering(self, entity_vdb=None, global_config=None):
        logger.info("\033[92m[K-LLM-Means] Starting Recursive Hierarchical Clustering...\033[0m")
        import numpy as np
        import concurrent.futures
        import asyncio
        from collections import defaultdict
        import sys
        import importlib.util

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
            future = asyncio.run_coroutine_threadsafe(use_emb_func(texts), loop)
            return np.array(future.result())

        kllm.llm_api = sync_llm_wrapper
        kllm.get_embeddings = sync_emb_wrapper

        # Initialize tracking dictionary for HiRAG schema
        node_communities = defaultdict(list)
        base_nodes = list(self._graph.nodes(data=True))

        # Level 0 Setup
        current_layer = []
        descriptions = []
        for node_id, data in base_nodes:
            desc = data.get("description", str(node_id))
            current_layer.append({
                "entity_name": node_id,
                "description": desc,
                "base_nodes": [node_id] # Track which base nodes belong to this lineage
            })
            descriptions.append(desc)

        # Initial Embeddings for Base Nodes
        embeddings = await use_emb_func(descriptions)
        for i, emb in enumerate(embeddings):
            current_layer[i]["embedding"] = emb

        level = 0
        # Recursive Pyramid Building
        while len(current_layer) > 1:
            n_samples = len(current_layer)
            # Reduce nodes by a factor of 10 for each level
            num_clusters = max(1, int(n_samples / 10))
            
            if num_clusters == n_samples or num_clusters == 0:
                break
                
            logger.info(f"[K-LLM-Means] Level {level}: Grouping {n_samples} entities into {num_clusters} clusters.")
            
            documents = [f"{n['entity_name']}: {n['description']}" for n in current_layer]
            text_features = np.array([n["embedding"] for n in current_layer])
            
            with concurrent.futures.ThreadPoolExecutor() as pool:
                cluster_assignments, final_summaries, summary_embeddings, _, _, _ = await loop.run_in_executor(
                    pool,
                    lambda: kllm.kLLMmeans(
                        text_data=documents,
                        num_clusters=num_clusters,
                        text_features=text_features,
                        model=global_config.get("llm_model", "gemma4:e4b"),
                        emb_type=global_config.get("emb_type", "bge-m3"),
                        max_llm_iter=global_config.get("max_llm_iter", 3)
                    )
                )
                
            next_layer = []
            for cluster_idx in range(num_clusters):
                # 1. Find which entities from the current layer belong to this cluster
                member_indices = [i for i, c in enumerate(cluster_assignments) if c == cluster_idx]
                if not member_indices:
                    continue
                    
                cluster_name = f"KLLM_L{level}_C{cluster_idx}"
                
                # 2. Gather all the original base nodes that fall under this cluster lineage
                aggregated_base_nodes = []
                for idx in member_indices:
                    aggregated_base_nodes.extend(current_layer[idx]["base_nodes"])
                    
                # 3. Map to HiRAG's native node_communities dict
                for base_node in aggregated_base_nodes:
                    node_communities[base_node].append({
                        "level": level,
                        "cluster": cluster_name
                    })
                    
                # 4. Prepare this cluster summary to become the entity for the next level up
                next_layer.append({
                    "entity_name": cluster_name,
                    "description": final_summaries[cluster_idx],
                    "embedding": summary_embeddings[cluster_idx],
                    "base_nodes": aggregated_base_nodes
                })
                
            current_layer = next_layer
            level += 1

        # Push the finalized hierarchical assignments to NetworkX (replaces Leiden's job)
        self._cluster_data_to_subgraphs(dict(node_communities))
        logger.info(f"\033[92m[K-LLM-Means] Successfully orchestrated {level} hierarchical levels!\033[0m")
