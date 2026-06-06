import re
import json
import asyncio
import tiktoken
import networkx as nx
import numpy as np
import time
import logging
from contextlib import contextmanager
from typing import Union
from collections import Counter, defaultdict
from ._splitter import SeparatorSplitter
from ._utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    decode_tokens_by_tiktoken,
    encode_string_by_tiktoken,
    is_float_regex,
    list_of_list_to_csv,
    pack_user_ass_to_openai_messages,
    split_string_by_multi_markers,
    truncate_list_by_token_size,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    SingleCommunitySchema,
    CommunitySchema,
    TextChunkSchema,
    QueryParam,
)
from .prompt import GRAPH_FIELD_SEP, PROMPTS
from ._cluster_utils import Hierarchical_Clustering
from ._summary_centroids import summary_centroids



@contextmanager
def timer():
    start_time = time.perf_counter()
    try:
        yield
    finally:
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        logging.info(f"\033[94m[Retrieval Time: {elapsed_time:.6f} seconds]\033[0m")


def chunking_by_token_size(
    tokens_list: list[list[int]],
    doc_keys,
    tiktoken_model,
    overlap_token_size=128,
    max_token_size=1024,
):
  # tokenizer
    results = []
    for index, tokens in enumerate(tokens_list):
        chunk_token = []
        lengths = []
        for start in range(0, len(tokens), max_token_size - overlap_token_size):

            chunk_token.append(tokens[start : start + max_token_size])
            lengths.append(min(max_token_size, len(tokens) - start))

        # here somehow tricky, since the whole chunk tokens is list[list[list[int]]] for corpus(doc(chunk)),so it can't be decode entirely
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        for i, chunk in enumerate(chunk_token):

            results.append(
                {
                    "tokens": lengths[i],
                    "content": chunk.strip(),
                    "chunk_order_index": i,
                    "full_doc_id": doc_keys[index],
                }
            )
    return results


def chunking_by_seperators(
    tokens_list: list[list[int]],
    doc_keys,
    tiktoken_model,
    overlap_token_size=128,
    max_token_size=1024,
):

    splitter = SeparatorSplitter(
        separators=[
            tiktoken_model.encode(s) for s in PROMPTS["default_text_separator"]
        ],
        chunk_size=max_token_size,
        chunk_overlap=overlap_token_size,
    )
    results = []
    for index, tokens in enumerate(tokens_list):
        chunk_token = splitter.split_tokens(tokens)
        lengths = [len(c) for c in chunk_token]

        # here somehow tricky, since the whole chunk tokens is list[list[list[int]]] for corpus(doc(chunk)),so it can't be decode entirely
        chunk_token = tiktoken_model.decode_batch(chunk_token)
        for i, chunk in enumerate(chunk_token):

            results.append(
                {
                    "tokens": lengths[i],
                    "content": chunk.strip(),
                    "chunk_order_index": i,
                    "full_doc_id": doc_keys[index],
                }
            )

    return results



def get_chunks(new_docs, chunk_func=chunking_by_token_size, chunk_limit=None, **chunk_func_params):
    """
    Convert documents to chunks, with optional chunk_limit to restrict number of chunks returned (for testing/debug).
    """
    inserting_chunks = {}

    new_docs_list = list(new_docs.items())
    docs = [new_doc[1]["content"] for new_doc in new_docs_list]
    doc_keys = [new_doc[0] for new_doc in new_docs_list]

    ENCODER = tiktoken.encoding_for_model("gpt-4o")
    tokens = ENCODER.encode_batch(docs, num_threads=16)
    chunks = chunk_func(
        tokens, doc_keys=doc_keys, tiktoken_model=ENCODER, **chunk_func_params
    )

    if chunk_limit is not None:
        chunks = chunks[:chunk_limit]

    for chunk in chunks:
        inserting_chunks.update(
            {compute_mdhash_id(chunk["content"], prefix="chunk-"): chunk}
        )

    return inserting_chunks


async def _handle_entity_relation_summary(
    entity_or_relation_name: str,
    description: str,
    global_config: dict,
) -> str:
    """Summarize the entity or relation description,is used during entity extraction and when merging nodes or edges in the knowledge graph

    Args:
        entity_or_relation_name: entity or relation name
        description: description
        global_config: global configuration
    """
    use_llm_func: callable = global_config["cheap_model_func"]
    llm_max_tokens = global_config["cheap_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_summary_to_max_tokens"]

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_entity_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_or_relation_name,
        description_list=use_description.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_or_relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    return summary


async def _handle_single_entity_extraction(record_attributes: list[str], chunk_key: str):
    # Normalize the tag (remove quotes and lowercase)
    if not record_attributes:
        return None
        
    tag = record_attributes[0].strip('"').lower()
    
    # Flexibility for local LLM formatting errors
    if tag != "entity" or len(record_attributes) < 4:
        return None
    
    entity_name = clean_str(record_attributes[1].upper())
    if not entity_name.strip():
        return None
        
    return dict(
        entity_name=entity_name,
        entity_type=clean_str(record_attributes[2].upper()),
        description=clean_str(record_attributes[3]),
        source_id=chunk_key,
    )


async def _handle_single_relationship_extraction(
    record_attributes: list[str],
    chunk_key: str,
):
    if not record_attributes:
        return None

    # 1. Bulletproof tag check (ignores quotes, spaces, and casing)
    tag = record_attributes[0].strip(' "\'').lower()
    if tag != "relationship" or len(record_attributes) < 4:
        return None

    # 2. Strip rogue delimiter hallucinations (like > or |) from the ends of strings
    source = clean_str(record_attributes[1].strip(' >|"\')')).upper()
    target = clean_str(record_attributes[2].strip(' >|"\')')).upper()
    edge_description = clean_str(record_attributes[3].strip(' >|"\')'))
    edge_source_id = chunk_key
    
    # 3. Safely handle the weight in case the LLM forgets to output it
    weight = 1.0
    if len(record_attributes) >= 5:
        # Strip trailing parenthesis and quotes just in case
        weight_str = record_attributes[-1].strip(' >|"\')') 
        if is_float_regex(weight_str):
            weight = float(weight_str)

    return dict(
        src_id=source,
        tgt_id=target,
        weight=weight,
        description=edge_description,
        source_id=edge_source_id,
    )



async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knwoledge_graph_inst: BaseGraphStorage,
    global_config: dict,
):
    already_entitiy_types = []
    already_source_ids = []
    already_description = []

    already_node = await knwoledge_graph_inst.get_node(entity_name)
    if already_node is not None:                                            # already exist
        already_entitiy_types.append(already_node["entity_type"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_node["description"])

    entity_type = sorted(
        Counter(
            [dp["entity_type"] for dp in nodes_data] + already_entitiy_types
        ).items(),
        key=lambda x: x[1],
        reverse=True,
    )[0][0]
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in nodes_data] + already_description))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in nodes_data] + already_source_ids)
    )
    description = await _handle_entity_relation_summary(
        entity_name, description, global_config
    )
    node_data = dict(
        entity_type=entity_type,
        description=description,
        source_id=source_id,
    )
    await knwoledge_graph_inst.upsert_node(
        entity_name,
        node_data=node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data


async def _merge_edges_then_upsert(
    src_id: str,
    tgt_id: str,
    edges_data: list[dict],
    knwoledge_graph_inst: BaseGraphStorage,
    global_config: dict,
):
    already_weights = []
    already_source_ids = []
    already_description = []
    already_order = []
    if await knwoledge_graph_inst.has_edge(src_id, tgt_id):
        already_edge = await knwoledge_graph_inst.get_edge(src_id, tgt_id)
        already_weights.append(already_edge["weight"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_edge["description"])
        already_order.append(already_edge.get("order", 1))

    order = min([dp.get("order", 1) for dp in edges_data] + already_order)
    weight = sum([dp["weight"] for dp in edges_data] + already_weights)
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in edges_data] + already_description))
    )
    source_id = GRAPH_FIELD_SEP.join(
        set([dp["source_id"] for dp in edges_data] + already_source_ids)
    )
    for need_insert_id in [src_id, tgt_id]:
        if not (await knwoledge_graph_inst.has_node(need_insert_id)):
            await knwoledge_graph_inst.upsert_node(
                need_insert_id,
                node_data={
                    "source_id": source_id,
                    "description": description,
                    "entity_type": '"UNKNOWN"',
                },
            )
    description = await _handle_entity_relation_summary(
        (src_id, tgt_id), description, global_config
    )
    await knwoledge_graph_inst.upsert_edge(
        src_id,
        tgt_id,
        edge_data=dict(
            weight=weight, description=description, source_id=source_id, order=order
        ),
    )
import os
import math
import pickle
import asyncio
import logging
import numpy as np
from collections import defaultdict, Counter
from typing import Any, Union

logger = logging.getLogger(__name__)

class CheckpointManager:
    def __init__(self, checkpoint_file: str = "hirag_checkpoint.pkl"):
        self.checkpoint_file = checkpoint_file

    def load(self) -> dict:
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                logger.error(f"Failed to load checkpoint: {e}")
        return {}

    def save(self, data: dict):
        try:
            with open(self.checkpoint_file, "wb") as f:
                pickle.dump(data, f)
            logger.info(f"Checkpoint saved to {self.checkpoint_file}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def clear(self):
        if os.path.exists(self.checkpoint_file):
            os.remove(self.checkpoint_file)
            

async def extract_hierarchical_entities(
    chunks: dict[str, Any],
    knowledge_graph_inst: Any,
    entity_vdb: Any,
    global_config: dict,
) -> Union[Any, None]:
    logger.info("[HiRAG] === extract_hierarchical_entities: start (With Checkpoints) ===")
    
    cp_manager = CheckpointManager(global_config.get("checkpoint_path", "hierarchical_extraction_state.pkl"))
    state = cp_manager.load()

    if not state:
        state = {
            "step": "ENTITY_EXTRACTION",
            "last_batch_idx": 0,
            "entity_results": [],
            "context_entities": {},
            "all_entities": {},
            "relation_results": [],
            "embeddings_done": False
        }
        
    use_llm_func = global_config["best_model_func"]
    ordered_chunks = list(chunks.items())
    llm_max_tokens = global_config.get("best_model_max_token_size", 4096)
    BATCH_SIZE = 8
    SAVE_INTERVAL = 5
    total_batches = math.ceil(len(ordered_chunks) / BATCH_SIZE)

    entity_extract_prompt = PROMPTS["hi_entity_extraction"]
    relation_extract_prompt = PROMPTS["hi_relation_extraction"]
    
    context_base_entity = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        entity_types=",".join(PROMPTS["META_ENTITY_TYPES"])
    )

    # ---------------------------------------------------------
    # STEP 1: ENTITY EXTRACTION
    # ---------------------------------------------------------
    if state.get("step") == "ENTITY_EXTRACTION":
        logger.info(f"[HiRAG] Starting/Resuming Entity Extraction from batch {state.get('last_batch_idx', 0)//BATCH_SIZE}")
        
        for i in range(state.get("last_batch_idx", 0), len(ordered_chunks), BATCH_SIZE):
            current_batch_num = (i // BATCH_SIZE) + 1
            batch_slice = ordered_chunks[i : i + BATCH_SIZE]
            batch_prompts = []
            batch_keys = []
            
            for chunk_key, chunk_dp in batch_slice:
                content = chunk_dp["content"]
                hint_prompt = entity_extract_prompt.format(**context_base_entity, input_text=content)
                if not hint_prompt.strip().endswith("Output:"):
                    hint_prompt += "\n#############\nOutput:\n"
                batch_prompts.append(hint_prompt)
                batch_keys.append(chunk_key)

            logger.info(f"[HiRAG] >>> START Entity Batch {current_batch_num}/{total_batches}")
            try:
                batch_results = await asyncio.wait_for(
                    use_llm_func(batch_prompts, max_tokens=llm_max_tokens, force_start='("entity"<|>'),
                    timeout=550
                )
            except asyncio.TimeoutError:
                logger.error(f"[TIMEOUT] Batch {current_batch_num} stuck. Skipping.")
                batch_results = [""] * len(batch_prompts)
            logger.info(f"[HiRAG] <<< END Entity Batch {current_batch_num}/{total_batches}")
            
            for final_result, chunk_key in zip(batch_results, batch_keys):
                records = split_string_by_multi_markers(
                    final_result,
                    [context_base_entity["record_delimiter"], context_base_entity["completion_delimiter"]],
                )
                
                chunk_nodes = defaultdict(list)
                chunk_edges = defaultdict(list)
                
                for record in records:
                    cleaned_record = record.strip("() \n`\"':/|").replace("<|>>", "<|>").replace("<<|>", "<|>")
                    if not cleaned_record: continue
                    record_attributes = split_string_by_multi_markers(cleaned_record, [context_base_entity["tuple_delimiter"]])
                    
                    if_entities = await _handle_single_entity_extraction(record_attributes, chunk_key)
                    if if_entities is not None:
                        chunk_nodes[if_entities["entity_name"]].append(if_entities)
                        continue
                        
                    if_relation = await _handle_single_relationship_extraction(record_attributes, chunk_key)
                    if if_relation is not None:
                        chunk_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(if_relation)
                
                state["entity_results"].append((dict(chunk_nodes), dict(chunk_edges)))
                state["context_entities"][chunk_key] = list(chunk_nodes.keys())
                for k, v in chunk_nodes.items():
                    state["all_entities"][k] = v[0]

            state["last_batch_idx"] = i + BATCH_SIZE
            if current_batch_num % SAVE_INTERVAL == 0 or current_batch_num == total_batches:
                cp_manager.save(state)

        state["step"] = "EMBEDDINGS"
        state["last_batch_idx"] = 0
        cp_manager.save(state)

    # ---------------------------------------------------------
    # STEP 2: EMBEDDINGS
    # ---------------------------------------------------------
    if state.get("step") == "EMBEDDINGS" and not state.get("embeddings_done", False):
        logger.info("[HiRAG] Computing Embeddings...")
        all_entities = state.get("all_entities", {})
        entity_descriptions = [v["description"] for k, v in all_entities.items()]
        entity_sequence_embeddings = []
        
        if entity_descriptions:
            emb_batch_size = 256
            for i in range(0, len(entity_descriptions), emb_batch_size):
                batch = entity_descriptions[i : i + emb_batch_size]
                result = await entity_vdb.embedding_func(batch)
                entity_sequence_embeddings.extend(result)
            
            for (k, v), x in zip(all_entities.items(), entity_sequence_embeddings):
                v["embedding"] = x
                all_entities[k] = v
        
        state["all_entities"] = all_entities
        state["embeddings_done"] = True
        state["step"] = "RELATION_EXTRACTION"
        state["last_batch_idx"] = 0
        cp_manager.save(state)

    # ---------------------------------------------------------
    # STEP 3: RELATION EXTRACTION
    # ---------------------------------------------------------
    if state.get("step") == "RELATION_EXTRACTION":
        logger.info(f"[HiRAG] Starting Relation Extraction from batch {state.get('last_batch_idx', 0)//BATCH_SIZE}")
        
        # Ensure relation_results list exists
        if "relation_results" not in state:
            state["relation_results"] = []
            
        for i in range(state.get("last_batch_idx", 0), len(ordered_chunks), BATCH_SIZE):
            current_batch_num = (i // BATCH_SIZE) + 1
            batch_slice = ordered_chunks[i : i + BATCH_SIZE]
            batch_prompts = []
            batch_keys = []

            for chunk_key, chunk_dp in batch_slice:
                entities = state.get("context_entities", {}).get(chunk_key, [])
                context_base_relation = dict(
                    tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
                    record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
                    completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
                    entities=",".join(entities)
                )
                content = chunk_dp["content"]
                hint_prompt = relation_extract_prompt.format(**context_base_relation, input_text=content)
                if not hint_prompt.strip().endswith("Output:"):
                    hint_prompt += "\n#############\nOutput:\n"
                batch_prompts.append(hint_prompt)
                batch_keys.append(chunk_key)

            try:
                batch_results = await use_llm_func(batch_prompts, max_tokens=llm_max_tokens)
            except TypeError:
                batch_results = await use_llm_func(batch_prompts)
                
            for final_result, chunk_key in zip(batch_results, batch_keys):
                records = split_string_by_multi_markers(
                    final_result,
                    [PROMPTS["DEFAULT_RECORD_DELIMITER"], PROMPTS["DEFAULT_COMPLETION_DELIMITER"]],
                )
                chunk_nodes = defaultdict(list)
                chunk_edges = defaultdict(list)
                for record in records:
                    cleaned_record = record.strip("() \n`\"'")
                    if not cleaned_record: continue
                    record_attributes = split_string_by_multi_markers(cleaned_record, [PROMPTS["DEFAULT_TUPLE_DELIMITER"]])
                    
                    if_entities = await _handle_single_entity_extraction(record_attributes, chunk_key)
                    if if_entities:
                        chunk_nodes[if_entities["entity_name"]].append(if_entities)
                        continue
                    if_relation = await _handle_single_relationship_extraction(record_attributes, chunk_key)
                    if if_relation:
                        chunk_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(if_relation)
                
                state["relation_results"].append((dict(chunk_nodes), dict(chunk_edges)))

            state["last_batch_idx"] = i + BATCH_SIZE
            if current_batch_num % SAVE_INTERVAL == 0 or current_batch_num == total_batches:
                cp_manager.save(state)

        state["step"] = "STORAGE"
        cp_manager.save(state)
        
    # ---------------------------------------------------------
    # STEP 4: STORAGE (Node resolution and Graph Upsert)
    # ---------------------------------------------------------
    state["step"] = "STORAGE"
    if state.get("step") == "STORAGE":
        logger.info("[HiRAG] Finalizing: Formatting Base Entities and Preparing Batch Merges...")

        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)

        # 1. Aggregate all extracted base nodes and base edges safely
        entity_res = state.get("entity_results", [])
        relation_res = state.get("relation_results", [])
        
        for res_nodes, res_edges in entity_res + relation_res:
            for k, v in res_nodes.items(): 
                maybe_nodes[k].extend(v)
            for k, v in res_edges.items(): 
                maybe_edges[tuple(sorted(k))].extend(v)

        if not maybe_nodes:
            logger.warning("[HiRAG] WARNING: 'maybe_nodes' is empty. Ensure extraction steps succeeded.")
        
        nodes_to_process = []
        summary_prompts = []
        summary_map = [] 
        
        for entity_name, nodes_data in maybe_nodes.items():
            already_entitiy_types = []
            already_source_ids = []
            already_description = []
        
            already_node = await knowledge_graph_inst.get_node(entity_name)
            if already_node is not None:
                already_entitiy_types.append(already_node["entity_type"])
                already_source_ids.extend(split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP]))
                already_description.append(already_node["description"])
        
            entity_type = sorted(Counter([dp["entity_type"] for dp in nodes_data] + already_entitiy_types).items(),key=lambda x: x[1], reverse=True)[0][0]
            combined_description = GRAPH_FIELD_SEP.join(sorted(set([dp["description"] for dp in nodes_data] + already_description)))
            source_id = GRAPH_FIELD_SEP.join(set([dp["source_id"] for dp in nodes_data] + already_source_ids))
        
            summary_max_tokens = global_config["entity_summary_to_max_tokens"]
            tiktoken_model_name = global_config["tiktoken_model_name"]
            tokens = encode_string_by_tiktoken(combined_description, model_name=tiktoken_model_name)
        
            node_info = {
                "entity_name": entity_name,
                "entity_type": entity_type,
                "description": combined_description,
                "source_id": source_id,
                "needs_summary": len(tokens) >= summary_max_tokens
            }
        
            if node_info["needs_summary"]:
                prompt_template = PROMPTS["summarize_entity_descriptions"]
                llm_max_tokens = global_config["cheap_model_max_token_size"]
                use_description = decode_tokens_by_tiktoken(tokens[:llm_max_tokens], model_name=tiktoken_model_name)
        
                context_base = dict(
                    entity_name=entity_name,
                    description_list=use_description.split(GRAPH_FIELD_SEP),
                )
        
                summary_prompts.append(prompt_template.format(**context_base))
                summary_map.append(len(nodes_to_process))
        
            nodes_to_process.append(node_info)
        
        if summary_prompts:
            logger.info(f"[HiRAG] Summarizing {len(summary_prompts)} entities in batch...")
            cheap_model_func = global_config["cheap_model_func"]
            summary_max_tokens = global_config["entity_summary_to_max_tokens"]
            summaries = await cheap_model_func(summary_prompts, max_tokens=summary_max_tokens)
            
            if isinstance(summaries, str): summaries = [summaries]
            for summary_text, node_idx in zip(summaries, summary_map):
                nodes_to_process[node_idx]["description"] = summary_text
                
        all_entities_data = []
        
        for info in nodes_to_process:
            node_data = {
                "entity_type": info["entity_type"],
                "description": info["description"],
                "source_id": info["source_id"]
            }
        
            await knowledge_graph_inst.upsert_node(info["entity_name"], node_data=node_data)
            node_data["entity_name"] = info["entity_name"]
            all_entities_data.append(node_data)
        
        for k_str, v in maybe_edges.items():
            if isinstance(k_str, tuple):
                k = k_str
            else:
                k = eval(k_str) 
            await _merge_edges_then_upsert(k[0], k[1], v, knowledge_graph_inst, global_config)
        
        if entity_vdb is not None and all_entities_data:
            data_for_vdb = {
                compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                    "content": f"{dp['entity_name']}: {dp['description']}",
                    "entity_name": dp["entity_name"],
                } for dp in all_entities_data
            }
            await entity_vdb.upsert(data_for_vdb)
        
        state["step"] = "COMPLETE"
        cp_manager.save(state)
        logger.info("=== HiRAG PROCESS COMPLETE ===")
        
    return knowledge_graph_inst
        
async def extract_entities(
    chunks: dict[str, TextChunkSchema],
    knwoledge_graph_inst: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    global_config: dict,
) -> Union[BaseGraphStorage, None]:
    use_llm_func: callable = global_config["best_model_func"]
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]

    ordered_chunks = list(chunks.items())                       # chunks

    entity_extract_prompt = PROMPTS["entity_extraction"]        # give 3 examples in the prompt context
    context_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        entity_types=",".join(PROMPTS["DEFAULT_ENTITY_TYPES"]),
    )
    continue_prompt = PROMPTS["entiti_continue_extraction"]     # means low quality in the last extraction
    if_loop_prompt = PROMPTS["entiti_if_loop_extraction"]       # judge if there are still entities still need to be extracted

    already_processed = 0
    already_entities = 0
    already_relations = 0

    logger.info(f"[DEBUG-TRACE] Starting extract_entities with {len(ordered_chunks)} chunks.")

    async def _process_single_content(chunk_key_dp: tuple[str, TextChunkSchema]):           # for each chunk, run the func
        nonlocal already_processed, already_entities, already_relations
        chunk_key = chunk_key_dp[0]
        chunk_dp = chunk_key_dp[1]
        content = chunk_dp["content"]
        hint_prompt = entity_extract_prompt.format(**context_base, input_text=content)      # fill in the parameter
        
        # Ensure max_tokens is passed to prevent premature truncation
        llm_max_tokens = global_config.get("best_model_max_token_size", 2048)
        try:
            final_result = await use_llm_func(hint_prompt, max_tokens=llm_max_tokens)
        except TypeError:
            # Fallback if use_llm_func doesn't natively accept max_tokens as a kwarg here
            final_result = await use_llm_func(hint_prompt)                                      

        logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Raw LLM Output:\n{final_result}\n---")

        # check if need gleaning
        history = pack_user_ass_to_openai_messages(hint_prompt, final_result)               # set as history
        if_loop_result: str = await use_llm_func(
            if_loop_prompt, history_messages=history
        )
        if_loop_result = if_loop_result.strip().strip('"').strip("'").lower()
        if if_loop_result == "yes":
            logger.info(f"\033[91m[Found Missed Entities, Gleaning {entity_extract_max_gleaning} times]\033[0m")
            for now_glean_index in range(entity_extract_max_gleaning):
                glean_result = await use_llm_func(continue_prompt, history_messages=history)
                history += pack_user_ass_to_openai_messages(continue_prompt, glean_result)      # add to history
                final_result += glean_result
                if now_glean_index == entity_extract_max_gleaning - 1:
                    break
                if_loop_result: str = await use_llm_func(                                       # judge if we still need the next iteration
                    if_loop_prompt, history_messages=history
                )
                if_loop_result = if_loop_result.strip().strip('"').strip("'").lower()
                if if_loop_result != "yes":
                    break
        else:
            logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - No gleaning needed.")

        records = split_string_by_multi_markers(                                            # split entities from result --> list of entities
            final_result,
            [context_base["record_delimiter"], context_base["completion_delimiter"]],
        )

        logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Split into {len(records)} potential records.")

        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        
        for i, record in enumerate(records):
            logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Processing Record {i}: {record}")
            
            # Replaced strict regex with robust stripping
            cleaned_record = record.strip("() \n`\"'")
            if not cleaned_record:
                logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Record {i} is empty after stripping. Skipping.")
                continue

            logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Record {i} after cleaning: {cleaned_record}")

            record_attributes = split_string_by_multi_markers(          # split entity
                cleaned_record, [context_base["tuple_delimiter"]]
            )
            
            logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Record {i} attributes: {record_attributes}")

            if_entities = await _handle_single_entity_extraction(       # get the name, type, desc, source_id of entity--> dict
                record_attributes, chunk_key
            )
            
            if if_entities is not None:
                logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Successfully extracted entity: {if_entities['entity_name']}")
                maybe_nodes[if_entities["entity_name"]].append(if_entities)
                continue

            if_relation = await _handle_single_relationship_extraction(
                record_attributes, chunk_key
            )
            if if_relation is not None:
                logger.debug(f"[DEBUG-TRACE] Chunk {chunk_key} - Successfully extracted relation: {if_relation['src_id']} -> {if_relation['tgt_id']}")
                maybe_edges[(if_relation["src_id"], if_relation["tgt_id"])].append(
                    if_relation
                )
                
            if if_entities is None and if_relation is None:
                logger.warning(f"[DEBUG-TRACE] Chunk {chunk_key} - Record {i} failed BOTH entity and relation extraction. Attributes: {record_attributes}")

        already_processed += 1                                      # already processed chunks
        already_entities += len(maybe_nodes)
        already_relations += len(maybe_edges)
        now_ticks = PROMPTS["process_tickers"][                     # for visualization
            already_processed % len(PROMPTS["process_tickers"])
        ]
        print(
            f"{now_ticks} Processed {already_processed}({already_processed*100//len(ordered_chunks)}%) chunks,  {already_entities} entities(duplicated), {already_relations} relations(duplicated)\r",
            end="",
            flush=True,
        )
        return dict(maybe_nodes), dict(maybe_edges)

    # use_llm_func is wrapped in ascynio.Semaphore, limiting max_async callings
    results = await asyncio.gather(
        *[_process_single_content(c) for c in ordered_chunks]
    )
    print()  # clear the progress bar
    
    logger.info(f"[DEBUG-TRACE] Async gather complete. Found {sum(len(n) for n, _ in results)} raw entity dicts and {sum(len(e) for _, e in results)} raw edge dicts.")
    
    maybe_nodes = defaultdict(list)                     # for all chunks
    maybe_edges = defaultdict(list)
    for m_nodes, m_edges in results:
        for k, v in m_nodes.items():
            maybe_nodes[k].extend(v)
        for k, v in m_edges.items():
            # it's undirected graph
            maybe_edges[tuple(sorted(k))].extend(v)
            
    all_entities_data = await asyncio.gather(           # store the nodes
        *[
            _merge_nodes_then_upsert(k, v, knwoledge_graph_inst, global_config)
            for k, v in maybe_nodes.items()
        ]
    )
    await asyncio.gather(                               # store the edges
        *[
            _merge_edges_then_upsert(k[0], k[1], v, knwoledge_graph_inst, global_config)
            for k, v in maybe_edges.items()
        ]
    )
    
    if not len(all_entities_data):
        logger.warning("Didn't extract any entities, maybe your LLM is not working")
        return None
        
    if entity_vdb is not None:
        data_for_vdb = {                                # key is the md5 hash of the entity name string
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                "content": dp["entity_name"] + dp["description"],   # entity name and description construct the content
                "entity_name": dp["entity_name"],
            }
            for dp in all_entities_data
        }
        await entity_vdb.upsert(data_for_vdb)
    return knwoledge_graph_inst

def _pack_single_community_by_sub_communities(
    community: SingleCommunitySchema,
    max_token_size: int,
    already_reports: dict[str, CommunitySchema],
) -> tuple[str, int]:
    # TODO
    all_sub_communities = [
        already_reports[k] for k in community["sub_communities"] if k in already_reports
    ]
    all_sub_communities = sorted(
        all_sub_communities, key=lambda x: x["occurrence"], reverse=True
    )
    may_trun_all_sub_communities = truncate_list_by_token_size(
        all_sub_communities,
        key=lambda x: x["report_string"],
        max_token_size=max_token_size,
    )
    sub_fields = ["id", "report", "rating", "importance"]
    sub_communities_describe = list_of_list_to_csv(
        [sub_fields]
        + [
            [
                i,
                c["report_string"],
                c["report_json"].get("rating", -1),
                c["occurrence"],
            ]
            for i, c in enumerate(may_trun_all_sub_communities)
        ]
    )
    already_nodes = []
    already_edges = []
    for c in may_trun_all_sub_communities:
        already_nodes.extend(c["nodes"])
        already_edges.extend([tuple(e) for e in c["edges"]])
    return (
        sub_communities_describe,
        len(encode_string_by_tiktoken(sub_communities_describe)),
        set(already_nodes),
        set(already_edges),
    )


async def _pack_single_community_describe(
    knwoledge_graph_inst: BaseGraphStorage,
    community: SingleCommunitySchema,
    max_token_size: int = 12000,
    already_reports: dict[str, CommunitySchema] = {},
    global_config: dict = {},
) -> str:
    nodes_in_order = sorted(community["nodes"])
    edges_in_order = sorted(community["edges"], key=lambda x: x[0] + x[1])

    nodes_data = await asyncio.gather(
        *[knwoledge_graph_inst.get_node(n) for n in nodes_in_order]
    )
    edges_data = await asyncio.gather(
        *[knwoledge_graph_inst.get_edge(src, tgt) for src, tgt in edges_in_order]
    )
    node_fields = ["id", "entity", "type", "description", "degree"]
    edge_fields = ["id", "source", "target", "description", "rank"]
    nodes_list_data = [
        [
            i,
            node_name,
            node_data.get("entity_type", "UNKNOWN"),
            node_data.get("description", "UNKNOWN"),
            await knwoledge_graph_inst.node_degree(node_name),
        ]
        for i, (node_name, node_data) in enumerate(zip(nodes_in_order, nodes_data))
    ]
    nodes_list_data = sorted(nodes_list_data, key=lambda x: x[-1], reverse=True)
    nodes_may_truncate_list_data = truncate_list_by_token_size(
        nodes_list_data, key=lambda x: x[3], max_token_size=max_token_size // 2
    )
    edges_list_data = [
        [
            i,
            edge_name[0],
            edge_name[1],
            edge_data.get("description", "UNKNOWN"),
            await knwoledge_graph_inst.edge_degree(*edge_name),
        ]
        for i, (edge_name, edge_data) in enumerate(zip(edges_in_order, edges_data))
    ]
    edges_list_data = sorted(edges_list_data, key=lambda x: x[-1], reverse=True)
    edges_may_truncate_list_data = truncate_list_by_token_size(
        edges_list_data, key=lambda x: x[3], max_token_size=max_token_size // 2
    )

    truncated = len(nodes_list_data) > len(nodes_may_truncate_list_data) or len(
        edges_list_data
    ) > len(edges_may_truncate_list_data)

    # If context is exceed the limit and have sub-communities:
    report_describe = ""
    need_to_use_sub_communities = (
        truncated and len(community["sub_communities"]) and len(already_reports)
    )
    force_to_use_sub_communities = global_config["addon_params"].get(
        "force_to_use_sub_communities", False
    )
    if need_to_use_sub_communities or force_to_use_sub_communities:
        logger.debug(
            f"Community {community['title']} exceeds the limit or you set force_to_use_sub_communities to True, using its sub-communities"
        )
        report_describe, report_size, contain_nodes, contain_edges = (
            _pack_single_community_by_sub_communities(
                community, max_token_size, already_reports
            )
        )
        report_exclude_nodes_list_data = [
            n for n in nodes_list_data if n[1] not in contain_nodes
        ]
        report_include_nodes_list_data = [
            n for n in nodes_list_data if n[1] in contain_nodes
        ]
        report_exclude_edges_list_data = [
            e for e in edges_list_data if (e[1], e[2]) not in contain_edges
        ]
        report_include_edges_list_data = [
            e for e in edges_list_data if (e[1], e[2]) in contain_edges
        ]
        # if report size is bigger than max_token_size, nodes and edges are []
        nodes_may_truncate_list_data = truncate_list_by_token_size(
            report_exclude_nodes_list_data + report_include_nodes_list_data,
            key=lambda x: x[3],
            max_token_size=(max_token_size - report_size) // 2,
        )
        edges_may_truncate_list_data = truncate_list_by_token_size(
            report_exclude_edges_list_data + report_include_edges_list_data,
            key=lambda x: x[3],
            max_token_size=(max_token_size - report_size) // 2,
        )
    nodes_describe = list_of_list_to_csv([node_fields] + nodes_may_truncate_list_data)
    edges_describe = list_of_list_to_csv([edge_fields] + edges_may_truncate_list_data)
    return f"""-----Reports-----
```csv
{report_describe}
```
-----Entities-----
```csv
{nodes_describe}
```
-----Relationships-----
```csv
{edges_describe}
```"""

import asyncio
import logging

logger = logging.getLogger(__name__)

def _community_report_json_to_str(parsed_output: dict) -> str:
    """refer official graphrag: index/graph/extractors/community_reports"""
    title = parsed_output.get("title", "Report")
    summary = parsed_output.get("summary", "")
    findings = parsed_output.get("findings", [])

    def finding_summary(finding: dict):
        if isinstance(finding, str):
            return finding
        return finding.get("summary")

    def finding_explanation(finding: dict):
        if isinstance(finding, str):
            return ""
        return finding.get("explanation")

    report_sections = "\n\n".join(
        f"## {finding_summary(f)}\n\n{finding_explanation(f)}" for f in findings
    )
    return f"# {title}\n\n{summary}\n\n{report_sections}"


# async def generate_community_report(
#     community_report_kv, # BaseKVStorage[CommunitySchema]
#     knwoledge_graph_inst, # BaseGraphStorage
#     global_config: dict,
# ):
#     llm_extra_kwargs = global_config.get("special_community_report_llm_kwargs", {})
#     use_llm_func: callable = global_config["best_model_func"]
#     use_string_json_convert_func: callable = global_config[
#         "convert_response_to_json_func"
#     ]

#     community_report_prompt = PROMPTS["community_report"]

#     communities_schema = await knwoledge_graph_inst.community_schema()
#     community_keys, community_values = list(communities_schema.keys()), list(
#         communities_schema.values()
#     )
#     already_processed = 0

#     levels = sorted(set([c["level"] for c in community_values]), reverse=True)
#     logger.info(f"Generating by levels: {levels}")
#     community_datas = {}
    
#     # Define batch size for the GPU. 
#     # 8 is a solid baseline for a 4096 context window on most consumer/prosumer GPUs.
#     BATCH_SIZE = global_config.get("community_report_batch_size", 8)

#     for level in levels:
#         this_level_community_keys, this_level_community_values = zip(
#             *[
#                 (k, v)
#                 for k, v in zip(community_keys, community_values)
#                 if v["level"] == level
#             ]
#         )
        
#         # Step 1: Prepare all prompts for this level concurrently (Fast, no GPU needed)
#         async def _prepare_prompt(community):
#             describe = await _pack_single_community_describe(
#                 knwoledge_graph_inst,
#                 community,
#                 max_token_size=global_config["best_model_max_token_size"],
#                 already_reports=community_datas,
#                 global_config=global_config,
#             )
#             return community_report_prompt.format(input_text=describe)
            
#         level_prompts = await asyncio.gather(
#             *[_prepare_prompt(c) for c in this_level_community_values]
#         )
        
#         this_level_communities_reports = []
        
#         # Step 2: Send prompts to the GPU in discrete batches
#         for i in range(0, len(level_prompts), BATCH_SIZE):
#             batch_prompts = level_prompts[i : i + BATCH_SIZE]
            
#             try:
#                 # Passes a LIST of strings, triggering your hf_quantized_func batch logic
#                 batch_responses = await use_llm_func(batch_prompts, **llm_extra_kwargs)
#             except TypeError:
#                 batch_responses = await use_llm_func(batch_prompts)
                
#             # Failsafe: Ensure it's a list just in case the batch size was 1
#             if isinstance(batch_responses, str):
#                 batch_responses = [batch_responses]
                
#             # Process and parse the batch responses
#             for response in batch_responses:
#                 data = use_string_json_convert_func(response)
#                 this_level_communities_reports.append(data)
                
#                 already_processed += 1
#                 now_ticks = PROMPTS["process_tickers"][
#                     already_processed % len(PROMPTS["process_tickers"])
#                 ]
#                 print(
#                     f"{now_ticks} Processed {already_processed} communities\r",
#                     end="",
#                     flush=True,
#                 )

#         # Update the rolling context with the newly generated reports
#         community_datas.update(
#             {
#                 k: {
#                     "report_string": _community_report_json_to_str(r),
#                     "report_json": r,
#                     **v,
#                 }
#                 for k, r, v in zip(
#                     this_level_community_keys,
#                     this_level_communities_reports,
#                     this_level_community_values,
#                 )
#             }
#         )
        
#     print()  # clear the progress bar
#     await community_report_kv.upsert(community_datas)

import sys
import importlib.util
import numpy as np
import asyncio
import concurrent.futures

async def generate_community_report(
    community_report_kv,
    knwoledge_graph_inst,
    global_config: dict,
):
    report_engine = global_config.get("report_engine", "default")
    
    use_llm_func: callable = global_config["best_model_func"]
    use_string_json_convert_func: callable = global_config["convert_response_to_json_func"]
    community_report_prompt = PROMPTS["community_report"]
    
    loop = asyncio.get_running_loop()
    
    # ---------------------------------------------------------
    # 1. LOAD CUSTOM ENGINES IF REQUESTED
    # ---------------------------------------------------------
    if report_engine in ["kllm", "knlp"]:
        logger.info(f"\033[92m[Reporting] Initializing {report_engine.upper()} engine...\033[0m")
        KLLM_FILE_PATH = "/home/chalexand/projects/graph-rag/kllmMeans/kllm.py"
        spec = importlib.util.spec_from_file_location("kllm", KLLM_FILE_PATH)
        kllm = importlib.util.module_from_spec(spec)
        sys.modules["kllm"] = kllm
        spec.loader.exec_module(kllm)
        
        def sync_llm_wrapper(prompt_or_prompts, assistant_prompt, model=None, **kwargs):
            max_tokens = global_config.get("entity_summary_to_max_tokens", 500)
            if isinstance(prompt_or_prompts, list):
                GPU_BATCH_LIMIT = 30
                all_results = []
                for i in range(0, len(prompt_or_prompts), GPU_BATCH_LIMIT):
                    batch = prompt_or_prompts[i : i + GPU_BATCH_LIMIT]
                    future = asyncio.run_coroutine_threadsafe(use_llm_func(batch, max_tokens=max_tokens), loop)
                    all_results.extend(future.result())
                return all_results
            else:
                future = asyncio.run_coroutine_threadsafe(use_llm_func(prompt_or_prompts, max_tokens=max_tokens), loop)
                return future.result()

        kllm.llm_api = sync_llm_wrapper
        
        if report_engine == "knlp":
            use_emb_func = global_config["embedding_func"]
            def sync_emb_wrapper(texts, model=None, emb_type=None, instructor_prompt=""):
                emb_batch_size = 128
                all_embs = []
                for i in range(0, len(texts), emb_batch_size):
                    batch = texts[i : i + emb_batch_size]
                    future = asyncio.run_coroutine_threadsafe(use_emb_func(batch), loop)
                    all_embs.extend(future.result())
                return np.array(all_embs)
            kllm.get_embeddings = sync_emb_wrapper

    # ---------------------------------------------------------
    # 2. LOAD CHECKPOINT STATE
    # ---------------------------------------------------------
    state_file = os.path.join(global_config.get("working_dir", "."), f"report_checkpoint_{report_engine}.pkl")
    
    if os.path.exists(state_file):
        logger.info(f"\033[93m[Reporting] Resuming from checkpoint: {state_file}\033[0m")
        with open(state_file, "rb") as f:
            state = pickle.load(f)
        community_datas = state.get("community_datas", {})
        global_llm_call_count = state.get("global_llm_call_count", 0)
        already_processed = state.get("already_processed", 0)
    else:
        community_datas = {}
        global_llm_call_count = 0
        already_processed = 0

    # ---------------------------------------------------------
    # 3. PREPARE THE LEIDEN GRAPH DATA
    # ---------------------------------------------------------
    communities_schema = await knwoledge_graph_inst.community_schema()
    community_keys, community_values = list(communities_schema.keys()), list(communities_schema.values())

    levels = sorted(set([c["level"] for c in community_values]), reverse=True)
    logger.info(f"Generating reports for levels: {levels}")
    
    BATCH_SIZE = global_config.get("community_report_batch_size", 8)
    # Use larger chunks for custom engines to reduce overhead, standard batch for default
    CHUNK_SIZE = BATCH_SIZE if report_engine == "default" else 150 

    for level in levels:
        # Filter out communities that have already been processed in the checkpoint
        pending_keys = []
        pending_values = []
        for k, v in zip(community_keys, community_values):
            if v["level"] == level and k not in community_datas:
                pending_keys.append(k)
                pending_values.append(v)
                
        if not pending_keys:
            continue # Skip level if fully complete
            
        async def _prepare_describe(community):
            return await _pack_single_community_describe(
                knwoledge_graph_inst,
                community,
                max_token_size=global_config["best_model_max_token_size"],
                already_reports=community_datas,
                global_config=global_config,
            )
            
        level_descs = await asyncio.gather(*[_prepare_describe(c) for c in pending_values])
        
        # ---------------------------------------------------------
        # 4. ROUTE TO ENGINE & PROCESS IN CHUNKS
        # ---------------------------------------------------------
        for i in range(0, len(pending_keys), CHUNK_SIZE):
            b_keys = pending_keys[i : i + CHUNK_SIZE]
            b_values = pending_values[i : i + CHUNK_SIZE]
            b_descs = level_descs[i : i + CHUNK_SIZE]

            # --- PATH A: DEFAULT LLM ESSAY ---
            if report_engine == "default":
                global_llm_call_count += 1 # Tracking
                b_prompts = [community_report_prompt.format(input_text=desc) for desc in b_descs]
                try:
                    batch_responses = await use_llm_func(b_prompts, **global_config.get("special_community_report_llm_kwargs", {}))
                except TypeError:
                    batch_responses = await use_llm_func(b_prompts)
                    
                if isinstance(batch_responses, str): batch_responses = [batch_responses]
                    
                for k, response, v in zip(b_keys, batch_responses, b_values):
                    data = use_string_json_convert_func(response)
                    community_datas[k] = {
                        "report_string": _community_report_json_to_str(data),
                        "report_json": data,
                        **v,
                    }
                    already_processed += 1

            # --- PATH B: K-LLM-MEANS ---
            elif report_engine == "kllm":
                # KLLM batches internally by 30, so calculate equivalent API calls
                global_llm_call_count += (len(b_descs) + 29) // 30 
                
                clustered_texts_list = [[desc] for desc in b_descs]
                batch_responses = await loop.run_in_executor(
                    None,
                    lambda: kllm.summarize_clusters_batch(
                        clustered_texts_list, 
                        prompt_template="Write a comprehensive but concise summary paragraph representing the following community context:\n", 
                        text_type="", 
                        model=global_config.get("llm_model", "gemma4:e4b")
                    )
                )
                
                for k, response, v in zip(b_keys, batch_responses, b_values):
                    report_json = {
                        "title": f"Community {k}",
                        "summary": response,
                        "rating": 5.0,
                        "rating_explanation": "K-LLM-Means abstractive summary.",
                        "findings": [{"summary": "Community Context", "explanation": response}]
                    }
                    community_datas[k] = {
                        "report_string": f"# Community {k}\n\n{response}\n\n## Community Context\n\n{response}",
                        "report_json": report_json,
                        **v,
                    }
                    already_processed += 1

            # --- PATH C: K-NLP-MEANS ---
            elif report_engine == "knlp":
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    def _extract(desc):
                        return kllm.summarize_cluster(
                            [desc], prompt="", text_type="", 
                            model=global_config.get("nlp_method", "centroid"), 
                            summary_type="NLP", emb_type=global_config.get("emb_type", "bge-m3"), 
                            top_k=global_config.get("nlp_top_k", 5)
                        )
                    batch_responses = await loop.run_in_executor(
                        pool, lambda: list(pool.map(_extract, b_descs))
                    )
                
                for k, response, v in zip(b_keys, batch_responses, b_values):
                    summary_text = response if response else "No text extracted."
                    report_json = {
                        "title": f"Community {k}",
                        "summary": summary_text,
                        "rating": 5.0,
                        "rating_explanation": "K-NLP-Means extractive summary.",
                        "findings": [{"summary": "Extractive Grouping", "explanation": summary_text}]
                    }
                    community_datas[k] = {
                        "report_string": f"# Community {k}\n\n{summary_text}\n\n## Extractive Grouping\n\n{summary_text}",
                        "report_json": report_json,
                        **v,
                    }
                    already_processed += 1

            # ---------------------------------------------------------
            # 5. SAVE BATCH CHECKPOINT
            # ---------------------------------------------------------
            with open(state_file, "wb") as f:
                pickle.dump({
                    "community_datas": community_datas,
                    "global_llm_call_count": global_llm_call_count,
                    "already_processed": already_processed
                }, f)
            print(f"Processed {already_processed} communities\r", end="", flush=True)
            
    print() 
    await community_report_kv.upsert(community_datas)
    
    # Clean up checkpoint on final success
    if os.path.exists(state_file):
        os.remove(state_file)
        
    return global_llm_call_count # <--- Returns the final tally for the Benchmark
async def _find_most_related_community_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    community_reports: BaseKVStorage[CommunitySchema],
):
    related_communities = []
    for node_d in node_datas:
        if "clusters" not in node_d:
            continue
        related_communities.extend(json.loads(node_d["clusters"]))
    related_community_dup_keys = [
        str(dp["cluster"])
        for dp in related_communities
        if dp["level"] <= query_param.level
    ]
    related_community_keys_counts = dict(Counter(related_community_dup_keys))
    _related_community_datas = await asyncio.gather(        # get community reports
        *[community_reports.get_by_id(k) for k in related_community_keys_counts.keys()]
    )
    related_community_datas = {
        k: v
        for k, v in zip(related_community_keys_counts.keys(), _related_community_datas)
        if v is not None
    }
    related_community_keys = sorted(            # sort by ratings
        related_community_keys_counts.keys(),
        key=lambda k: (
            related_community_keys_counts[k],
            related_community_datas[k]["report_json"].get("rating", -1),
        ),
        reverse=True,
    )
    sorted_community_datas = [                  # community reports sorted by ratings
        related_community_datas[k] for k in related_community_keys
    ]

    use_community_reports = truncate_list_by_token_size(    # in case community reprot is longer than token limitation
        sorted_community_datas,
        key=lambda x: x["report_string"],
        max_token_size=query_param.max_token_for_community_report,
    )
    if query_param.community_single_one:
        use_community_reports = use_community_reports[:1]
    return use_community_reports


async def _find_most_related_text_unit_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_graph_inst: BaseGraphStorage,
):
    text_units = [      # the entities related to the retrieved entities
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in node_datas
    ]
    edges = await asyncio.gather(   # get relations related to the retrieved entities
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    )                               # where the source entities are the retrieved entities
    all_one_hop_nodes = set()       # find the one hop neighbors
    for this_edges in edges:
        if not this_edges:
            continue
        all_one_hop_nodes.update([e[1] for e in this_edges])
    all_one_hop_nodes = list(all_one_hop_nodes)
    all_one_hop_nodes_data = await asyncio.gather(  # get node information from storage
        *[knowledge_graph_inst.get_node(e) for e in all_one_hop_nodes]
    )
    all_one_hop_text_units_lookup = {               # find the text chunks of the 1-hop neighbors entities
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
        if v is not None
    }
    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
        for c_id in this_text_units:
            if c_id in all_text_units_lookup:
                continue
            relation_counts = 0
            for e in this_edges:
                if (
                    e[1] in all_one_hop_text_units_lookup
                    and c_id in all_one_hop_text_units_lookup[e[1]]
                ):
                    relation_counts += 1
            all_text_units_lookup[c_id] = {
                "data": await text_chunks_db.get_by_id(c_id),
                "order": index,
                "relation_counts": relation_counts,     # count of relations related to the chunk
            }
    if any([v is None for v in all_text_units_lookup.values()]):
        logger.warning("Text chunks are missing, maybe the storage is damaged")
    all_text_units = [
        {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
    ]
    all_text_units = sorted(        # sort by relation counts
        all_text_units, key=lambda x: (x["order"], -x["relation_counts"])
    )
    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    all_text_units: list[TextChunkSchema] = [t["data"] for t in all_text_units]
    return all_text_units


async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    all_related_edges = await asyncio.gather(
        *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    )
    all_edges = set()
    for this_edges in all_related_edges:
        all_edges.update([tuple(sorted(e)) for e in this_edges])
    all_edges = list(all_edges)
    all_edges_pack = await asyncio.gather(
        *[knowledge_graph_inst.get_edge(e[0], e[1]) for e in all_edges]
    )
    all_edges_degree = await asyncio.gather(
        *[knowledge_graph_inst.edge_degree(e[0], e[1]) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v is not None
    ]
    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_local_context,
    )
    return all_edges_data


async def _find_most_related_edges_from_paths(
    path_datas: list[dict],
    path: list[str],
    query_param: QueryParam,
    knowledge_graph_inst: BaseGraphStorage,
):
    # all_related_edges = await asyncio.gather(
    #     *[knowledge_graph_inst.get_node_edges(dp["entity_name"]) for dp in node_datas]
    # )
    # all_reasoning_path = await asyncio.gather(
    #                         *[knowledge_graph_inst.get_edge(e[0], e[1]) for e in knowledge_graph_inst._graph.subgraph(path).edges()]
    #                     )
    all_reasoning_path = await knowledge_graph_inst.subgraph_edges(path)
    all_edges = set()
    print(all_reasoning_path)
    all_edges.update([tuple(sorted(e[:2])) for e in all_reasoning_path])
    all_edges = list(all_edges)
    all_edges_pack = await asyncio.gather(
        *[knowledge_graph_inst.get_edge(e[0], e[1]) for e in all_edges]
    )
    all_edges_degree = await asyncio.gather(
        *[knowledge_graph_inst.edge_degree(e[0], e[1]) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v is not None
    ]
    all_edges_data = sorted(
        all_edges_data, key=lambda x: (x["rank"], x["weight"]), reverse=True
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_bridge_knowledge,
    )
    return all_edges_data


# context functions
async def _build_local_query_context(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k)          # find the top-k(20) related entities
    if not len(results):
        return None
    node_datas = await asyncio.gather(
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    )
    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    )
    node_datas = [
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]
    use_communities = await _find_most_related_community_from_entities(
        node_datas, query_param, community_reports
    )
    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst
    )
    use_relations = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_graph_inst
    )
    logger.info(
        f"Using {len(node_datas)} entites, {len(use_communities)} communities, {len(use_relations)} relations, {len(use_text_units)} text units"
    )
    entites_section_list = [["id", "entity", "type", "description", "rank"]]
    for i, n in enumerate(node_datas):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)

    relations_section_list = [
        ["id", "source", "target", "description", "weight", "rank"]
    ]
    for i, e in enumerate(use_relations):
        relations_section_list.append(
            [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
                e["weight"],
                e["rank"],
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list)

    communities_section_list = [["id", "content"]]
    for i, c in enumerate(use_communities):
        communities_section_list.append([i, c["report_string"]])
    communities_context = list_of_list_to_csv(communities_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)
    return f"""
-----Reports-----
```csv
{communities_context}
```
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""


async def _build_hierarchical_query_context(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k * 10)          # find the top-k(20) related entities

    if not len(results):    # results just with entity name
        return None
    node_datas = await asyncio.gather(      # get full information of retrieved entities
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    )
    if not all([n is not None for n in node_datas]):    # for robustness
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    )
    node_datas = [                          # add rank, which is the degree
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]
    overall_node_datas = node_datas
    node_datas = node_datas[:query_param.top_k]

    use_communities = await _find_most_related_community_from_entities(     # related communities
        node_datas, query_param, community_reports
    )
    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst
    )
    # use_relations = await _find_most_related_edges_from_entities(
    #     node_datas, query_param, knowledge_graph_inst
    # )

    async def find_path_with_required_nodes(knowledge_graph_inst, source, target, required_nodes):
        # inital final path
        final_path = []
        # start node
        current_node = source

        # all gdb cls
        from ._storage.gdb_neo4j import Neo4jStorage
        from ._storage.gdb_networkx import NetworkXStorage
        
        # traverse the required nodes
        for next_node in required_nodes:
            # 找到从当前节点到下一个必经节点的最短路径
            try:
                if isinstance(knowledge_graph_inst, Neo4jStorage):
                    # use Neo4j's shortest_path method
                    sub_path = await knowledge_graph_inst.shortest_path(current_node, next_node)
                elif isinstance(knowledge_graph_inst, NetworkXStorage):
                    # use NetworkX's shortest_path method
                    sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=next_node)
                else:
                    # use NetworkX by default
                    sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=next_node)
            except nx.NetworkXNoPath:
                # raise ValueError(f"No path between {current_node} and {next_node}.")
                final_path.extend([next_node])
                current_node = next_node
                continue
            
            # merge paths (avoid adding the current node again)
            if final_path:
                final_path.extend(sub_path[1:])  # add from the second node, avoid adding the current node again
            else:
                final_path.extend(sub_path)
            
            # update the current node to the next required node
            current_node = next_node

        # finally, the path from the last required node to the target node
        try:
            if isinstance(knowledge_graph_inst, Neo4jStorage):
                # use Neo4j's shortest_path method
                sub_path = await knowledge_graph_inst.shortest_path(current_node, target)
            elif isinstance(knowledge_graph_inst, NetworkXStorage):
                # use NetworkX's shortest_path method
                sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=target)
            else:
                # use NetworkX by default
                sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=target)
            final_path.extend(sub_path[1:])  # add from the second node, avoid adding the current node again
        except nx.NetworkXNoPath:
            # raise ValueError(f"No path between {current_node} and {target}.")
            final_path.extend([target])

        return final_path

    # find some top-k entities in each communities in use_communities
    key_entities = []
    max_entity_num = query_param.top_m
    if use_communities:
        for c in use_communities:
            cur_community_key_entities = []
            community_entities = c['nodes']
            # find the top-k entities in this community
            cur_community_key_entities.extend(
                [e for e in overall_node_datas if e['entity_name'] in community_entities][:max_entity_num]
            )
            key_entities.append(cur_community_key_entities)
    else:
        key_entities = [overall_node_datas[:max_entity_num]]
    # unique key entities
    key_entities = [[e['entity_name'] for e in k] for k in key_entities]
    key_entities = list(set([k for kk in key_entities for k in kk]))
    # find the shortest path between the key entities
    try:
        path = await find_path_with_required_nodes(knowledge_graph_inst, key_entities[0], key_entities[-1], key_entities[1:-1])
        # path = list(set(path))
        path_datas = await asyncio.gather(      # get full information of retrieved entities
            *[knowledge_graph_inst.get_node(r) for r in path]
        )
        path_degrees = await asyncio.gather(
            *[knowledge_graph_inst.node_degree(r) for r in path]
        )
        path_datas = [                          # add rank, which is the degree
            {**n, "entity_name": k, "rank": d}
            for k, n, d in zip(path, path_datas, path_degrees)
            if n is not None
        ]
        # use_reasoning_path = await _find_most_related_edges_from_entities(
        #                     path_datas, query_param, knowledge_graph_inst
        #                 )
        use_reasoning_path = await _find_most_related_edges_from_paths(
                                path_datas, path, query_param, knowledge_graph_inst
                            )
    except ValueError as e:
        print(e)
    
    # # fetch the relations of the reasoning paths
    # reasoning_path = []
    # for i in range(len(path) - 1):
    #     src = path[i]
    #     tgt = path[i + 1]
    #     cur_relation = (await knowledge_graph_inst.get_edge(src, tgt))['description']
    #     reasoning_path.append(cur_relation)
    # reasoning_path = list(set(reasoning_path))

    logger.info(
        f"Using {len(node_datas)} entites, {len(use_communities)} communities, {len(use_reasoning_path)} reasoning path items, {len(use_text_units)} text units"
    )
    entites_section_list = [["id", "entity", "type", "description", "rank"]]
    for i, n in enumerate(node_datas):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)
    
    reasoning_path_section_list = [
        ["id", "source", "target", "description", "weight", "rank"]
    ]
    for i, e in enumerate(use_reasoning_path):
        reasoning_path_section_list.append(
            [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
                e["weight"],
                e["rank"],
            ]
        )
    reasoning_path_context = list_of_list_to_csv(reasoning_path_section_list)
    
    # reasoning_path_context = list_of_list_to_csv([["id", "content"]] + [[i, p] for i, p in enumerate(reasoning_path)])
    
    communities_section_list = [["id", "content"]]
    for i, c in enumerate(use_communities):
        communities_section_list.append([i, c["report_string"].replace("\n", " ")])
    communities_context = list_of_list_to_csv(communities_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    # display reference info
    entities = [n["entity_name"] for n in node_datas]
    communities = [(c["level"], c["title"]) for c in use_communities]
    chunks = [(t["full_doc_id"], t["chunk_order_index"]) for t in use_text_units]

    references_context = (
        f"Entities ({len(entities)}): {entities}\n\n"
        f"Communities (level, cluster_id) ({len(communities)}): {communities}\n\n"
        f"Chunks (doc_id, chunk_index) ({len(chunks)}): {chunks}\n"
    )

    logging.info(f"====== References ======:\n{references_context}")
    return f"""
-----Backgrounds-----
```csv
{communities_context}
```
-----Reasoning Path-----
```csv
{reasoning_path_context}
```
-----Detail Entity Information-----
```csv
{entities_context}
```
-----Source Documents-----
```csv
{text_units_context}
```
"""


async def _build_hibridge_query_context(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k * 10)          # find the top-k(20) related entities

    if not len(results):    # results just with entity name
        return None
    node_datas = await asyncio.gather(      # get full information of retrieved entities
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    )
    if not all([n is not None for n in node_datas]):    # for robustness
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    )
    node_datas = [                          # add rank, which is the degree
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]
    overall_node_datas = node_datas
    node_datas = node_datas[:query_param.top_k]

    use_communities = await _find_most_related_community_from_entities(     # related communities
        node_datas, query_param, community_reports
    )
    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst
    )
    # use_relations = await _find_most_related_edges_from_entities(
    #     node_datas, query_param, knowledge_graph_inst
    # )

    async def find_path_with_required_nodes(knowledge_graph_inst, source, target, required_nodes):
        # inital final path
        final_path = []
        current_node = source

        from ._storage.gdb_neo4j import Neo4jStorage
        from ._storage.gdb_networkx import NetworkXStorage
        
        for next_node in required_nodes:
            try:
                if isinstance(knowledge_graph_inst, Neo4jStorage):
                    sub_path = await knowledge_graph_inst.shortest_path(current_node, next_node)
                elif isinstance(knowledge_graph_inst, NetworkXStorage):
                    sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=next_node)
                else:
                    sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=next_node)
            except nx.NetworkXNoPath:
                # raise ValueError(f"No path between {current_node} and {next_node}.")
                final_path.extend([next_node])
                current_node = next_node
                continue
            
            if final_path:
                final_path.extend(sub_path[1:])
            else:
                final_path.extend(sub_path)
            
            current_node = next_node

        try:
            if isinstance(knowledge_graph_inst, Neo4jStorage):
                sub_path = await knowledge_graph_inst.shortest_path(current_node, target)
            elif isinstance(knowledge_graph_inst, NetworkXStorage):
                sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=target)
            else:
                sub_path = nx.shortest_path(knowledge_graph_inst._graph, source=current_node, target=target)
            final_path.extend(sub_path[1:])
        except nx.NetworkXNoPath:
            # raise ValueError(f"No path between {current_node} and {target}.")
            final_path.extend([target])

        return final_path

    # find some top-k entities in each communities in use_communities
    key_entities = []
    max_entity_num = query_param.top_m
    if use_communities:
        for c in use_communities:
            cur_community_key_entities = []
            community_entities = c['nodes']
            # find the top-k entities in this community
            cur_community_key_entities.extend(
                [e for e in overall_node_datas if e['entity_name'] in community_entities][:max_entity_num]
            )
            key_entities.append(cur_community_key_entities)
    else:
        key_entities = [overall_node_datas[:max_entity_num]]
    # unique key entities
    key_entities = [[e['entity_name'] for e in k] for k in key_entities]
    key_entities = list(set([k for kk in key_entities for k in kk]))
    # find the shortest path between the key entities
    try:
        path = await find_path_with_required_nodes(knowledge_graph_inst, key_entities[0], key_entities[-1], key_entities[1:-1])
        # path = list(set(path))
        path_datas = await asyncio.gather(      # get full information of retrieved entities
            *[knowledge_graph_inst.get_node(r) for r in path]
        )
        path_degrees = await asyncio.gather(
            *[knowledge_graph_inst.node_degree(r) for r in path]
        )
        path_datas = [                          # add rank, which is the degree
            {**n, "entity_name": k, "rank": d}
            for k, n, d in zip(path, path_datas, path_degrees)
            if n is not None
        ]
        use_reasoning_path = await _find_most_related_edges_from_paths(
                                path_datas, path, query_param, knowledge_graph_inst
                            )
    except ValueError as e:
        print(e)

    logger.info(
        f"Using {len(node_datas)} entites, {len(use_communities)} communities, {len(use_reasoning_path)} reasoning path items, {len(use_text_units)} text units"
    )
    entites_section_list = [["id", "entity", "type", "description", "rank"]]
    for i, n in enumerate(node_datas):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)
    
    reasoning_path_section_list = [
        ["id", "source", "target", "description", "weight", "rank"]
    ]
    for i, e in enumerate(use_reasoning_path):
        reasoning_path_section_list.append(
            [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
                e["weight"],
                e["rank"],
            ]
        )
    reasoning_path_context = list_of_list_to_csv(reasoning_path_section_list)
    
    # reasoning_path_context = list_of_list_to_csv([["id", "content"]] + [[i, p] for i, p in enumerate(reasoning_path)])
    
    communities_section_list = [["id", "content"]]
    for i, c in enumerate(use_communities):
        communities_section_list.append([i, c["report_string"]])
    communities_context = list_of_list_to_csv(communities_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)
    return f"""
-----Reasoning Path-----
```csv
{reasoning_path_context}
```
-----Source Documents-----
```csv
{text_units_context}
```
"""


async def _build_higlobal_query_context(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k * 10)          # find the top-k(20) related entities

    if not len(results):    # results just with entity name
        return None
    node_datas = await asyncio.gather(      # get full information of retrieved entities
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    )
    if not all([n is not None for n in node_datas]):    # for robustness
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    )
    node_datas = [                          # add rank, which is the degree
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]
    overall_node_datas = node_datas
    node_datas = node_datas[:query_param.top_k]

    use_communities = await _find_most_related_community_from_entities(     # related communities
        node_datas, query_param, community_reports
    )
    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst
    )


    logger.info(
        f"Using {len(use_communities)} communities, {len(use_text_units)} text units"
    )
    
    communities_section_list = [["id", "content"]]
    for i, c in enumerate(use_communities):
        communities_section_list.append([i, c["report_string"]])
    communities_context = list_of_list_to_csv(communities_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)
    return f"""
-----Backgrounds-----
```csv
{communities_context}
```
-----Source Documents-----
```csv
{text_units_context}
```
"""


async def _build_hilocal_query_context(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
):
    results = await entities_vdb.query(query, top_k=query_param.top_k)          # find the top-k(20) related entities

    if not len(results):    # results just with entity name
        return None
    node_datas = await asyncio.gather(      # get full information of retrieved entities
        *[knowledge_graph_inst.get_node(r["entity_name"]) for r in results]
    )
    if not all([n is not None for n in node_datas]):    # for robustness
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_graph_inst.node_degree(r["entity_name"]) for r in results]
    )
    node_datas = [                          # add rank, which is the degree
        {**n, "entity_name": k["entity_name"], "rank": d}
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_graph_inst
    )
    use_relations = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_graph_inst
    )

    logger.info(
        f"Using {len(node_datas)} entites, {len(use_relations)} relations, {len(use_text_units)} text units"
    )
    entites_section_list = [["id", "entity", "type", "description", "rank"]]
    for i, n in enumerate(node_datas):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)
    
    relation_section_list = [
        ["id", "source", "target", "description", "weight", "rank"]
    ]
    for i, e in enumerate(use_relations):
        relation_section_list.append(
            [
                i,
                e["src_tgt"][0],
                e["src_tgt"][1],
                e["description"],
                e["weight"],
                e["rank"],
            ]
        )
    relation_context = list_of_list_to_csv(relation_section_list)
    
    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)
    return f"""
-----Entities-----
```csv
{entities_context}
```
-----Relations-----
```csv
{relation_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""


# query functions
async def hierarchical_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
) -> str:
    use_model_func = global_config["best_model_func"]
    with timer():
        context = await _build_hierarchical_query_context(
            query,
            knowledge_graph_inst,
            entities_vdb,
            community_reports,
            text_chunks_db,
            query_param,
        )
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["local_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def hierarchical_bridge_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
) -> str:
    use_model_func = global_config["best_model_func"]
    with timer():
        context = await _build_hibridge_query_context(
            query,
            knowledge_graph_inst,
            entities_vdb,
            community_reports,
            text_chunks_db,
            query_param,
        )
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["local_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def hierarchical_local_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
) -> str:
    use_model_func = global_config["best_model_func"]
    with timer():
        context = await _build_hilocal_query_context(
            query,
            knowledge_graph_inst,
            entities_vdb,
            community_reports,
            text_chunks_db,
            query_param,
        )
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["local_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def hierarchical_global_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
) -> str:
    use_model_func = global_config["best_model_func"]
    with timer():
        context = await _build_higlobal_query_context(
            query,
            knowledge_graph_inst,
            entities_vdb,
            community_reports,
            text_chunks_db,
            query_param,
        )
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["local_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def hierarchical_nobridge_query(
    query,
    knowledge_graph_inst: BaseGraphStorage,
    entities_vdb: BaseVectorStorage,
    community_reports: BaseKVStorage[CommunitySchema],
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
) -> str:
    """
    retrieve with only related entities
    """
    use_model_func = global_config["best_model_func"]
    with timer():
        context = await _build_local_query_context(
            query,
            knowledge_graph_inst,
            entities_vdb,
            community_reports,
            text_chunks_db,
            query_param,
        )
    if query_param.only_need_context:
        return context
    if context is None:
        return PROMPTS["fail_response"]
    sys_prompt_temp = PROMPTS["local_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        context_data=context, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response

async def naive_query(
    query,
    chunks_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
):
    use_model_func = global_config["best_model_func"]
    with timer():
        results = await chunks_vdb.query(query, top_k=query_param.top_k)
        if not len(results):
            return PROMPTS["fail_response"]
        chunks_ids = [r["id"] for r in results]
        chunks = await text_chunks_db.get_by_ids(chunks_ids)

        maybe_trun_chunks = truncate_list_by_token_size(
            chunks,
            key=lambda x: x["content"],
            max_token_size=query_param.naive_max_token_for_text_unit,
        )
        logger.info(f"Truncate {len(chunks)} to {len(maybe_trun_chunks)} chunks")
        section = "--New Chunk--\n".join([c["content"] for c in maybe_trun_chunks])
        if query_param.only_need_context:
            return section
    sys_prompt_temp = PROMPTS["naive_rag_response"]
    sys_prompt = sys_prompt_temp.format(
        content_data=section, response_type=query_param.response_type
    )
    response = await use_model_func(
        query,
        system_prompt=sys_prompt,
    )
    return response
