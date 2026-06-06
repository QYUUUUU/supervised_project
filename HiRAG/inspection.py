import json
import os
import random
from collections import defaultdict

def print_cluster_samples(kv_file_path, samples_per_level=2):
    if not os.path.exists(kv_file_path):
        print(f"File not found: {kv_file_path}")
        return

    with open(kv_file_path, 'r', encoding='utf-8') as f:
        reports = json.load(f)

    # Group the reports by their hierarchical level
    levels = defaultdict(list)
    for cluster_id, data in reports.items():
        level = data.get("level", "Unknown")
        levels[level].append((cluster_id, data))

    print(f"--- Loaded {len(reports)} clusters from {os.path.basename(os.path.dirname(kv_file_path))} ---")

    # Sort levels to print from bottom (0) to top
    for level in sorted(levels.keys()):
        print(f"\n{'='*60}")
        print(f"LEVEL {level} (Total Clusters: {len(levels[level])})")
        print(f"{'='*60}")

        # Pick random samples to get a good feel for the data across the layer
        # (Change to levels[level][:samples_per_level] if you prefer fixed samples)
        samples = random.sample(levels[level], min(samples_per_level, len(levels[level])))

        for cluster_id, data in samples:
            nodes = data.get("nodes", [])
            sub_comms = data.get("sub_communities", [])
            report_json = data.get("report_json", {})

            title = report_json.get("title", data.get("title", "No Title"))
            summary = report_json.get("summary", "No Summary")

            print(f"\n>> ID: {cluster_id}")
            print(f"   Contained Nodes: {len(nodes)} | Child Communities: {len(sub_comms)}")
            
            # Print a few sample nodes so you can see what got grouped together
            if len(nodes) > 0:
                print(f"   Entities: {nodes[:7]}{'...' if len(nodes) > 7 else ''}")
            if len(sub_comms) > 0:
                print(f"   Children: {sub_comms[:5]}{'...' if len(sub_comms) > 5 else ''}")
                
            print(f"\n   Summary: {summary[:400]}..." if len(summary) > 400 else f"\n   Summary: {summary}")
            print("-" * 40)

if __name__ == "__main__":
    # Point this to your K-LLM-Means JSON
    target_json = "eval/datasets/mix/work_dir_hf_quantized_k_NLP_means/kv_store_community_reports.json"
    
    # You can also run it against your original Leiden graph to compare:
    
    print_cluster_samples(target_json, samples_per_level=3)

    target_json = "eval/datasets/mix/work_dir_hf_quantized/kv_store_community_reports.json"
    
    print_cluster_samples(target_json, samples_per_level=3)