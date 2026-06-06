import pickle
import pickle

def explore_top_level(file_path):
    with open(file_path, "rb") as f:
        data = pickle.load(f)
        
    print(f"Total top-level keys: {len(data)}")
    print("-" * 50)
    
    for key, value in data.items():
        val_type = type(value).__name__
        
        # If it's a collection, print its size
        if isinstance(value, (list, dict, tuple)):
            print(f"🔑 '{key}' -> Type: {val_type} | Length (Items): {len(value)}")
        elif hasattr(value, 'shape'): # For numpy arrays or tensors
            print(f"🔑 '{key}' -> Type: {val_type} | Shape: {value.shape}")
        else:
            # If it's just a string or number, print a short snippet
            snippet = str(value)[:60].replace('\n', ' ')
            print(f"🔑 '{key}' -> Type: {val_type} | Snippet: {snippet}...")

explore_top_level("pipeline_results_kllm_bge-m3_mix_seed0.pkl")