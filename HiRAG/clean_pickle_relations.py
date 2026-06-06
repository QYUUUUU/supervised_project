import pickle
import os

checkpoint_file = "hierarchical_extraction_state.pkl"

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, "rb") as f:
        state = pickle.load(f)

    # Force rollback to Step 3
    state["step"] = "RELATION_EXTRACTION"
    state["last_batch_idx"] = 0
    state["relation_results"] = []  # Clear partial relation data
    
    # Purge downstream storage containers to force regeneration in Step 4
    for key in ["maybe_nodes", "maybe_edges"]:
        if key in state:
            del state[key]

    with open(checkpoint_file, "wb") as f:
        pickle.dump(state, f)
    print("Checkpoint successfully rolled back to RELATION_EXTRACTION.")
else:
    print("Checkpoint file not found.")