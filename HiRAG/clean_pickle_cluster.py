import pickle
import os

checkpoint_file = "hierarchical_extraction_state.pkl"

if os.path.exists(checkpoint_file):
    try:
        # 1. Load the completed state
        with open(checkpoint_file, "rb") as f:
            state = pickle.load(f)

        # 2. Rewind the pipeline to just after RELATION_EXTRACTION
        state["step"] = "STORAGE"

        # 3. Delete the aggregated dictionaries so they can be rebuilt cleanly
        for key in ["maybe_nodes", "maybe_edges"]:
            if key in state:
                del state[key]

        # 4. Save the patched state back to the file
        with open(checkpoint_file, "wb") as f:
            pickle.dump(state, f)

        print("Success! The checkpoint has been rolled back to the STORAGE step.")
        
    except Exception as e:
        print(f"An error occurred: {e}")
else:
    print("Checkpoint file not found.")