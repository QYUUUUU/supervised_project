import json
import torch
import pickle
import numpy as np
from tqdm import tqdm  # Changed: Standard console tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# 1. Configuration & Model Loading
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

print("Loading BGE-M3 Embedding Model...")
embedder = SentenceTransformer("BAAI/bge-m3", device=DEVICE)

print("Loading LLM...")
model_id = "google/gemma-4-E4B-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)
llm_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto", 
    torch_dtype=torch.float16
)

# =========================================================
# 2. Load Clustered Data & Centroids
# =========================================================
pickle_file = "pipeline_results_knlp_bge-m3_mix_seed0.pkl"
print(f"Loading cluster data from {pickle_file}...")

with open(pickle_file, "rb") as f:
    cluster_data = pickle.load(f)

summary_embeddings = cluster_data['final_summary_embeddings']
summaries = cluster_data['final_summaries']                  
assignments = cluster_data['assignments']                    
documents = cluster_data['documents']                        

# =========================================================
# 3. Retrieval & Generation Functions
# =========================================================
def retrieve_context(query, top_k_clusters=2):
    """
    Tier 1: Matches query to summary embeddings.
    Tier 2: Extracts the raw documents assigned to the winning clusters.
    """
    query_embedding = embedder.encode(query)
    similarities = cosine_similarity([query_embedding], summary_embeddings)[0]
    top_cluster_indices = np.argsort(similarities)[::-1][:top_k_clusters]
    
    retrieved_context = ""
    for cluster_idx in top_cluster_indices:
        retrieved_context += f"--- CLUSTER THEME ---\n{summaries[cluster_idx]}\n\n"
        doc_indices_in_cluster = np.where(assignments == cluster_idx)[0]
        
        retrieved_context += "--- SUPPORTING DOCUMENTS ---\n"
        for doc_idx in doc_indices_in_cluster:
            retrieved_context += f"{documents[doc_idx]}\n\n"
            
    return retrieved_context.strip()
def generate_answer(query, context, response_type="Detailed response with multiple paragraphs"):
    """Constructs the prompt and generates the answer, matching the HiRAG prompt style."""
    
    # Keep the context cleaning to prevent loops from flat RAG duplicate sentences
    unique_context_lines = list(dict.fromkeys(context.split('\n')))
    cleaned_context = '\n'.join(unique_context_lines)

    # The exact HiRAG prompt template
    hirag_prompt_text = f"""---Role---
You are a helpful assistant responding to questions about data in the tables provided.

---Goal---
Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---
{response_type}

---Data tables---
{cleaned_context}

---Goal---
Generate a response of the target length and format that responds to the user's question, summarizing all information in the input data tables appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.

---Target response length and format---
{response_type}

Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.

---User Question---
{query}"""

    # Wrap the HiRAG prompt in the Gemma instruct control tokens
    prompt = (
        f"<start_of_turn>user\n"
        f"{hirag_prompt_text}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=1024,  # Increased to allow for sections, commentary, and longer formatting
            temperature=0.1, 
            do_sample=True,
            repetition_penalty=1.15, 
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "model\n" in generated_text:
        answer = generated_text.split("model\n")[-1].strip()
    else:
        answer = generated_text.strip()
        
    return answer

# =========================================================
# 4. Evaluation Loop
# =========================================================
input_jsonl_file = "mix.jsonl"  
output_jsonl_file = "gemma_knlp_rag_results.jsonl"

print(f"Starting evaluation loop reading from {input_jsonl_file}...")

try:
    with open(input_jsonl_file, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)
except FileNotFoundError:
    print(f"Error: {input_jsonl_file} not found. Please check the filename.")
    total_lines = 0

if total_lines > 0:
    with open(input_jsonl_file, "r", encoding="utf-8") as infile, \
         open(output_jsonl_file, "w", encoding="utf-8") as outfile:
        
        for line in tqdm(infile, total=total_lines, desc="Processing Queries"):
            if not line.strip():
                continue
                
            data = json.loads(line)
            question = data.get("input", "")
            
            if not question:
                continue
                
            # Run the Pipeline
            context = retrieve_context(question, top_k_clusters=2)
            answer = generate_answer(question, context)
            
            # Save results matching your expected output format
            result_entry = {
                "query": question,
                "answer": answer
            }
            
            outfile.write(json.dumps(result_entry, ensure_ascii=False) + "\n")

    print(f"\nEvaluation complete! Results successfully saved to {output_jsonl_file}")