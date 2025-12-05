import os
import sys
from utils import load_data, create_retriever, load_llm, rag_pipeline

def test_backend():
    print("Testing Backend Logic...")
    
    # 1. Load Data
    data_path = r"/Users/fahadbaloch/Downloads/NLP4/mimic-iv-ext-direct-1.0.0/mimic-iv-ext-direct-1.0.0/Finished"
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        print(f"Error: Data path does not exist: {data_path}")
        return

    documents, metadatas = load_data(data_path)
    print(f"Loaded {len(documents)} documents.")
    if len(documents) == 0:
        print("Error: No documents loaded.")
        return

    # 2. Create Retriever
    print("Creating retriever...")
    bm25 = create_retriever(documents)
    print("Retriever created.")

    # 3. Load LLM
    print("Loading LLM...")
    try:
        llm = load_llm()
        print("LLM loaded successfully.")
    except Exception as e:
        print(f"Error loading LLM: {e}")
        return

    # 4. Test Pipeline
    query = "What are the symptoms of the patient with suspected epilepsy?"
    print(f"Running query: {query}")
    try:
        response, sources = rag_pipeline(query, bm25, documents, metadatas, llm)
        print("\n--- Response ---")
        print(response)
        print("\n--- Sources ---")
        for s in sources:
            print(f"- {s['diagnosis']} ({s['source']})")
        print("\nBackend test passed!")
    except Exception as e:
        print(f"Error running pipeline: {e}")

if __name__ == "__main__":
    test_backend()
