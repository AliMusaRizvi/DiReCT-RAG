import os
import sys
import time
from utils import load_data, create_retriever, load_llm, rag_pipeline

def run_demo():
    print("--- Clinical Diagnostic Reasoning RAG Demo ---")
    
    # 1. Load Data
    data_path = r"/Users/fahadbaloch/Downloads/NLP4/mimic-iv-ext-direct-1.0.0/mimic-iv-ext-direct-1.0.0/Finished"
    print(f"Loading clinical notes from: {data_path}")
    start_time = time.time()
    documents, metadatas = load_data(data_path)
    print(f"Loaded {len(documents)} documents in {time.time() - start_time:.2f} seconds.")

    # 2. Create Retriever
    print("Initializing BM25 Retriever...")
    bm25 = create_retriever(documents)

    # 3. Load LLM
    print("Loading TinyLlama Model (this may take a moment)...")
    llm = load_llm()

    # 4. Run Query
    query = "What are the typical symptoms of a patient presenting with Acute Coronary Syndrome?"
    print(f"\nQuery: {query}")
    print("Analyzing...")
    
    start_gen = time.time()
    response, sources = rag_pipeline(query, bm25, documents, metadatas, llm)
    end_gen = time.time()
    
    print("\n--- Diagnostic Reasoning ---")
    print(response)
    
    print("\n--- Retrieved Sources ---")
    for s in sources:
        print(f"- {s['diagnosis']} ({s['source']})")
        
    print(f"\nGeneration time: {end_gen - start_gen:.2f} seconds")

if __name__ == "__main__":
    run_demo()
