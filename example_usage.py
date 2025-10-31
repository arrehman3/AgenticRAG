"""
Example usage of Agentic RAG system.
"""

import os
from dotenv import load_dotenv
from agentic_rag.document_loader import DocumentLoader
from agentic_rag.vector_store import VectorStore
from agentic_rag.retriever import Retriever
from agentic_rag.agent import AgenticRAGAgent


def main():
    """Example usage demonstration."""
    # Load environment variables
    load_dotenv()
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: Please set OPENAI_API_KEY in your .env file")
        return
    
    print("=" * 80)
    print("Agentic RAG - Example Usage")
    print("=" * 80)
    
    # Step 1: Load and chunk documents
    print("\n1. Loading and chunking documents...")
    loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
    
    # Example: Create a sample document
    sample_text = """
    Artificial Intelligence (AI) has revolutionized many industries, from healthcare to finance.
    Machine learning, a subset of AI, enables computers to learn from data without explicit programming.
    Deep learning uses neural networks with multiple layers to process complex patterns.
    Natural Language Processing (NLP) allows computers to understand and generate human language.
    Large Language Models (LLMs) like GPT are trained on vast amounts of text data.
    Retrieval-Augmented Generation (RAG) combines retrieval of information with language generation.
    Vector databases store embeddings that represent the semantic meaning of text.
    Embeddings are numerical representations of text that capture semantic relationships.
    """
    
    # Save sample text to a file
    with open("sample_doc.txt", "w") as f:
        f.write(sample_text)
    
    chunks = loader.load_and_chunk("sample_doc.txt")
    print(f"   Created {len(chunks)} chunks from sample document")
    
    # Step 2: Initialize vector store
    print("\n2. Initializing vector store...")
    vector_store = VectorStore(
        collection_name="example_rag",
        persist_directory="./example_chroma_db",
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    
    # Step 3: Add documents to vector store
    print("\n3. Adding documents to vector store...")
    ids = vector_store.add_documents(chunks)
    print(f"   Added {len(ids)} chunks to vector store")
    
    # Show collection stats
    stats = vector_store.get_collection_stats()
    print(f"   Collection: {stats['collection_name']}")
    print(f"   Documents: {stats['document_count']}")
    
    # Step 4: Initialize retriever
    print("\n4. Initializing retriever...")
    retriever = Retriever(vector_store, top_k=3)
    
    # Step 5: Initialize agent
    print("\n5. Initializing Agentic RAG agent...")
    agent = AgenticRAGAgent(
        retriever=retriever,
        model=os.getenv("LLM_MODEL", "gpt-4-turbo-preview"),
        temperature=0.7,
        max_tokens=2000
    )
    
    # Step 6: Query examples
    print("\n6. Example queries:")
    print("=" * 80)
    
    questions = [
        "What is Retrieval-Augmented Generation?",
        "How do embeddings work?",
        "What are the key components of AI?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\nQuery {i}: {question}")
        print("-" * 80)
        
        result = agent.query(question, top_k=3)
        
        print(f"Answer: {result['answer']}\n")
        
        if result.get('sources'):
            print("Sources:")
            for j, source in enumerate(result['sources'], 1):
                print(f"  {j}. {source['file_name']} (similarity: {source['similarity']:.3f})")
        
        print("=" * 80)
    
    # Step 7: Multi-step query example
    print("\n7. Multi-step reasoning example:")
    print("=" * 80)
    complex_question = "Explain how RAG systems use vector databases and embeddings together"
    
    print(f"\nComplex Query: {complex_question}")
    print("-" * 80)
    
    result = agent.multi_step_query(complex_question, max_steps=3)
    
    if result.get('reasoning_steps'):
        print("\nReasoning Steps:")
        for step in result['reasoning_steps']:
            print(f"\n  Step {step['step']}:")
            print(f"    - Retrieved {step['retrieved_docs_count']} documents")
            print(f"    - Reasoning: {step['reasoning'][:150]}...")
    
    print(f"\nFinal Answer: {result['answer']}\n")
    
    print("\n" + "=" * 80)
    print("Example completed!")
    print("=" * 80)
    
    # Cleanup
    import os
    if os.path.exists("sample_doc.txt"):
        os.remove("sample_doc.txt")


if __name__ == "__main__":
    main()

