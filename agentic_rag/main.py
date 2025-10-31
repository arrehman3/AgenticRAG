"""
Main entry point for Agentic RAG system.
"""

import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
from agentic_rag.document_loader import DocumentLoader
from agentic_rag.vector_store import VectorStore
from agentic_rag.retriever import Retriever
from agentic_rag.agent import AgenticRAGAgent


def load_environment():
    """Load environment variables from .env file."""
    env_path = Path(__file__).parent.parent / '.env'
    load_dotenv(env_path)
    
    # Check for required environment variables
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not found in environment variables.")
        print("Please set it in your .env file or environment.")


def ingest_documents(
    file_paths: list,
    collection_name: str = "agentic_rag",
    db_path: str = "./chroma_db",
    chunk_size: int = 1000,
    chunk_overlap: int = 200
):
    """Ingest documents into the vector store."""
    print(f"Ingesting {len(file_paths)} document(s)...")
    
    # Initialize components
    loader = DocumentLoader(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vector_store = VectorStore(
        collection_name=collection_name,
        persist_directory=db_path,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    
    all_chunks = []
    for file_path in file_paths:
        try:
            print(f"Processing: {file_path}")
            chunks = loader.load_and_chunk(file_path)
            all_chunks.extend(chunks)
            print(f"  - Created {len(chunks)} chunks")
        except Exception as e:
            print(f"  - Error processing {file_path}: {e}")
    
    if all_chunks:
        print(f"\nAdding {len(all_chunks)} chunks to vector store...")
        ids = vector_store.add_documents(all_chunks)
        print(f"Successfully ingested {len(ids)} chunks!")
        
        # Show stats
        stats = vector_store.get_collection_stats()
        print(f"\nCollection stats:")
        print(f"  - Collection: {stats['collection_name']}")
        print(f"  - Documents: {stats['document_count']}")
        print(f"  - Embedding model: {stats['embedding_model']}")
    else:
        print("No chunks to ingest.")


def query_system(
    question: str,
    collection_name: str = "agentic_rag",
    db_path: str = "./chroma_db",
    top_k: int = 5,
    multi_step: bool = False
):
    """Query the RAG system."""
    print(f"\nQuery: {question}\n")
    print("=" * 80)
    
    # Initialize components
    vector_store = VectorStore(
        collection_name=collection_name,
        persist_directory=db_path,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    
    retriever = Retriever(vector_store, top_k=top_k)
    
    agent = AgenticRAGAgent(
        retriever=retriever,
        model=os.getenv("LLM_MODEL", "gpt-4-turbo-preview"),
        temperature=float(os.getenv("TEMPERATURE", "0.7")),
        max_tokens=int(os.getenv("MAX_TOKENS", "2000"))
    )
    
    # Query
    if multi_step:
        print("Using multi-step reasoning...\n")
        result = agent.multi_step_query(question, max_steps=3)
        
        if result.get('reasoning_steps'):
            print("Reasoning Steps:")
            for step in result['reasoning_steps']:
                print(f"\nStep {step['step']}:")
                print(f"  Question: {step['question']}")
                print(f"  Retrieved docs: {step['retrieved_docs_count']}")
                print(f"  Reasoning: {step['reasoning'][:200]}...")
    else:
        result = agent.query(question, top_k=top_k)
    
    # Display answer
    print("\n" + "=" * 80)
    print("Answer:")
    print("-" * 80)
    print(result['answer'])
    print("-" * 80)
    
    # Display sources
    if result.get('sources'):
        print("\nSources:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source['file_name']} (similarity: {source['similarity']:.3f})")
    
    return result


def interactive_mode(
    collection_name: str = "agentic_rag",
    db_path: str = "./chroma_db",
    top_k: int = 5
):
    """Run interactive query mode."""
    print("\n" + "=" * 80)
    print("Agentic RAG - Interactive Mode")
    print("=" * 80)
    print("Type your questions (or 'quit' to exit, 'multi' for multi-step mode)")
    print("=" * 80 + "\n")
    
    # Initialize components once
    vector_store = VectorStore(
        collection_name=collection_name,
        persist_directory=db_path,
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    )
    
    retriever = Retriever(vector_store, top_k=top_k)
    
    agent = AgenticRAGAgent(
        retriever=retriever,
        model=os.getenv("LLM_MODEL", "gpt-4-turbo-preview"),
        temperature=float(os.getenv("TEMPERATURE", "0.7")),
        max_tokens=int(os.getenv("MAX_TOKENS", "2000"))
    )
    
    multi_step_mode = False
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if user_input.lower() == 'multi':
                multi_step_mode = not multi_step_mode
                mode = "enabled" if multi_step_mode else "disabled"
                print(f"Multi-step mode {mode}")
                continue
            
            if multi_step_mode:
                result = agent.multi_step_query(user_input, max_steps=3)
            else:
                result = agent.query(user_input, top_k=top_k)
            
            print("\n" + "-" * 80)
            print("Answer:")
            print(result['answer'])
            print("-" * 80)
            
            if result.get('sources'):
                print("\nSources:")
                for i, source in enumerate(result['sources'], 1):
                    print(f"  {i}. {source['file_name']} (similarity: {source['similarity']:.3f})")
        
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Agentic RAG: Advanced Retrieval-Augmented Generation System"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Ingest command
    ingest_parser = subparsers.add_parser('ingest', help='Ingest documents into the vector store')
    ingest_parser.add_argument('files', nargs='+', help='File paths to ingest')
    ingest_parser.add_argument('--collection', default='agentic_rag', help='Collection name')
    ingest_parser.add_argument('--db-path', default='./chroma_db', help='Database path')
    ingest_parser.add_argument('--chunk-size', type=int, default=1000, help='Chunk size')
    ingest_parser.add_argument('--chunk-overlap', type=int, default=200, help='Chunk overlap')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query the RAG system')
    query_parser.add_argument('question', help='Question to ask')
    query_parser.add_argument('--collection', default='agentic_rag', help='Collection name')
    query_parser.add_argument('--db-path', default='./chroma_db', help='Database path')
    query_parser.add_argument('--top-k', type=int, default=5, help='Number of documents to retrieve')
    query_parser.add_argument('--multi-step', action='store_true', help='Use multi-step reasoning')
    
    # Interactive command
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive query mode')
    interactive_parser.add_argument('--collection', default='agentic_rag', help='Collection name')
    interactive_parser.add_argument('--db-path', default='./chroma_db', help='Database path')
    interactive_parser.add_argument('--top-k', type=int, default=5, help='Number of documents to retrieve')
    
    args = parser.parse_args()
    
    # Load environment
    load_environment()
    
    # Execute command
    if args.command == 'ingest':
        ingest_documents(
            args.files,
            collection_name=args.collection,
            db_path=args.db_path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        )
    elif args.command == 'query':
        query_system(
            args.question,
            collection_name=args.collection,
            db_path=args.db_path,
            top_k=args.top_k,
            multi_step=args.multi_step
        )
    elif args.command == 'interactive':
        interactive_mode(
            collection_name=args.collection,
            db_path=args.db_path,
            top_k=args.top_k
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

