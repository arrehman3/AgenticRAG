"""
Vector store integration using ChromaDB for document embeddings.
"""

import os
from typing import List, Dict, Optional
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma


class VectorStore:
    """Manages vector storage and retrieval using ChromaDB."""
    
    def __init__(
        self,
        collection_name: str = "agentic_rag",
        persist_directory: str = "./chroma_db",
        embedding_model: str = "text-embedding-3-small"
    ):
        """
        Initialize vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
            embedding_model: OpenAI embedding model to use
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.embedding_model = embedding_model
        
        # Initialize embeddings
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model,
            openai_api_key=api_key
        )
        
        # Initialize ChromaDB client
        os.makedirs(persist_directory, exist_ok=True)
        
        # Create or load the vector store
        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=persist_directory
        )
    
    def add_documents(self, chunks: List[Dict]) -> List[str]:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with 'text' and 'metadata' keys
            
        Returns:
            List of document IDs
        """
        texts = [chunk['text'] for chunk in chunks]
        metadatas = [chunk.get('metadata', {}) for chunk in chunks]
        
        # Generate IDs for each chunk
        ids = [
            f"{metadata.get('file_name', 'doc')}_{metadata.get('chunk_index', i)}"
            for i, metadata in enumerate(metadatas)
        ]
        
        self.vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        # Persist to disk
        self.vectorstore.persist()
        
        return ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of relevant document chunks with scores
        """
        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )
        
        documents = []
        for doc, score in results:
            documents.append({
                'text': doc.page_content,
                'metadata': doc.metadata,
                'score': float(score)
            })
        
        return documents
    
    def delete_collection(self):
        """Delete the entire collection."""
        # ChromaDB doesn't have a direct delete_collection method in LangChain wrapper
        # We'll recreate it by removing the persist directory contents
        import shutil
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
            os.makedirs(self.persist_directory, exist_ok=True)
        
        # Reinitialize
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection."""
        collection = self.vectorstore._collection
        count = collection.count()
        
        return {
            'collection_name': self.collection_name,
            'document_count': count,
            'embedding_model': self.embedding_model
        }

