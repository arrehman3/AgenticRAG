"""
Retrieval system with query processing and result ranking.
"""

from typing import List, Dict, Optional
from agentic_rag.vector_store import VectorStore


class Retriever:
    """Handles document retrieval with query optimization."""
    
    def __init__(self, vector_store: VectorStore, top_k: int = 5):
        """
        Initialize retriever.
        
        Args:
            vector_store: VectorStore instance
            top_k: Number of top results to retrieve
        """
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict] = None,
        score_threshold: float = 0.0
    ) -> List[Dict]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: Search query
            top_k: Number of results (overrides default)
            filter: Optional metadata filter
            score_threshold: Minimum similarity score
            
        Returns:
            List of relevant documents sorted by relevance
        """
        k = top_k if top_k is not None else self.top_k
        
        # Retrieve documents
        results = self.vector_store.similarity_search(
            query=query,
            k=k * 2,  # Retrieve more, then filter
            filter=filter
        )
        
        # Filter by score threshold (ChromaDB returns distance, lower is better)
        # Convert distance to similarity score (1 - normalized distance)
        filtered_results = []
        for result in results:
            # Normalize score (assuming max distance is around 2.0 for cosine)
            # Lower distance = higher similarity
            similarity = max(0.0, 1.0 - (result['score'] / 2.0))
            if similarity >= score_threshold:
                result['similarity'] = similarity
                filtered_results.append(result)
        
        # Sort by similarity (descending) and return top_k
        filtered_results.sort(key=lambda x: x['similarity'], reverse=True)
        
        return filtered_results[:k]
    
    def retrieve_with_context(
        self,
        query: str,
        top_k: Optional[int] = None,
        context_window: int = 2
    ) -> str:
        """
        Retrieve documents and combine into a context string.
        
        Args:
            query: Search query
            top_k: Number of results
            context_window: Number of surrounding chunks to include for each result
            
        Returns:
            Combined context string
        """
        results = self.retrieve(query, top_k=top_k)
        
        if not results:
            return ""
        
        # Group by source file
        context_parts = []
        seen_chunks = set()
        
        for result in results:
            metadata = result.get('metadata', {})
            source = metadata.get('source', '')
            chunk_idx = metadata.get('chunk_index', 0)
            
            chunk_id = f"{source}_{chunk_idx}"
            if chunk_id not in seen_chunks:
                context_parts.append(f"[Source: {metadata.get('file_name', source)}]\n{result['text']}\n")
                seen_chunks.add(chunk_id)
        
        return "\n---\n\n".join(context_parts)

