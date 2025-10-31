"""
Agentic RAG agent with tool usage for retrieval and generation.
"""

import os
from typing import List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import HumanMessage, AIMessage, SystemMessage
from agentic_rag.retriever import Retriever


class AgenticRAGAgent:
    """Agent that uses tools to retrieve information and generate responses."""
    
    def __init__(
        self,
        retriever: Retriever,
        model: str = "gpt-4-turbo-preview",
        temperature: float = 0.7,
        max_tokens: int = 2000
    ):
        """
        Initialize the agent.
        
        Args:
            retriever: Retriever instance
            model: LLM model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
        """
        self.retriever = retriever
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            openai_api_key=api_key
        )
        
        # System prompt for the agent
        self.system_prompt = """You are an intelligent assistant with access to a knowledge base through retrieval tools. 
Your role is to help users by:
1. Understanding their questions
2. Retrieving relevant information from the knowledge base
3. Synthesizing the information to provide accurate, helpful answers

When you need to search for information, use the retrieval tool. Always cite your sources when providing information.
If you don't have enough information to answer a question, be honest about the limitations."""
    
    def _create_prompt_with_context(self, query: str, context: str) -> List:
        """Create messages for the LLM with retrieved context."""
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"""Context from knowledge base:
{context}

Based on the above context, please answer the following question. If the context doesn't contain enough information to answer the question, say so.

Question: {query}

Provide a clear, comprehensive answer:""")
        ]
        return messages
    
    def query(self, question: str, top_k: int = 5, use_retrieval: bool = True) -> Dict[str, Any]:
        """
        Process a query using retrieval and generation.
        
        Args:
            question: User's question
            top_k: Number of documents to retrieve
            use_retrieval: Whether to use retrieval (if False, direct generation)
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        if use_retrieval:
            # Retrieve relevant documents
            retrieved_docs = self.retriever.retrieve(question, top_k=top_k)
            
            if not retrieved_docs:
                return {
                    'answer': "I couldn't find any relevant information in the knowledge base to answer your question.",
                    'sources': [],
                    'retrieved_docs': []
                }
            
            # Build context from retrieved documents
            context = self.retriever.retrieve_with_context(question, top_k=top_k)
            
            # Generate response with context
            messages = self._create_prompt_with_context(question, context)
            response = self.llm.invoke(messages)
            
            # Extract sources
            sources = []
            seen_sources = set()
            for doc in retrieved_docs:
                source = doc.get('metadata', {}).get('source', 'Unknown')
                if source not in seen_sources:
                    sources.append({
                        'source': source,
                        'file_name': doc.get('metadata', {}).get('file_name', 'Unknown'),
                        'similarity': doc.get('similarity', 0.0)
                    })
                    seen_sources.add(source)
            
            return {
                'answer': response.content,
                'sources': sources,
                'retrieved_docs': retrieved_docs[:top_k],
                'context_used': True
            }
        else:
            # Direct generation without retrieval
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=question)
            ]
            response = self.llm.invoke(messages)
            
            return {
                'answer': response.content,
                'sources': [],
                'retrieved_docs': [],
                'context_used': False
            }
    
    def multi_step_query(self, question: str, max_steps: int = 3) -> Dict[str, Any]:
        """
        Perform multi-step reasoning with iterative retrieval.
        
        Args:
            question: User's question
            max_steps: Maximum number of retrieval steps
            
        Returns:
            Dictionary with final answer and reasoning steps
        """
        reasoning_steps = []
        current_question = question
        
        for step in range(max_steps):
            # Retrieve relevant information
            retrieved_docs = self.retriever.retrieve(current_question, top_k=5)
            
            if not retrieved_docs:
                break
            
            context = self.retriever.retrieve_with_context(current_question, top_k=5)
            
            # Ask LLM if more information is needed
            refinement_prompt = f"""Based on this context:
{context[:1000]}...

Question: {current_question}

Do you have enough information to provide a complete answer? If yes, provide the answer. If no, suggest what additional information would be helpful."""
            
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=refinement_prompt)
            ]
            
            response = self.llm.invoke(messages)
            
            reasoning_steps.append({
                'step': step + 1,
                'question': current_question,
                'retrieved_docs_count': len(retrieved_docs),
                'reasoning': response.content
            })
            
            # Check if the response indicates we have enough information
            if "enough information" in response.content.lower() and "yes" in response.content.lower():
                # Generate final answer
                final_messages = self._create_prompt_with_context(question, context)
                final_response = self.llm.invoke(final_messages)
                
                sources = []
                seen_sources = set()
                for doc in retrieved_docs:
                    source = doc.get('metadata', {}).get('source', 'Unknown')
                    if source not in seen_sources:
                        sources.append({
                            'source': source,
                            'file_name': doc.get('metadata', {}).get('file_name', 'Unknown'),
                            'similarity': doc.get('similarity', 0.0)
                        })
                        seen_sources.add(source)
                
                return {
                    'answer': final_response.content,
                    'sources': sources,
                    'reasoning_steps': reasoning_steps,
                    'steps_used': len(reasoning_steps)
                }
            
            # Otherwise, refine the question based on what's needed
            # This is a simplified version - in production, you'd parse the response better
            current_question = f"{question} (Additional context: {response.content[:200]})"
        
        # If we've exhausted steps, use the last retrieval
        if reasoning_steps:
            last_step = reasoning_steps[-1]
            context = self.retriever.retrieve_with_context(question, top_k=5)
            final_messages = self._create_prompt_with_context(question, context)
            final_response = self.llm.invoke(final_messages)
            
            return {
                'answer': final_response.content,
                'sources': [],
                'reasoning_steps': reasoning_steps,
                'steps_used': len(reasoning_steps)
            }
        
        return {
            'answer': "I couldn't find enough information to answer your question.",
            'sources': [],
            'reasoning_steps': reasoning_steps,
            'steps_used': 0
        }

