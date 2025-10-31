"""
Document loading and chunking utilities for Agentic RAG.
"""

from typing import List, Optional
from pathlib import Path
import mimetypes


class DocumentLoader:
    """Loads and chunks documents for vector storage."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document loader.
        
        Args:
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def load_file(self, file_path: str) -> str:
        """
        Load content from a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            File content as string
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        mime_type, _ = mimetypes.guess_type(file_path)
        
        # Handle text files
        if mime_type and mime_type.startswith('text/'):
            encoding = 'utf-8'
            try:
                with open(path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                # Try with different encoding
                with open(path, 'r', encoding='latin-1') as f:
                    return f.read()
        
        # Default: try to read as text
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        # Split on paragraphs first for better semantic boundaries
        paragraphs = text.split('\n\n')
        current_chunk = ""
        current_start = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph would exceed chunk size, save current chunk
            if current_chunk and len(current_chunk) + len(para) + 2 > self.chunk_size:
                chunk_metadata = {
                    'start_char': current_start,
                    'end_char': current_start + len(current_chunk),
                    'chunk_index': len(chunks),
                    **(metadata or {})
                }
                chunks.append({
                    'text': current_chunk.strip(),
                    'metadata': chunk_metadata
                })
                
                # Start new chunk with overlap
                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                current_chunk = overlap_text + "\n\n" + para
                current_start = current_start + len(current_chunk) - len(overlap_text) - len(para) - 2
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                    current_start = start
            
            # If paragraph itself is larger than chunk size, split it by sentences
            if len(current_chunk) > self.chunk_size:
                sentences = para.split('. ')
                temp_chunk = ""
                for sentence in sentences:
                    if len(temp_chunk) + len(sentence) + 2 > self.chunk_size and temp_chunk:
                        chunk_metadata = {
                            'start_char': current_start,
                            'end_char': current_start + len(temp_chunk),
                            'chunk_index': len(chunks),
                            **(metadata or {})
                        }
                        chunks.append({
                            'text': temp_chunk.strip(),
                            'metadata': chunk_metadata
                        })
                        temp_chunk = sentence + ". "
                        current_start = current_start + len(temp_chunk)
                    else:
                        temp_chunk += (sentence + ". ") if not temp_chunk else (" " + sentence + ". ")
                current_chunk = temp_chunk
        
        # Add final chunk
        if current_chunk.strip():
            chunk_metadata = {
                'start_char': current_start,
                'end_char': current_start + len(current_chunk),
                'chunk_index': len(chunks),
                **(metadata or {})
            }
            chunks.append({
                'text': current_chunk.strip(),
                'metadata': chunk_metadata
            })
        
        return chunks
    
    def load_and_chunk(self, file_path: str, metadata: Optional[dict] = None) -> List[dict]:
        """
        Load a file and return chunked content.
        
        Args:
            file_path: Path to the file
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of chunk dictionaries
        """
        content = self.load_file(file_path)
        
        file_metadata = {
            'source': str(file_path),
            'file_name': Path(file_path).name,
            **(metadata or {})
        }
        
        return self.chunk_text(content, file_metadata)

