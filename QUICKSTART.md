# Quick Start Guide

Get up and running with Agentic RAG in 5 minutes!

## Prerequisites

- Python 3.8+
- OpenAI API key

## Setup Steps

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file:

```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```

### 3. Ingest Sample Data

```bash
python -m agentic_rag.main ingest sample_data/knowledge_base.txt
```

### 4. Ask Your First Question

```bash
python -m agentic_rag.main query "What is RAG?"
```

### 5. Try Interactive Mode

```bash
python -m agentic_rag.main interactive
```

## Example Session

```bash
# Ingest documents
$ python -m agentic_rag.main ingest sample_data/knowledge_base.txt
Ingesting 1 document(s)...
Processing: sample_data/knowledge_base.txt
  - Created 15 chunks
Successfully ingested 15 chunks!

# Query
$ python -m agentic_rag.main query "How does RAG work?"
Query: How does RAG work?

Answer: RAG works by first retrieving relevant documents from a knowledge base using 
semantic search, then providing those documents as context to a language model...

Sources:
  1. knowledge_base.txt (similarity: 0.892)

# Interactive mode
$ python -m agentic_rag.main interactive
> What are vector embeddings?
Answer: Vector embeddings are numerical representations of text...

> multi
Multi-step mode enabled

> Explain the complete RAG workflow
[Multi-step reasoning displayed]
Final Answer: ...
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Check out [example_usage.py](example_usage.py) for Python API examples
- Customize chunk sizes and retrieval parameters for your use case

Happy querying! 🚀

