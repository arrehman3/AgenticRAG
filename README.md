# Agentic RAG: Advanced Retrieval-Augmented Generation System

A complete, production-ready Retrieval-Augmented Generation (RAG) system with agentic capabilities. This system combines document retrieval, vector embeddings, and large language models to provide intelligent, context-aware responses.

## 🌟 Features

- **Document Processing**: Intelligent chunking and document loading with configurable parameters
- **Vector Storage**: ChromaDB integration for efficient similarity search
- **Embeddings**: OpenAI embeddings for semantic document representation
- **Retrieval System**: Advanced retrieval with similarity scoring and filtering
- **Agentic Capabilities**: Multi-step reasoning and iterative refinement
- **CLI Interface**: Easy-to-use command-line interface
- **Interactive Mode**: Real-time query interface
- **Extensible Architecture**: Modular design for easy customization

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Architecture](#architecture)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- OpenAI API key
- pip (Python package manager)

### Step 1: Clone or Navigate to the Project

```bash
cd AgenticRAG
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install as a package:

```bash
pip install -e .
```

### Step 3: Set Up Environment Variables

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit the `.env` file and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4-turbo-preview
TEMPERATURE=0.7
MAX_TOKENS=2000
CHROMA_DB_PATH=./chroma_db
```

## 🎯 Quick Start

### 1. Ingest Documents

First, add documents to your knowledge base:

```bash
python -m agentic_rag.main ingest document1.txt document2.pdf --chunk-size 1000 --chunk-overlap 200
```

Or using the installed command:

```bash
agentic-rag ingest document1.txt document2.pdf
```

### 2. Query the System

Ask questions based on your documents:

```bash
python -m agentic_rag.main query "What is the main topic of the documents?"
```

Or:

```bash
agentic-rag query "What is the main topic of the documents?"
```

### 3. Interactive Mode

Start an interactive session:

```bash
python -m agentic_rag.main interactive
```

In interactive mode:
- Type your questions and get immediate answers
- Type `multi` to toggle multi-step reasoning mode
- Type `quit` to exit

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | Your OpenAI API key (required) | - |
| `EMBEDDING_MODEL` | Embedding model to use | `text-embedding-3-small` |
| `LLM_MODEL` | Language model for generation | `gpt-4-turbo-preview` |
| `TEMPERATURE` | Sampling temperature | `0.7` |
| `MAX_TOKENS` | Maximum tokens in response | `2000` |
| `CHROMA_DB_PATH` | Path to ChromaDB storage | `./chroma_db` |

### Chunking Parameters

- **chunk_size**: Size of each text chunk in characters (default: 1000)
- **chunk_overlap**: Overlap between chunks in characters (default: 200)

## 📖 Usage

### Command-Line Interface

#### Ingest Documents

```bash
agentic-rag ingest <file1> [file2] ... [options]
```

Options:
- `--collection`: Collection name (default: `agentic_rag`)
- `--db-path`: Database path (default: `./chroma_db`)
- `--chunk-size`: Chunk size in characters (default: 1000)
- `--chunk-overlap`: Chunk overlap in characters (default: 200)

Example:
```bash
agentic-rag ingest data/sample.txt --chunk-size 1500 --chunk-overlap 300
```

#### Query System

```bash
agentic-rag query "<question>" [options]
```

Options:
- `--collection`: Collection name (default: `agentic_rag`)
- `--db-path`: Database path (default: `./chroma_db`)
- `--top-k`: Number of documents to retrieve (default: 5)
- `--multi-step`: Enable multi-step reasoning

Example:
```bash
agentic-rag query "Explain the key concepts" --top-k 10 --multi-step
```

#### Interactive Mode

```bash
agentic-rag interactive [options]
```

Options:
- `--collection`: Collection name
- `--db-path`: Database path
- `--top-k`: Number of documents to retrieve

In interactive mode:
- Type `multi` to toggle multi-step reasoning
- Type `quit` or `exit` to leave

### Python API

```python
from agentic_rag.document_loader import DocumentLoader
from agentic_rag.vector_store import VectorStore
from agentic_rag.retriever import Retriever
from agentic_rag.agent import AgenticRAGAgent

# Load and chunk documents
loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
chunks = loader.load_and_chunk("document.txt")

# Initialize vector store
vector_store = VectorStore(
    collection_name="my_collection",
    persist_directory="./chroma_db"
)
vector_store.add_documents(chunks)

# Create retriever
retriever = Retriever(vector_store, top_k=5)

# Create agent
agent = AgenticRAGAgent(retriever=retriever)

# Query
result = agent.query("What is this document about?")
print(result['answer'])

# Multi-step query
result = agent.multi_step_query("Complex question requiring reasoning", max_steps=3)
print(result['answer'])
```

## 🏗️ Architecture

### Components

1. **DocumentLoader** (`document_loader.py`)
   - Loads documents from files
   - Chunks text intelligently with overlap
   - Preserves metadata

2. **VectorStore** (`vector_store.py`)
   - Manages ChromaDB integration
   - Handles embeddings with OpenAI
   - Persists vector database

3. **Retriever** (`retriever.py`)
   - Performs similarity search
   - Filters and ranks results
   - Combines context from multiple chunks

4. **AgenticRAGAgent** (`agent.py`)
   - Orchestrates retrieval and generation
   - Supports single and multi-step reasoning
   - Provides source citations

### Data Flow

```
Document → Loader → Chunks → VectorStore → Embeddings → ChromaDB
                                                              ↓
User Query → Agent → Retriever → VectorStore → Relevant Chunks
                                                              ↓
                          LLM ← Context + Query ← Combined Context
                                                              ↓
                                                           Answer
```

## 📚 API Reference

### DocumentLoader

```python
loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
chunks = loader.load_and_chunk("file.txt", metadata={"author": "John"})
```

### VectorStore

```python
vector_store = VectorStore(
    collection_name="rag",
    persist_directory="./db",
    embedding_model="text-embedding-3-small"
)
ids = vector_store.add_documents(chunks)
results = vector_store.similarity_search("query", k=5)
```

### Retriever

```python
retriever = Retriever(vector_store, top_k=5)
docs = retriever.retrieve("query", top_k=10, score_threshold=0.5)
context = retriever.retrieve_with_context("query", top_k=5)
```

### AgenticRAGAgent

```python
agent = AgenticRAGAgent(
    retriever=retriever,
    model="gpt-4-turbo-preview",
    temperature=0.7,
    max_tokens=2000
)

# Simple query
result = agent.query("question", top_k=5, use_retrieval=True)

# Multi-step reasoning
result = agent.multi_step_query("complex question", max_steps=3)
```

## 💡 Examples

### Example 1: Basic Document Q&A

```python
# Ingest documents
from agentic_rag.main import ingest_documents
ingest_documents(["knowledge_base.txt"])

# Query
from agentic_rag.main import query_system
result = query_system("What are the main points?")
```

### Example 2: Custom Retrieval

```python
from agentic_rag.vector_store import VectorStore
from agentic_rag.retriever import Retriever

vector_store = VectorStore(collection_name="custom")
retriever = Retriever(vector_store, top_k=10)

# Filter by metadata
docs = retriever.retrieve(
    "query",
    filter={"source": "specific_file.txt"}
)
```

### Example 3: Programmatic Usage

See `example_usage.py` for a complete example:

```bash
python example_usage.py
```

## 🔧 Troubleshooting

### Common Issues

#### 1. "OPENAI_API_KEY not found"

**Solution**: Make sure your `.env` file exists and contains your API key:
```bash
echo "OPENAI_API_KEY=your_key_here" > .env
```

#### 2. "No module named 'agentic_rag'"

**Solution**: Install the package:
```bash
pip install -e .
```

Or use the module path:
```bash
python -m agentic_rag.main query "question"
```

#### 3. ChromaDB Permission Errors

**Solution**: Ensure write permissions for the database directory:
```bash
chmod 755 ./chroma_db
```

#### 4. Empty Retrieval Results

**Possible causes**:
- No documents ingested
- Query doesn't match any documents
- Score threshold too high

**Solution**: 
- Verify documents were ingested: check collection stats
- Lower the score threshold
- Try different query phrasings

#### 5. High Memory Usage

**Solution**: 
- Reduce chunk size
- Use smaller embedding models
- Limit top_k parameter

## 📊 Performance Tips

1. **Chunk Size**: Optimal chunk size depends on your documents. Start with 1000 characters and adjust based on results.

2. **Top-K**: More documents (higher top_k) improve recall but may reduce precision. Start with 5-10.

3. **Embedding Model**: `text-embedding-3-small` is faster and cheaper, while `text-embedding-3-large` offers better quality.

4. **Multi-step Reasoning**: Use for complex questions that require synthesizing information from multiple sources.

## 🧪 Testing

Run the example script to verify installation:

```bash
python example_usage.py
```

This will:
1. Create a sample document
2. Ingest it into the vector store
3. Perform several queries
4. Demonstrate multi-step reasoning

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Support

For issues, questions, or contributions, please open an issue on the project repository.

## 🔮 Future Enhancements

- [ ] Support for more document formats (PDF, DOCX, etc.)
- [ ] Web interface
- [ ] Batch processing
- [ ] Advanced filtering options
- [ ] Integration with more vector databases
- [ ] Support for other LLM providers

---

**Happy Querying! 🚀**

