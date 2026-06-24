# RAG-Lite: Retrieval-Augmented Generation with LoRA Fine-Tuning

RAG-Lite is an experimental Python project that combines Retrieval-Augmented Generation (RAG), FAISS-based semantic search, FastAPI serving, and parameter-efficient LoRA fine-tuning. The project is designed as a practical learning implementation for building a local question-answering system over custom documents and then adapting a language model with domain-specific QA data.

![RAG-Lite workflow](FlowChart.png)

## Table of Contents

- [Project Objective](#project-objective)
- [What This Project Builds](#what-this-project-builds)
- [System Architecture](#system-architecture)
- [Core Workflow](#core-workflow)
- [Key Components](#key-components)
- [Technology Stack](#technology-stack)
- [Installation](#installation)
- [Usage](#usage)
- [API Server](#api-server)
- [LoRA Fine-Tuning Workflow](#lora-fine-tuning-workflow)
- [Repository Structure](#repository-structure)
- [Current Status and Limitations](#current-status-and-limitations)
- [Future Work](#future-work)
- [License](#license)

## Project Objective

The goal of this project is to build a compact RAG pipeline that can:

1. Load and chunk user-provided documents.
2. Convert text chunks into vector embeddings.
3. Store and search embeddings using FAISS.
4. Retrieve relevant context for a user question.
5. Generate an answer using a Hugging Face language model.
6. Optionally fine-tune a model with LoRA adapters for domain-specific answering.
7. Expose the system through both a command-line interface and an API server.

This project focuses on understanding the end-to-end mechanics of RAG and fine-tuning rather than hiding the workflow behind a managed service.

## What This Project Builds

| Area | Implementation |
| --- | --- |
| Document processing | Text, HTML, CSV, Excel loading with chunking and metadata |
| Embeddings | Sentence Transformers, defaulting to `all-MiniLM-L6-v2` |
| Vector search | FAISS index for similarity search |
| Generation | Hugging Face causal language models through `transformers` |
| Advanced model support | Qwen and Llama-style prompt templates |
| Fine-tuning | LoRA adapters through `peft` |
| Serving | FastAPI server with retrieval and generation endpoints |
| Interfaces | Python package, CLI commands, examples, and API client |

## System Architecture

The system is split into two related layers:

1. **Reusable package (`rag_lite/`)**
   - General-purpose document processing, indexing, retrieval, generation, API, and LoRA utilities.

2. **Experiment scripts (`src/` and `examples/`)**
   - Scripts for ArXiv-style indexing, synthetic QA generation, LoRA training, model evaluation, and serving.

```text
Documents
   |
   v
DocumentProcessor
   |
   v
Text chunks + metadata
   |
   v
SentenceTransformer embeddings
   |
   v
FAISS vector index
   |
   v
Top-k context retrieval
   |
   v
Prompt construction
   |
   v
Base LLM or LoRA-adapted LLM
   |
   v
Answer + retrieved sources
```

## Core Workflow

### 1. Indexing

Input documents are loaded, cleaned, split into chunks, embedded, and saved into a FAISS-backed index.

Main implementation:

- `rag_lite/document_processor.py`
- `rag_lite/indexer.py`
- `rag_lite/cli.py`

### 2. Retrieval

User queries are embedded with the same sentence-transformer model, then compared against the FAISS index to retrieve the most relevant chunks.

Main implementation:

- `DocumentIndexer.search()`

### 3. Generation

Retrieved chunks are inserted into a prompt template and passed to a Hugging Face causal language model.

Main implementation:

- `rag_lite/rag_engine.py`
- `rag_lite/enhanced_rag.py`
- `src/rag_prompts.py`

### 4. Fine-Tuning

The project includes utilities and scripts for generating synthetic QA data and training LoRA adapters on top of a base model.

Main implementation:

- `rag_lite/lora_trainer.py`
- `rag_lite/advanced_models.py`
- `src/train_lora.py`
- `examples/make_synthetic_qa.py`
- `examples/train_lora_on_qa.py`

## Key Components

| Component | File | Responsibility |
| --- | --- | --- |
| Document processor | `rag_lite/document_processor.py` | Loads files, cleans text, and creates overlapping chunks |
| Indexer | `rag_lite/indexer.py` | Creates embeddings, stores documents, and performs FAISS search |
| Basic RAG engine | `rag_lite/rag_engine.py` | Retrieves context and generates answers with a base model |
| Enhanced RAG | `rag_lite/enhanced_rag.py` | Adds advanced model and LoRA support |
| Advanced model wrapper | `rag_lite/advanced_models.py` | Loads Qwen/Llama-style models with optional quantization and LoRA |
| LoRA trainer | `rag_lite/lora_trainer.py` | Formats QA examples and trains PEFT adapters |
| CLI | `rag_lite/cli.py` | Provides index, query, and serve commands |
| API server | `rag_lite/api.py`, `src/rag_server.py` | Serves query endpoints through FastAPI |
| Client | `src/rag_client.py` | Sends interactive or single-query requests to the server |

## Technology Stack

| Category | Tools |
| --- | --- |
| Language | Python |
| Embeddings | `sentence-transformers` |
| Vector database | `faiss-cpu` |
| Language models | Hugging Face `transformers` |
| Fine-tuning | `peft`, LoRA |
| Datasets | Hugging Face `datasets`, NumPy artifacts |
| API | FastAPI, Uvicorn |
| Optimization | Quantization support through `bitsandbytes` |
| Experiment tracking | TensorBoard support |

## Installation

Clone the repository and move into the project package directory:

```bash
git clone https://github.com/Omerlol2004/RAG-Fine_Tuning.git
cd RAG-Fine_Tuning/"Fine-tuning Project"/rag-lite
```

Create and activate an environment:

```bash
conda create -n raglite python=3.10 -y
conda activate raglite
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

On Windows, the provided setup script can also be used:

```bat
setup_env.bat
```

On Linux or macOS:

```bash
chmod +x setup_env.sh
./setup_env.sh
```

## Usage

### Index Documents

```bash
python -m rag_lite.cli index \
  --input /path/to/documents \
  --output artifacts/my_index \
  --recursive
```

This command:

- Loads files from the input path.
- Splits them into chunks.
- Creates embeddings.
- Saves the FAISS index and document metadata.

### Query an Index

Run a single query:

```bash
python -m rag_lite.cli query \
  --model-dir artifacts/my_index \
  --query "What is the main topic of these documents?"
```

Start interactive mode:

```bash
python -m rag_lite.cli query --model-dir artifacts/my_index
```

### Use the Python Package

```python
from rag_lite.document_processor import DocumentProcessor
from rag_lite.indexer import DocumentIndexer
from rag_lite.rag_engine import RAGEngine

processor = DocumentProcessor(chunk_size=200, chunk_overlap=20)
documents = processor.load_file("notes.txt")

indexer = DocumentIndexer()
indexer.add_documents(documents)

engine = RAGEngine(indexer=indexer, model_name="gpt2", top_k=5)
response = engine.generate("What are the key ideas?")

print(response["answer"])
```

## API Server

Start the package API server:

```bash
python -m rag_lite.cli serve \
  --model-dir artifacts/my_index \
  --host 127.0.0.1 \
  --port 8000
```

The streamlined server in `src/` can also be used for experiments with fine-tuned model artifacts:

```bash
python src/start_server.py --model qwen
```

Query the server:

```bash
python src/rag_client.py --query "What are neural networks?"
```

Or start the interactive client:

```bash
python src/rag_client.py
```

### Main Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check whether the service is running |
| `POST` | `/query` | Submit a user question and receive an answer with retrieved documents |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"What is quantum computing?\"}"
```

## LoRA Fine-Tuning Workflow

The repository includes a fine-tuning path for adapting a model to domain-specific question-answering data.

### 1. Build or Load an Index

For the ArXiv example:

```bash
python examples/build_arxiv_index.py
```

Expected artifacts include:

```text
artifacts/
|-- abstracts.npy
`-- arxiv.faiss
```

### 2. Generate Synthetic QA Data

```bash
python examples/make_synthetic_qa.py
```

This creates:

```text
artifacts/train_qa.json
```

### 3. Train a LoRA Adapter

```bash
python src/train_lora.py \
  --base qwen \
  --epochs 3 \
  --json artifacts/train_qa.json
```

The adapter is saved under the configured artifacts directory.

### 4. Evaluate or Serve the Fine-Tuned Model

```bash
python examples/evaluate_trained_model.py
python src/start_server.py --model qwen
```

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- FlowChart.png
`-- Fine-tuning Project/
    `-- rag-lite/
        |-- rag_lite/
        |   |-- document_processor.py
        |   |-- indexer.py
        |   |-- rag_engine.py
        |   |-- enhanced_rag.py
        |   |-- advanced_models.py
        |   |-- lora_trainer.py
        |   |-- api.py
        |   `-- cli.py
        |-- src/
        |   |-- train_lora.py
        |   |-- rag_server.py
        |   |-- rag_client.py
        |   |-- start_server.py
        |   `-- rag_prompts.py
        |-- examples/
        |   |-- simple_example.py
        |   |-- custom_documents_example.py
        |   |-- build_arxiv_index.py
        |   |-- make_synthetic_qa.py
        |   |-- train_lora_on_qa.py
        |   |-- evaluate_trained_model.py
        |   `-- web_app_example/
        |-- setup.py
        |-- requirements.txt
        |-- setup_env.bat
        `-- setup_env.sh
```

## Current Status and Limitations

This project is best understood as a functional prototype and learning-oriented implementation.

Current strengths:

- Clear separation between document processing, indexing, generation, serving, and training.
- Working CLI structure for indexing and querying.
- FastAPI support for serving RAG responses.
- LoRA training utilities for PEFT-based experimentation.
- Examples for simple documents, custom corpora, ArXiv-style data, and web usage.

Known limitations:

- The repository does not currently include benchmark results comparing base RAG vs LoRA-adapted RAG.
- Some scripts expect generated local artifacts such as `artifacts/arxiv.faiss`, `artifacts/abstracts.npy`, or LoRA output folders.
- Large models such as Qwen or Llama require significant GPU memory and may need Hugging Face access permissions.
- PDF loading is marked as a future extension in the document processor.
- The current server includes fallback mock documents when real artifacts are missing, which is useful for testing but should be replaced for production usage.
- The project folder contains spaces in its path (`Fine-tuning Project/rag-lite`), so shell commands should quote the path when needed.

## Future Work

1. Add quantitative evaluation:
   - Retrieval precision or recall.
   - Answer faithfulness.
   - Hallucination rate.
   - Latency and memory usage.
   - Base model vs LoRA-adapted model comparison.

2. Improve data ingestion:
   - Add PDF support.
   - Add Markdown support.
   - Add configurable chunking strategies.
   - Store richer metadata for citations.

3. Improve retrieval quality:
   - Add cosine/IP index configuration consistently.
   - Add reranking.
   - Add relevance thresholds per corpus.
   - Add source citation formatting.

4. Improve fine-tuning workflow:
   - Add train/eval split generation.
   - Track training metrics in the README.
   - Add reproducible LoRA config files.
   - Include example evaluation outputs.

5. Improve deployment readiness:
   - Add `.env.example`.
   - Add Docker support.
   - Add `.gitignore`.
   - Add tests for indexing, querying, and API responses.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
