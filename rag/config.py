"""
RAG Configuration
=================

Contains all configuration variables for:
- Ollama embedding model
- Weaviate Cloud
- document chunking
"""

import os
from dotenv import load_dotenv

load_dotenv()


# -----------------------------
# Ollama Embedding Configuration
# -----------------------------

OLLAMA_EMBED_URL = (
    "http://127.0.0.1:11434/api/embeddings"
)

EMBED_MODEL = "nomic-embed-text"



# -----------------------------
# Weaviate Configuration
# -----------------------------

WEAVIATE_URL = os.getenv(
    "WEAVIATE_URL"
)

WEAVIATE_API_KEY = os.getenv(
    "WEAVIATE_API_KEY"
)


COLLECTION_NAME = "IremboKnowledge"



# -----------------------------
# Document Configuration
# -----------------------------

DOCUMENT_PATH = (
    "documents/supporting_document.txt"
)


CHUNK_SIZE = 500

CHUNK_OVERLAP = 100



# -----------------------------
# Retrieval Configuration
# -----------------------------

TOP_K_RESULTS = 3