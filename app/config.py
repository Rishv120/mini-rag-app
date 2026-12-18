import os

def _f(name, default):
    return type(default)(os.getenv(name, default))

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
INDEX_NAME = os.getenv("PINECONE_INDEX", "mini-rag")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")  # free plan region
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
EMBED_MODEL = os.getenv("COHERE_EMBED_MODEL", "embed-english-v3.0")
RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-english-v3.0")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_DIM = 1024  # embed-english-v3.0
CHUNK_TOKENS = _f("CHUNK_TOKENS", 1000)
CHUNK_OVERLAP_PCT = _f("CHUNK_OVERLAP_PCT", 12)
RETRIEVE_K = _f("RETRIEVE_K", 20)
RERANK_TOP_N = _f("RERANK_TOP_N", 5)
MMR_LAMBDA = _f("MMR_LAMBDA", 0.6)
# Cohere rerank relevance below this => treat as "no answer"
MIN_RELEVANCE = _f("MIN_RELEVANCE", 0.15)
