"""Download the embedding and reranker models into HF_HOME (used at image build)."""

from sentence_transformers import CrossEncoder, SentenceTransformer

SentenceTransformer("BAAI/bge-small-en-v1.5")
CrossEncoder("BAAI/bge-reranker-base")
print("models cached")
