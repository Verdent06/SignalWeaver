# models/mpnet_embedder.py
import os

from sentence_transformers import SentenceTransformer


def get_embedder(model_path="sentence-transformers/all-mpnet-base-v2", device=None):
    """
    Load MPNet embedding model for news/article text embeddings.

    Default device is CPU intentionally. On Apple Silicon, SentenceTransformer
    prefers MPS; combined with llama-cpp Metal (n_gpu_layers=-1) that double-
    books GPU memory and OOMs mid-/analyze (kIOGPUCommandBufferCallbackErrorOutOfMemory).
    Override with EMBEDDING_DEVICE=mps only if the LLM is off or on CPU.
    """
    if device is None:
        device = os.getenv("EMBEDDING_DEVICE", "cpu")
    return SentenceTransformer(model_path, device=device)
