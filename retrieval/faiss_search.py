import os
import hashlib

import faiss
import numpy as np
import torch

TEXT_EMBEDDINGS_DIR = "data/embeddings/text/"
IMAGE_EMBEDDINGS_DIR = "data/embeddings/image/"


def generate_hash_filename(url: str) -> str:
    """
    Generates a hash filename for a given URL using the MD5 hash algorithm.

    Args:
        url (str): The URL for which the hash filename needs to be generated.

    Returns:
        str: The MD5 hash of the URL in hexadecimal format.
    """
    return hashlib.md5(url.encode("utf-8")).hexdigest()


def load_embeddings(url: str, modality: str = "text"):
    """
    Loads pre-computed embeddings (either text or image) from disk.

    Args:
        url (str): The URL associated with the embeddings to load.
        modality (str, default="text"): Specifies whether to load "text" or "image" embeddings.

    Returns:
        np.ndarray: The loaded embeddings as a NumPy array.

    Raises:
        FileNotFoundError: If the embeddings file does not exist at the expected location.
    """
    hash_name = generate_hash_filename(url)
    dir_path = TEXT_EMBEDDINGS_DIR if modality == "text" else IMAGE_EMBEDDINGS_DIR
    file_path = os.path.join(dir_path, f"{hash_name}.npy")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Embeddings not found at {file_path}")

    return np.load(file_path)


def build_faiss_index(embeddings: np.ndarray):
    """
    Builds a FAISS index using the L2 (Euclidean) distance metric.

    Args:
        embeddings (np.ndarray): 2D NumPy array with shape (n_samples, embedding_dim).

    Returns:
        faiss.IndexFlatL2: A FAISS index containing the embeddings.
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index


def embed_query_text(query: str, model_name="all-MiniLM-L6-v2"):
    """
    Embeds the input query text into a vector using a cached SentenceTransformer model.

    Args:
        query (str): The query text to be embedded.
        model_name (str, default="all-MiniLM-L6-v2"): SentenceTransformer model name.

    Returns:
        np.ndarray: The embedded query as a NumPy array.
    """
    from models.text_embedding import get_text_embedding_model

    model = get_text_embedding_model(model_name)
    with torch.no_grad():
        return model.encode([query], convert_to_numpy=True)


def search_faiss(index, query_embedding: np.ndarray, top_k=3):
    """
    Performs a search on the FAISS index to find the most similar embeddings to the query.

    Args:
        index (faiss.Index): The FAISS index to search in.
        query_embedding (np.ndarray): The query embedding to search for.
        top_k (int, default=3): The number of top matches to return.

    Returns:
        tuple: (indices, distances) of the valid top matches.
    """
    if index.ntotal == 0 or top_k <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    effective_k = min(top_k, index.ntotal)

    if len(query_embedding.shape) == 2 and query_embedding.shape[0] == 1:
        query_embedding = query_embedding.astype(np.float32)
    else:
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)

    distances, indices = index.search(query_embedding, effective_k)
    valid_mask = indices[0] >= 0
    return indices[0][valid_mask], distances[0][valid_mask]


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=dARr3lGKwk8"
    query = "Who is the narrator of the story?"

    text_embeddings = load_embeddings(url, modality="text")
    index = build_faiss_index(text_embeddings)

    query_emb = embed_query_text(query)
    indices, distances = search_faiss(index, query_emb)

    print("Top matches (indices and distances):")
    for idx, dist in zip(indices, distances):
        print(f"Index {idx} with distance {dist:.4f}")
