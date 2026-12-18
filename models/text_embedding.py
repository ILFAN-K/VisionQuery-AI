import os
import json
import hashlib

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

TRANSCRIPT_DIR = "data/transcripts/"
TEXT_EMBEDDINGS_DIR = "data/embeddings/text/"
_MODEL_CACHE = {}


def get_text_embedding_model(model_name="all-MiniLM-L6-v2", device=None):
    """Load and cache SentenceTransformer, preferring local cache before network lookup."""
    cache_key = (model_name, str(device))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    kwargs = {"device": device} if device is not None else {}
    try:
        model = SentenceTransformer(model_name, local_files_only=True, **kwargs)
    except Exception:
        try:
            model = SentenceTransformer(model_name, **kwargs)
        except NotImplementedError:
            cpu_device = torch.device("cpu")
            model = SentenceTransformer(model_name, device=cpu_device)

    _MODEL_CACHE[cache_key] = model
    return model


def generate_hash_filename(url: str) -> str:
    """Generate a unique MD5 hash identifier for a video URL."""
    return hashlib.md5(url.encode("utf-8")).hexdigest()


def load_transcript(url: str):
    """Load segmented transcript JSON for a given video URL."""
    hash_name = generate_hash_filename(url)
    path = os.path.join(TRANSCRIPT_DIR, f"{hash_name}_segments.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_text_embeddings(url: str, model_name="all-MiniLM-L6-v2"):
    """Generate and save SentenceTransformer embeddings for transcript segments."""
    os.makedirs(TEXT_EMBEDDINGS_DIR, exist_ok=True)
    transcript = load_transcript(url)
    if not transcript:
        raise ValueError("Transcript is empty; cannot generate text embeddings.")

    texts = [segment["text"] for segment in transcript]
    print(f"Loading text embedding model: {model_name}")
    model = get_text_embedding_model(model_name)
    with torch.no_grad():
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

    output_path = os.path.join(TEXT_EMBEDDINGS_DIR, f"{generate_hash_filename(url)}.npy")
    np.save(output_path, embeddings)
    print(f"Saved text embeddings to {output_path}")

    return output_path


if __name__ == "__main__":
    youtube_url = "https://www.youtube.com/watch?v=dARr3lGKwk8"
    generate_text_embeddings(youtube_url)
