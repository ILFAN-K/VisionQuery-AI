import os
import json
import hashlib

import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

KEYFRAME_DIR = "data/keyframes/"
IMAGE_EMBEDDINGS_DIR = "data/embeddings/image/"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def generate_hash_filename(url: str) -> str:
    """
    Generate a unique hash filename based on the URL.
    """
    return hashlib.md5(url.encode("utf-8")).hexdigest()


def generate_keyframe_directory(url: str) -> str:
    """
    Generate the directory path for keyframes based on the URL hash.
    """
    hash_name = generate_hash_filename(url)
    return os.path.join(KEYFRAME_DIR, hash_name)


def load_keyframe_metadata(url: str):
    """
    Loads keyframe metadata from the specific directory for the video URL.
    """
    keyframe_directory = generate_keyframe_directory(url)
    metadata_filename = os.path.join(keyframe_directory, "keyframes_metadata.json")

    if not os.path.exists(metadata_filename):
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_filename}. Make sure keyframes are extracted first."
        )

    with open(metadata_filename, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_image_embeddings(url: str, batch_size: int = 32):
    """
    Generates image embeddings for keyframes extracted from the video corresponding to the URL.
    """
    os.makedirs(IMAGE_EMBEDDINGS_DIR, exist_ok=True)

    metadata = load_keyframe_metadata(url)
    keyframe_directory = generate_keyframe_directory(url)

    images = []
    for frame in metadata:
        path = os.path.join(keyframe_directory, frame["filename"])
        try:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        except Exception as e:
            print(f"Skipping {path}: {e}")

    if not images:
        raise ValueError(f"No valid keyframe images found in {keyframe_directory}.")

    print("Loading CLIP model...")
    try:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEVICE)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    except Exception:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    all_embeddings = []
    for start_idx in range(0, len(images), batch_size):
        batch = images[start_idx:start_idx + batch_size]
        inputs = processor(images=batch, return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            batch_embeddings = model.get_image_features(**inputs)
            # Transformers 5.x returns BaseModelOutputWithPooling; 4.x returns Tensor
            if hasattr(batch_embeddings, "pooler_output"):
                batch_embeddings = batch_embeddings.pooler_output
            elif isinstance(batch_embeddings, (tuple, list)):
                batch_embeddings = batch_embeddings[0]
        all_embeddings.append(batch_embeddings.cpu().numpy())

    embeddings = np.vstack(all_embeddings)
    output_path = os.path.join(IMAGE_EMBEDDINGS_DIR, f"{generate_hash_filename(url)}.npy")
    np.save(output_path, embeddings)
    print(f"Saved image embeddings to {output_path}")

    return output_path


if __name__ == "__main__":
    youtube_url = "https://www.youtube.com/watch?v=dARr3lGKwk8"
    generate_image_embeddings(youtube_url)
