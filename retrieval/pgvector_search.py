import os
import hashlib

import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv
import torch

# Load environment variables for database connection
load_dotenv()

# Default connection parameters (can be overridden by environment variables)
DB_NAME = os.getenv("DB_NAME", "visionquery_ai")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "password")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

TEXT_EMBEDDINGS_DIR = "data/embeddings/text/"
IMAGE_EMBEDDINGS_DIR = "data/embeddings/image/"


def generate_hash_filename(url: str) -> str:
    """
    Generates a hash filename for a given URL using the MD5 hash algorithm.
    """
    return hashlib.md5(url.encode("utf-8")).hexdigest()


def load_embeddings(url: str, modality: str = "text"):
    """
    Loads pre-computed embeddings (either text or image) from disk.
    """
    hash_name = generate_hash_filename(url)
    dir_path = TEXT_EMBEDDINGS_DIR if modality == "text" else IMAGE_EMBEDDINGS_DIR
    file_path = os.path.join(dir_path, f"{hash_name}.npy")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Embeddings not found at {file_path}")

    return np.load(file_path)


def get_db_connection():
    """
    Establishes a connection to the PostgreSQL database.
    """
    try:
        return psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
            connect_timeout=5,
        )
    except Exception as e:
        raise RuntimeError(f"Error connecting to PostgreSQL database: {e}") from e


def init_pgvector_database(conn=None):
    """
    Initializes the database by:
    1. Creating the pgvector extension if it does not exist
    2. Creating tables for text (384-dim) and image (512-dim) embeddings
    3. Setting up IVFFLAT indexes on the embedding columns
    """
    conn_provided = conn is not None
    if not conn_provided:
        conn = get_db_connection()

    try:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

            cur.execute("""
                CREATE TABLE IF NOT EXISTS text_embeddings (
                    id SERIAL PRIMARY KEY,
                    video_url TEXT NOT NULL,
                    segment_id INTEGER NOT NULL,
                    embedding vector(384) NOT NULL
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS image_embeddings (
                    id SERIAL PRIMARY KEY,
                    video_url TEXT NOT NULL,
                    keyframe_id INTEGER NOT NULL,
                    embedding vector(512) NOT NULL
                );
            """)

            cur.execute("""
                SELECT indexname FROM pg_indexes
                WHERE indexname = 'text_embeddings_ivfflat_idx';
            """)
            if cur.fetchone() is None:
                cur.execute("""
                    CREATE INDEX text_embeddings_ivfflat_idx ON text_embeddings
                    USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
                """)

            cur.execute("""
                SELECT indexname FROM pg_indexes
                WHERE indexname = 'image_embeddings_ivfflat_idx';
            """)
            if cur.fetchone() is None:
                cur.execute("""
                    CREATE INDEX image_embeddings_ivfflat_idx ON image_embeddings
                    USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
                """)

            conn.commit()
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Error initializing pgvector database: {e}") from e
    finally:
        if not conn_provided:
            conn.close()


def store_embeddings_in_pgvector(url, embeddings, modality="text"):
    """
    Stores the embeddings in the PostgreSQL database with pgvector.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            init_pgvector_database(conn)

            table_name = "text_embeddings" if modality == "text" else "image_embeddings"
            segment_col = "segment_id" if modality == "text" else "keyframe_id"

            cur.execute(f"DELETE FROM {table_name} WHERE video_url = %s", (url,))

            data = [
                (url, i, embeddings[i].astype(float).tolist())
                for i in range(len(embeddings))
            ]

            execute_values(
                cur,
                f"INSERT INTO {table_name} (video_url, {segment_col}, embedding) VALUES %s",
                data,
                template="(%s, %s, %s::vector)",
            )

            conn.commit()
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Error storing embeddings in pgvector: {e}") from e
    finally:
        conn.close()


def embed_query_text(query: str, model_name="all-MiniLM-L6-v2"):
    """
    Embeds the input query text into a vector using a cached SentenceTransformer model.
    """
    from models.text_embedding import get_text_embedding_model

    model = get_text_embedding_model(model_name)
    with torch.no_grad():
        return model.encode([query], convert_to_numpy=True)


def search_pgvector(query_embedding: np.ndarray, url: str, modality="text", top_k=3):
    """
    Performs a similarity search in the PostgreSQL database with pgvector.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            query_vector = query_embedding.reshape(-1).astype(float).tolist()

            table_name = "text_embeddings" if modality == "text" else "image_embeddings"
            segment_col = "segment_id" if modality == "text" else "keyframe_id"

            query = f"""
                SELECT {segment_col}, embedding <-> %s::vector AS distance
                FROM {table_name}
                WHERE video_url = %s
                ORDER BY distance ASC
                LIMIT %s;
            """

            cur.execute(query, (query_vector, url, top_k))
            results = cur.fetchall()

            indices = [result[0] for result in results]
            distances = [result[1] for result in results]

            return indices, distances
    except Exception as e:
        raise RuntimeError(f"Error searching pgvector database: {e}") from e
    finally:
        conn.close()


def load_or_create_pgvector_index(url, modality="text"):
    """
    Loads the embeddings from disk and stores them in pgvector database if not already present.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            init_pgvector_database(conn)
            table_name = "text_embeddings" if modality == "text" else "image_embeddings"
            cur.execute(f"SELECT COUNT(*) FROM {table_name} WHERE video_url = %s", (url,))
            count = cur.fetchone()[0]

            if count == 0:
                embeddings = load_embeddings(url, modality)
                store_embeddings_in_pgvector(url, embeddings, modality)
                print(f"Loaded and stored {modality} embeddings for {url} in pgvector database")
            else:
                print(f"Using existing {modality} embeddings from pgvector database for {url}")
    except Exception as e:
        raise RuntimeError(f"Error loading or creating pgvector index: {e}") from e
    finally:
        conn.close()


if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=dARr3lGKwk8"
    query = "Who is the narrator of the story?"

    init_pgvector_database()

    try:
        load_or_create_pgvector_index(url, modality="text")
        query_emb = embed_query_text(query)
        indices, distances = search_pgvector(query_emb, url, top_k=3)

        print("Top matches (indices and distances):")
        for idx, dist in zip(indices, distances):
            print(f"Index {idx} with distance {dist:.4f}")
    except Exception as e:
        print(f"Error: {e}")
