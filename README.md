# VisionQuery AI — Multimodal Video Retrieval & Question Answering

**VisionQuery AI** is a customized multimodal video question-answering (Video RAG) system that lets users ask natural-language questions about YouTube videos and jump directly to timestamped answers with confidence scoring. It combines Whisper audio transcription, OpenCV keyframe extraction, dense and lexical retrieval backends (FAISS, PostgreSQL `pgvector`, BM25, and TF-IDF), and an interactive Streamlit chat interface.

> **Developer (Customized Version):** Mohhamed Ilfan K.  
> **Based on:** Original **VideoRAG** project (MIT License). See [Attribution & License](#attribution--license).

---

## Overview

Long educational talks, lectures, and technical videos are difficult to search manually. **VisionQuery AI** automates the end-to-end indexing and querying pipeline:

1. Downloads a YouTube video (or uses a cached local copy keyed by URL MD5 hash).
2. Transcribes spoken audio into timestamped segments using OpenAI Whisper.
3. Extracts periodic keyframes using OpenCV and stores keyframe metadata.
4. Builds searchable text indices (and optional CLIP visual embeddings / `pgvector` database storage).
5. Answers user questions in a conversational Streamlit UI with confidence scores and direct video segment playback starting at the matched timestamp.

---

## Features

- **Automated YouTube Ingestion**: Downloads videos via `yt-dlp`, transcribes speech with OpenAI `whisper`, and segments transcripts into searchable timestamped chunks.
- **Keyframe & Multimodal Embedding Support**: Extracts periodic keyframes with OpenCV and supports both `all-MiniLM-L6-v2` text embeddings and CLIP (`openai/clip-vit-base-patch32`) image embeddings.
- **Multi-Backend Retrieval Factory**:
  - **FAISS Flat (In-Memory)**: Fast L2 vector similarity search (no external database required).
  - **PostgreSQL `pgvector` (IVFFLAT)**: Optional persistent database-backed vector search.
  - **BM25 Okapi**: Probabilistic lexical search with stopword filtering and query-term coverage scoring.
  - **TF-IDF**: Cosine-similarity lexical search using `scikit-learn`.
- **Interactive Streamlit UI**: Chat interface with confidence thresholding, low-confidence abstention warnings, and inline timestamped video segment playback.

---

## Architecture

1. **Data Processing Pipeline** (`models/`)
   - Video download via `yt-dlp` and audio transcription via OpenAI `whisper` (`whisper_transcriber.py`)
   - Periodic keyframe extraction via OpenCV (`keyframe_extractor.py`)
2. **Embedding Generation** (`models/`)
   - Cached SentenceTransformer (`all-MiniLM-L6-v2`) text embeddings (`text_embedding.py`)
   - Batched CLIP (`openai/clip-vit-base-patch32`) keyframe embeddings (`image_embedding.py`)
3. **Retrieval Layer** (`retrieval/`)
   - Unified `RetrievalFactory` switching across FAISS, PostgreSQL `pgvector`, BM25, and TF-IDF (`retrieval_factory.py`)
4. **Web Interface** (`app/`)
   - Streamlit chat UI (`chat_interface.py`), timestamped video player (`video_player.py`), and custom theme (`style.css`)

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / UI** | Streamlit, Custom CSS (`Poppins` theme) |
| **Speech & Video Processing** | OpenAI Whisper, `yt-dlp`, OpenCV (`opencv-python`), FFmpeg |
| **Embeddings & Deep Learning** | PyTorch, `sentence-transformers` (`all-MiniLM-L6-v2`), HuggingFace `transformers` (`CLIPModel` / `CLIPProcessor`), Pillow |
| **Vector & Lexical Retrieval** | `faiss-cpu`, PostgreSQL + `pgvector` (`psycopg2-binary`), `rank-bm25`, `scikit-learn` (TF-IDF), NLTK |
| **Configuration & Data** | `python-dotenv`, NumPy, JSON |

---

## Original Contributions & Enhancements (Mohhamed Ilfan K.)

Key enhancements, bug fixes, and engineering improvements implemented in **VisionQuery AI**:

- **Rebranding & UI Reliability**:
  - Updated application branding, page metadata, sidebar, welcome banner, and stylesheet comments to **VisionQuery AI**.
  - Replaced manual `last_query` tracking with `st.form(..., clear_on_submit=True)` and escaped HTML (`html.escape`) in chat messages to prevent XSS/layout issues and phantom re-queries after clearing chat.
  - Lazy-loaded heavy ML modules (`torch`, `whisper`, `sentence-transformers`) inside action handlers so Streamlit boots rapidly instead of blocking initial render.
- **Retrieval & Ranking Fixes**:
  - Fixed inverted confidence scaling in `app/main.py` (`compute_confidence`) for **BM25** and **TF-IDF** so higher relevance consistently yields higher confidence.
  - Enhanced **BM25** (`retrieval/bm25_search.py`) with English stopword filtering, query-term coverage weighting (preventing false high-confidence matches on common stopwords), and an offline regex tokenizer fallback when NLTK `punkt` data is unavailable.
  - Guarded against FAISS `-1` padding indices when a video has fewer segments than `top_k`.
  - Scoped **BM25** and **TF-IDF** cached indices per video URL hash (`data/embeddings/bm25/` and `data/embeddings/tfidf/`) to prevent cross-video cache collisions.
- **Database, Compatibility & Pipeline Fixes**:
  - Fixed the broken `setup_database_connection` import in `app/main.py` to call `init_pgvector_database()`, and added `connect_timeout=5` so the app remains responsive when PostgreSQL is not configured.
  - Fixed `pgvector` vector serialization (`.tolist()` + `::vector` cast) and updated `image_embeddings` schema to `vector(512)` to match CLIP ViT-B/32 output dimensions.
  - Updated `models/image_embedding.py` to unwrap `BaseModelOutputWithPooling.pooler_output` (required for `transformers` 5.x compatibility while remaining compatible with 4.x tensors) and added batched inference.
  - Added module-level model caching with offline-first (`local_files_only=True`) fallback for SentenceTransformer and CLIP to eliminate repeated model reloads and network retry delays.
  - Fixed `models/whisper_transcriber.py` (`segment_transcript`) so trailing transcript segments shorter than `chunk_size` are preserved, and added automatic Windows FFmpeg path discovery (`WinGet\Links` and standard install paths).
  - Fixed `models/keyframe_extractor.py` (`keyframes_metadata.json` verification and invalid FPS guards).
- **Repository Hygiene & Packaging**:
  - Removed unused direct dependencies (`matplotlib`, `pandas`, `tqdm`, `pgvector` Python wrapper) from `requirements.txt`.
  - Added `.env.example`, `LICENSE`, `.gitkeep` folder placeholders, and an expanded `.gitignore` excluding virtual environments, secrets, model weights, downloaded videos, keyframes, and generated embeddings.

---

## Installation

1. **Clone or download this repository**:
   ```bash
   git clone https://github.com/<your-username>/VisionQuery-AI.git
   cd VisionQuery-AI
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install FFmpeg** (required by OpenAI Whisper):
   - **Windows**: `winget install Gyan.FFmpeg` (or download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to `PATH`)
   - **macOS**: `brew install ffmpeg`
   - **Ubuntu/Debian**: `sudo apt-get install ffmpeg`

5. **Optional — Configure PostgreSQL with `pgvector`**:
   *(Not required for FAISS, BM25, or TF-IDF retrieval.)*
   - Install PostgreSQL 12+ and the [pgvector extension](https://github.com/pgvector/pgvector#installation).
   - Create a database (default name: `visionquery_ai`).
   - Copy `.env.example` to `.env` and fill in your local credentials:
     ```bash
     cp .env.example .env
     ```

---

## Usage

1. **Launch the Streamlit application**:
   ```bash
   streamlit run app/main.py
   ```

2. **Process and query a video**:
   - Paste a YouTube URL in the sidebar under **Video Source**.
   - Choose a retrieval backend (**FAISS Flat**, **BM25 Okapi**, **TF-IDF**, or **PostgreSQL pgvector**).
   - Click **Load Video** to download, transcribe, extract keyframes, and build the index.
   - Ask questions in the chat box to view timestamped transcript answers, confidence scores, and inline video segment playback.

---

## Project Structure

```text
VisionQuery-AI/
├── app/
│   ├── __init__.py
│   ├── main.py                # Streamlit app entry point & QA orchestration
│   ├── chat_interface.py      # Chat history, welcome banner, and query form
│   ├── video_player.py        # Timestamped video segment playback helpers
│   └── style.css              # VisionQuery AI custom purple theme
├── models/
│   ├── __init__.py
│   ├── whisper_transcriber.py # YouTube download, Whisper transcription & chunking
│   ├── keyframe_extractor.py  # Periodic OpenCV keyframe extraction
│   ├── text_embedding.py      # Cached SentenceTransformer text embeddings
│   └── image_embedding.py     # Batched CLIP image embeddings (Transformers 4.x & 5.x)
├── retrieval/
│   ├── __init__.py
│   ├── retrieval_factory.py   # Unified factory across all retrieval methods
│   ├── faiss_search.py        # In-memory FAISS L2 similarity search
│   ├── pgvector_search.py     # Optional PostgreSQL/pgvector IVFFLAT search
│   ├── bm25_search.py         # Per-video Okapi BM25 lexical retrieval
│   └── tfidf_search.py        # Per-video TF-IDF cosine-similarity retrieval
├── data/
│   ├── gold_set.json          # Evaluation question set (answerable & unanswerable)
│   ├── raw_video/.gitkeep     # Downloaded videos (ignored by Git)
│   ├── transcripts/.gitkeep   # Generated transcripts (ignored by Git)
│   ├── keyframes/.gitkeep     # Extracted keyframes (ignored by Git)
│   └── embeddings/
│       ├── text/.gitkeep      # Text embeddings (ignored by Git)
│       └── image/.gitkeep     # Image embeddings (ignored by Git)
├── .env.example               # Environment variable template
├── .gitignore                 # Excludes venvs, secrets, weights, media & cache files
├── LICENSE                    # MIT License with original & derivative attribution
├── README.md                  # Project documentation
└── requirements.txt           # Cleaned Python dependencies
```

---

## Attribution & License

- **Original Project**: Based on the open-source **VideoRAG** project, licensed under the **MIT License**.
- **Customized Derivative**: **VisionQuery AI** by **Mohhamed Ilfan K.**
- See [LICENSE](LICENSE) for the full MIT License text and copyright notices.
