import html
import json
import os
import sys

import streamlit as st

# Add project root to path to allow importing from other directories
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.retrieval_factory import RetrievalFactory, RetrievalMethod

from app.chat_interface import (
    initialize_chat_state,
    display_chat_history,
    chat_input_section,
    add_message_to_chat,
    clear_chat_history,
    create_sidebar_section,
)
from app.video_player import display_video_segment

st.set_page_config(
    page_title="VisionQuery AI - Video Question Answering",
    page_icon="🎬",
    layout="wide",
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "style.css")
with open(css_path, encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state variables
initialize_chat_state()
if "youtube_url" not in st.session_state:
    st.session_state.youtube_url = ""
if "segments" not in st.session_state:
    st.session_state.segments = None
if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False
if "keyframes" not in st.session_state:
    st.session_state.keyframes = None
if "retrieval_method" not in st.session_state:
    st.session_state.retrieval_method = RetrievalMethod.FAISS_FLAT
if "processing_status" not in st.session_state:
    st.session_state.processing_status = {
        "transcript": {"status": "", "progress": 0},
        "keyframes": {"status": "", "progress": 0},
        "embeddings": {"status": "", "progress": 0},
    }

CONFIDENCE_THRESHOLD = 0.7


def compute_confidence(dist: float, retrieval_method: RetrievalMethod) -> float:
    """
    Convert a retrieval distance score into a monotonic [0.5, 1.0] confidence score
    where lower distance always yields higher confidence.
    """
    dist = float(dist)
    if retrieval_method == RetrievalMethod.TFIDF:
        similarity = max(0.0, min(1.0, 1.0 - dist))
        return 0.5 + (0.45 * similarity)
    if retrieval_method == RetrievalMethod.BM25:
        quality = max(0.0, min(1.0, (0.9 - dist) / 0.8))
        return 0.5 + (0.45 * quality)

    scaled_dist = min(max(dist, 0.0), 2.0)
    return 0.5 + (0.5 * (1.0 - scaled_dist / 2.0))


def load_segments(url):
    """Load transcript segments for a given video URL."""
    try:
        from models.whisper_transcriber import process_video

        st.session_state.processing_status["transcript"]["status"] = "processing"
        segments = process_video(url)
        st.session_state.segments = segments
        st.session_state.processing_status["transcript"]["status"] = "complete"
        st.session_state.processing_status["transcript"]["progress"] = 100
        return True
    except Exception as e:
        st.session_state.processing_status["transcript"]["status"] = "error"
        st.error(f"Error loading segments: {str(e)}")
        return False


def load_keyframes(url):
    """Extract keyframes from the video if needed and load metadata."""
    try:
        from models.keyframe_extractor import extract_keyframes_from_url, generate_keyframe_directory

        st.session_state.processing_status["keyframes"]["status"] = "processing"
        extract_keyframes_from_url(url)

        keyframe_dir = generate_keyframe_directory(url)
        metadata_path = os.path.join(keyframe_dir, "keyframes_metadata.json")

        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                st.session_state.keyframes = json.load(f)
            st.session_state.processing_status["keyframes"]["status"] = "complete"
            st.session_state.processing_status["keyframes"]["progress"] = 100
            return True

        st.session_state.processing_status["keyframes"]["status"] = "error"
        st.error("Keyframe metadata not found")
        return False
    except Exception as e:
        st.session_state.processing_status["keyframes"]["status"] = "error"
        st.error(f"Error loading keyframes: {str(e)}")
        return False


def _ensure_segments_file(url):
    """Ensure transcript segments JSON exists on disk before generating embeddings."""
    from models.whisper_transcriber import generate_segments_filename

    segment_path = generate_segments_filename(url)
    if os.path.exists(segment_path):
        return segment_path

    if st.session_state.segments:
        os.makedirs(os.path.dirname(segment_path), exist_ok=True)
        with open(segment_path, "w", encoding="utf-8") as f:
            json.dump(st.session_state.segments, f, indent=2, ensure_ascii=False)
        return segment_path

    raise FileNotFoundError(f"Transcript file not found at: {segment_path}")


def generate_embeddings(url):
    """Generate or load text embeddings/indices for the selected retrieval method."""
    method = st.session_state.retrieval_method
    try:
        st.session_state.processing_status["embeddings"]["status"] = "processing"
        _ensure_segments_file(url)

        if method == RetrievalMethod.TFIDF:
            from retrieval.tfidf_search import load_embeddings

            load_embeddings(url, modality="text")
        elif method == RetrievalMethod.BM25:
            from retrieval.bm25_search import load_embeddings

            load_embeddings(url, modality="text")
        elif method == RetrievalMethod.PGVECTOR_IVFFLAT:
            from models.text_embedding import generate_text_embeddings
            from retrieval.faiss_search import load_embeddings
            from retrieval.pgvector_search import load_or_create_pgvector_index

            try:
                load_embeddings(url, modality="text")
            except FileNotFoundError:
                st.info("🔄 Generating text embeddings for the video...")
                generate_text_embeddings(url)
            load_or_create_pgvector_index(url, modality="text")
        else:
            from models.text_embedding import generate_text_embeddings
            from retrieval.faiss_search import load_embeddings

            try:
                load_embeddings(url, modality="text")
                st.success("✅ Using existing text embeddings")
            except FileNotFoundError:
                st.info("🔄 Generating text embeddings for the video...")
                generate_text_embeddings(url)

        st.session_state.processing_status["embeddings"]["status"] = "complete"
        st.session_state.processing_status["embeddings"]["progress"] = 100
        st.success("✅ Text embeddings ready")
        return True
    except Exception as e:
        st.session_state.processing_status["embeddings"]["status"] = "error"
        st.error(f"❌ Error generating embeddings: {str(e)}")
        return False


def get_video_embeddings(url, retrieval_method=RetrievalMethod.FAISS_FLAT):
    """Load and prepare embeddings for search using the selected method."""
    factory = RetrievalFactory()
    text_index = factory.load_embeddings(url, modality="text", method=retrieval_method)

    image_index = None
    if retrieval_method not in (RetrievalMethod.TFIDF, RetrievalMethod.BM25):
        try:
            image_index = factory.load_embeddings(url, modality="image", method=retrieval_method)
        except FileNotFoundError:
            image_index = None

    return text_index, image_index


def search_video_content(query, url, retrieval_method=RetrievalMethod.FAISS_FLAT):
    """Search for relevant content based on the query using the selected retrieval method."""
    if not st.session_state.segments:
        st.error("No transcript segments available. Please load a video first.")
        return []

    try:
        text_index, _ = get_video_embeddings(url, retrieval_method)

        if text_index is None and retrieval_method not in (
            RetrievalMethod.PGVECTOR_IVFFLAT,
            RetrievalMethod.TFIDF,
            RetrievalMethod.BM25,
        ):
            return []

        factory = RetrievalFactory()
        query_emb = factory.embed_query(query, method=retrieval_method, url=url)
        indices, distances = factory.search(
            query_emb, url, modality="text", method=retrieval_method, top_k=5
        )

        if len(indices) == 0:
            return []

        results = []
        segments_len = len(st.session_state.segments)
        for idx, dist in zip(indices, distances):
            idx = int(idx)
            if 0 <= idx < segments_len:
                segment = st.session_state.segments[idx]
                confidence = compute_confidence(dist, retrieval_method)
                results.append(
                    {
                        "segment": segment,
                        "distance": float(dist),
                        "confidence": confidence,
                    }
                )

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results
    except Exception as e:
        st.error(f"Error searching video content: {str(e)}")
        return []


def handle_user_query(query):
    """Process the user query and update chat history."""
    if not query.strip():
        return

    add_message_to_chat("user", query)

    if not st.session_state.youtube_url or not st.session_state.video_loaded:
        add_message_to_chat("assistant", "⚠️ Please load a video first using the sidebar controls.")
        return

    with st.status("🔍 Searching for relevant information...", expanded=True) as status:
        try:
            retrieval_method = st.session_state.retrieval_method
            results = search_video_content(query, st.session_state.youtube_url, retrieval_method)

            if not results:
                add_message_to_chat(
                    "assistant",
                    "⚠️ I couldn't find any relevant information in the video. Please try asking a different question.",
                )
                status.update(label="❌ No relevant information found", state="error")
                return

            top_result = results[0]
            confidence = top_result["confidence"]
            segment = top_result["segment"]
            safe_text = html.escape(segment["text"])

            status.update(label="✨ Generating response...", state="running")

            if confidence < CONFIDENCE_THRESHOLD:
                response = (
                    "I'm not confident that the answer to your question is present in this video.\n\n"
                    f"The closest match (confidence: {confidence:.2f}) is at {segment['start_hms']}:\n"
                    f"\"{safe_text}\"\n\n"
                    "But this doesn't appear to directly answer your question. Could you try rephrasing?"
                )
                add_message_to_chat("assistant", response)
                status.update(label="⚠️ Low confidence answer", state="error")
                return

            timestamp_link = (
                f"<span class='timestamp-link' title='Matched video segment'>"
                f"{segment['start_hms']} - {segment['end_hms']}</span>"
            )

            response = f"""I found an answer:

{timestamp_link} "{safe_text}"

<div class='info-box'>
<strong>Confidence:</strong> {confidence:.2f}
<br>
Review the matching video segment below.
</div>
"""

            add_message_to_chat("assistant", response, timestamp=segment["start"])
            status.update(label="✅ Response generated successfully", state="complete")

        except Exception as e:
            status.update(label=f"❌ Error: {str(e)}", state="error")
            add_message_to_chat(
                "assistant", f"⚠️ An error occurred while processing your question: {html.escape(str(e))}"
            )


def display_video_callback(message):
    """Callback to display video segment when assistant response is shown."""
    if "timestamp" in message:
        display_video_segment(st.session_state.youtube_url, message["timestamp"])


def setup_database_if_needed():
    """Set up the database connection if using pgvector."""
    if st.session_state.retrieval_method == RetrievalMethod.PGVECTOR_IVFFLAT:
        try:
            from retrieval.pgvector_search import init_pgvector_database

            init_pgvector_database()
        except Exception as e:
            st.error(f"❌ Error setting up database connection: {str(e)}")
            st.error("Make sure PostgreSQL is running and the pgvector extension is installed.")
            return False
    return True


def process_url_button_click():
    """Handle the Load Video button click."""
    st.session_state.processing_status = {
        "transcript": {"status": "", "progress": 0},
        "keyframes": {"status": "", "progress": 0},
        "embeddings": {"status": "", "progress": 0},
    }
    st.session_state.video_loaded = False
    st.session_state.youtube_url = st.session_state.url_input.strip()


def display_processing_status():
    """Display the current processing status in the sidebar."""
    status = st.session_state.processing_status
    status_container = st.sidebar.container()

    with status_container:
        st.markdown("### Processing Status")

        for label, key in (("Transcript", "transcript"), ("Keyframes", "keyframes"), ("Embeddings", "embeddings")):
            st.markdown(f"#### {label}")
            state = status[key]["status"]
            if state == "processing":
                st.progress(50, "⏳ Processing...")
            elif state == "complete":
                st.progress(100, "✅ Complete")
            elif state == "error":
                st.error("❌ Failed")
            else:
                st.progress(0, "🔄 Waiting...")


def main():
    """Main VisionQuery AI application entry point."""
    sidebar = create_sidebar_section()

    with sidebar:
        st.markdown("#### 📹 Video Source")
        st.text_input(
            "YouTube URL",
            key="url_input",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Enter a YouTube URL to analyze",
        )

        st.markdown("#### 🔍 Retrieval Method")
        retrieval_options = RetrievalFactory.get_method_names()
        selected_method = st.selectbox(
            "Select Method",
            options=retrieval_options,
            format_func=lambda x: x,
            help="Choose which retrieval method to use for searching the video content",
        )

        for method in RetrievalMethod:
            if method.value == selected_method:
                st.session_state.retrieval_method = method
                break

        load_col1, load_col2 = st.columns(2)
        with load_col1:
            load_video = st.button(
                "🎬 Load Video",
                type="primary",
                use_container_width=True,
                on_click=process_url_button_click,
            )
        with load_col2:
            st.button(
                "🧹 Clear Chat",
                use_container_width=True,
                on_click=clear_chat_history,
            )

        display_processing_status()

        with st.expander("ℹ️ Instructions", expanded=False):
            st.markdown(
                """
            1. Paste a YouTube URL in the text box
            2. Select a retrieval method
            3. Click 'Load Video' to process the video
            4. Ask questions in the chat box below

            **Retrieval Methods**:
            - FAISS: Fast in-memory vector similarity search
            - pgvector: PostgreSQL database-backed vector search
            - TF-IDF: Fast lexical term-frequency search
            - BM25: Okapi BM25 lexical ranking
            """
            )

    if load_video:
        if not st.session_state.youtube_url:
            st.sidebar.warning("⚠️ Please enter a YouTube URL before clicking Load Video.")
        else:
            if not setup_database_if_needed():
                return

            with st.status("🎬 Loading video content...") as status:
                status.update(label="📝 Transcribing video...", state="running")
                if not load_segments(st.session_state.youtube_url):
                    status.update(label="❌ Failed to transcribe video", state="error")
                    return

                status.update(label="🎞️ Extracting key frames...", state="running")
                if not load_keyframes(st.session_state.youtube_url):
                    status.update(label="⚠️ Warning: Failed to extract keyframes (continuing anyway)", state="running")

                status.update(label="🔢 Generating embeddings...", state="running")
                if not generate_embeddings(st.session_state.youtube_url):
                    status.update(label="❌ Failed to generate embeddings", state="error")
                    return

                st.session_state.video_loaded = True
                status.update(label="✅ Video loaded successfully!", state="complete")

    display_chat_history(display_video_callback)

    if st.session_state.video_loaded:
        chat_input_section(handle_user_query)


if __name__ == "__main__":
    main()
