import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

st.set_page_config(
    page_title="AI Video & Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    section[data-testid="stSidebar"] {
        background-color: #0f1117;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }

    .sidebar-brand {
        padding: 0.25rem 0 1.25rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        margin-bottom: 1.25rem;
    }

    .sidebar-brand h2 {
        margin: 0;
        font-size: 1.35rem;
        font-weight: 700;
        background: linear-gradient(90deg, #f8fafc, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .sidebar-brand p {
        margin: 0.4rem 0 0 0;
        font-size: 0.85rem;
        color: #94a3b8;
        line-height: 1.45;
    }

    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 2.25rem 2.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }

    .hero-badge {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #a5b4fc;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        margin-bottom: 1rem;
    }

    .hero-card h1 {
        margin: 0 0 0.75rem 0;
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        letter-spacing: -0.02em;
    }

    .hero-card p {
        margin: 0;
        font-size: 1rem;
        color: #cbd5e1;
        line-height: 1.6;
        max-width: 720px;
    }

    .feature-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 1.5rem;
        height: 100%;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    .feature-card:hover {
        border-color: rgba(99, 102, 241, 0.45);
        transform: translateY(-2px);
    }

    .feature-icon {
        font-size: 1.5rem;
        margin-bottom: 0.75rem;
    }

    .feature-card h3 {
        margin: 0 0 0.5rem 0;
        font-size: 1.05rem;
        font-weight: 600;
        color: #f1f5f9;
    }

    .feature-card p {
        margin: 0;
        font-size: 0.88rem;
        color: #94a3b8;
        line-height: 1.55;
    }

    .result-header {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.75) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
    }

    .result-title {
        margin: 0 0 0.75rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #f8fafc;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .meta-pill {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #cbd5e1;
        font-size: 0.8rem;
        font-weight: 500;
    }

    .content-box {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-top: 0.5rem;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1rem;
        transition: opacity 0.2s ease;
    }

    .stButton > button[kind="primary"]:hover {
        opacity: 0.92;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.6rem 1rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _cleanup_files(file_paths: list) -> None:
    for path in file_paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def _build_markdown_export(result: dict) -> str:
    return (
        f"# {result['title']}\n\n"
        f"## Summary\n{result['summary']}\n\n"
        f"## Action Items\n{result['action_items']}\n\n"
        f"## Key Decisions\n{result['key_decisions']}\n\n"
        f"## Open Questions\n{result['open_questions']}\n\n"
        f"## Full Transcript\n{result['transcript']}\n"
    )


if "result" not in st.session_state:
    st.session_state.result = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>🎙️ AI Video Assistant</h2>
            <p>Transcribe, summarize, extract insights, and chat with any meeting or YouTube video.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    source_type = st.radio(
        "Source Type",
        ["YouTube URL", "Upload File"],
        horizontal=True,
    )

    source_input = None
    uploaded_file = None

    if source_type == "YouTube URL":
        source_input = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload Audio or Video",
            type=["mp3", "wav", "m4a", "mp4", "webm", "ogg", "flac"],
        )

    language_label = st.selectbox(
        "Transcription Language",
        ["English (Groq Whisper Turbo)", "Hinglish (Groq Whisper Translate)"],
    )
    language_code = "hinglish" if "Hinglish" in language_label else "english"

    analyze_clicked = st.button("Analyze Meeting", type="primary", use_container_width=True)

    if st.session_state.result is not None:
        if st.button("New Analysis", use_container_width=True):
            st.session_state.result = None
            st.session_state.messages = []
            st.rerun()

if analyze_clicked:
    temp_upload_path = None
    chunks = []

    try:
        if source_type == "YouTube URL":
            if not source_input or not source_input.strip():
                st.warning("Please enter a valid YouTube URL.")
                st.stop()
            source_path = source_input.strip()
        else:
            if uploaded_file is None:
                st.warning("Please upload an audio or video file.")
                st.stop()
            suffix = os.path.splitext(uploaded_file.name)[1] or ".mp3"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                temp_upload_path = tmp.name
            source_path = temp_upload_path

        with st.status("Processing your meeting...", expanded=True) as status:
            st.write("Downloading and chunking audio...")
            chunks = process_input(source_path)

            st.write(f"Transcribing {len(chunks)} audio chunk(s) via Groq Whisper...")
            transcript = transcribe_all(chunks, language=language_code)

            st.write("Generating title and structured summary...")
            title = generate_title(transcript)
            summary = summarize(transcript)

            st.write("Extracting action items, decisions, and open questions...")
            action_items = extract_action_items(transcript)
            key_decisions = extract_key_decisions(transcript)
            open_questions = extract_questions(transcript)

            st.write("Building vector store for RAG chat...")
            rag_chain = build_rag_chain(transcript)

            status.update(label="Analysis complete!", state="complete", expanded=False)

        st.session_state.result = {
            "title": title,
            "transcript": transcript,
            "summary": summary,
            "action_items": action_items,
            "key_decisions": key_decisions,
            "open_questions": open_questions,
            "rag_chain": rag_chain,
            "language": "Hinglish → English" if language_code == "hinglish" else "English",
            "word_count": len(transcript.split()),
        }
        st.session_state.messages = []
        st.rerun()

    except Exception as e:
        st.error(f"An error occurred: {e}")
    finally:
        _cleanup_files(chunks)
        if temp_upload_path:
            _cleanup_files([temp_upload_path])

if st.session_state.result is None:
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">POWERED BY GROQ + LANGCHAIN + CHROMADB</span>
            <h1>AI Video &amp; Meeting Assistant</h1>
            <p>
                Paste a YouTube link or upload a recording from the sidebar to generate clean meeting notes,
                extract action items and key decisions, and ask grounded questions over the transcript.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">⚡</div>
                <h3>Fast Cloud Transcription</h3>
                <p>Transcribes English with Groq Whisper Turbo and translates Hinglish directly to English with Whisper v3.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📋</div>
                <h3>Structured Insights</h3>
                <p>Automatically generates a clean title, concise bullet-point summary, action items, decisions, and open questions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">💬</div>
                <h3>Interactive RAG Chat</h3>
                <p>Query your transcript directly using HuggingFace embeddings, ChromaDB retrieval, and Groq LLMs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    result = st.session_state.result
    read_minutes = max(1, round(result["word_count"] / 200))

    header_col, export_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.markdown(
            f"""
            <div class="result-header">
                <div class="result-title">{result['title']}</div>
                <div class="pill-row">
                    <span class="meta-pill">🌐 {result['language']}</span>
                    <span class="meta-pill">📝 {result['word_count']:,} words</span>
                    <span class="meta-pill">⏱️ ~{read_minutes} min read</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with export_col:
        st.download_button(
            label="Download Notes (.md)",
            data=_build_markdown_export(result),
            file_name="meeting_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_summary, tab_actions, tab_decisions, tab_questions, tab_transcript, tab_chat = st.tabs(
        [
            "📋 Summary",
            "✅ Action Items",
            "🔑 Key Decisions",
            "❓ Open Questions",
            "📄 Transcript",
            "💬 Ask AI",
        ]
    )

    with tab_summary:
        st.markdown('<div class="content-box">', unsafe_allow_html=True)
        st.markdown(result["summary"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_actions:
        st.markdown('<div class="content-box">', unsafe_allow_html=True)
        st.markdown(result["action_items"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_decisions:
        st.markdown('<div class="content-box">', unsafe_allow_html=True)
        st.markdown(result["key_decisions"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_questions:
        st.markdown('<div class="content-box">', unsafe_allow_html=True)
        st.markdown(result["open_questions"])
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_transcript:
        st.text_area(
            "Full Transcript",
            value=result["transcript"],
            height=420,
            label_visibility="collapsed",
        )

    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if user_question := st.chat_input("Ask anything about this meeting..."):
            st.session_state.messages.append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Searching transcript..."):
                    answer = ask_question(result["rag_chain"], user_question)
                st.markdown(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            
st.markdown(
    """
    <div style="
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        margin-top: 2.5rem;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        color: #94a3b8;
        font-size: 0.85rem;
    ">
        ✨ &copy; 2026 Done and crafted with 💻 &amp; ⚡ by <strong style="color: #e2e8f0;">Shashikant</strong> 🚀
    </div>
    """,
    unsafe_allow_html=True,
)