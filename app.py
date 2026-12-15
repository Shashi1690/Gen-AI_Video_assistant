import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input, get_youtube_transcript
from core.transcriber import transcribe_all
from core.summarizer import generate_title, summarize
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain

load_dotenv()

try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    if "SUPADATA_API_KEY" in st.secrets:
        os.environ["SUPADATA_API_KEY"] = st.secrets["SUPADATA_API_KEY"]
except Exception:
    pass

st.set_page_config(
    page_title="AI Video & Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(135deg, #f5efe6 0%, #e8dcc8 100%);
            border: 1px solid rgba(154, 107, 76, 0.35);
            border-radius: 16px;
            padding: 2.2rem 2.4rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(44, 36, 30, 0.12);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(154, 107, 76, 0.14);
            color: #6b442a;
            border: 1px solid rgba(154, 107, 76, 0.35);
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 700;
            color: #2c241e;
            margin: 0 0 0.75rem 0;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #4a3f35;
            line-height: 1.6;
            margin: 0;
            max-width: 780px;
        }
        .feature-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(180, 145, 105, 0.35);
            border-radius: 14px;
            padding: 1.5rem;
            height: 100%;
        }
        .feature-icon {
            font-size: 1.5rem;
            margin-bottom: 0.75rem;
        }
        .feature-title {
            font-size: 1.05rem;
            font-weight: 600;
            color: var(--text-color);
            margin-bottom: 0.5rem;
        }
        .feature-desc {
            font-size: 0.9rem;
            color: var(--text-color);
            opacity: 0.82;
            line-height: 1.55;
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #9a6b4c 0%, #7c5136 100%);
            color: #ffffff !important;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.6rem 1rem;
            width: 100%;
        }
        div.stButton > button[kind="primary"]:hover {
            opacity: 0.92;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in {
    "processed": False,
    "title": "",
    "summary": "",
    "action_items": "",
    "key_decisions": "",
    "open_questions": "",
    "transcript": "",
    "rag_chain": None,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.markdown("## 🎙️ AI Video Assistant")
    st.caption("Transcribe, summarize, extract insights, and chat with any meeting or YouTube video.")
    st.divider()

    source_type = st.radio("Source Type", ["YouTube URL", "Upload File"], horizontal=True)

    source_path = None
    uploaded_file = None

    if source_type == "YouTube URL":
        source_path = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader(
            "Upload Audio/Video File",
            type=["mp3", "wav", "m4a", "mp4", "mkv", "webm", "ogg"],
        )

    language_option = st.selectbox(
        "Transcription Language",
        [
            "English (Groq Whisper Turbo)",
            "Hinglish / Hindi to English (Groq Whisper v3)",
        ],
    )
    language_code = "en" if "English (Groq" in language_option else "hi"

    analyze_clicked = st.button("Analyze Meeting", type="primary", use_container_width=True)

if analyze_clicked:
    if source_type == "YouTube URL" and not (source_path and source_path.strip()):
        st.error("Please enter a valid YouTube URL.")
    elif source_type == "Upload File" and uploaded_file is None:
        st.error("Please upload an audio or video file.")
    else:
        temp_file_path = None
        try:
            if source_type == "Upload File" and uploaded_file is not None:
                suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    temp_file_path = tmp.name
                source_path = temp_file_path

            with st.status("Processing your meeting...", expanded=True) as status:
                if source_type == "YouTube URL":
                    st.write("Fetching YouTube transcript...")
                    transcript = get_youtube_transcript(source_path.strip())
                else:
                    st.write("Converting and chunking audio...")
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

            st.session_state.processed = True
            st.session_state.title = title
            st.session_state.summary = summary
            st.session_state.action_items = action_items
            st.session_state.key_decisions = key_decisions
            st.session_state.open_questions = open_questions
            st.session_state.transcript = transcript
            st.session_state.rag_chain = rag_chain
            st.session_state.chat_history = []

        except Exception as e:
            st.error(f"An error occurred: {e}")
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except OSError:
                    pass

if not st.session_state.processed:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">POWERED BY GROQ + LANGCHAIN + CHROMADB</div>
            <h1 class="hero-title">AI Video &amp; Meeting Assistant</h1>
            <p class="hero-subtitle">
                Paste a YouTube link or upload a recording from the sidebar to generate clean meeting notes,
                extract action items and key decisions, and ask grounded questions over the transcript.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">⚡</div>
                <div class="feature-title">Fast Cloud Transcription</div>
                <div class="feature-desc">
                    Transcribes English with Groq Whisper Turbo and translates Hinglish directly to English with Whisper v3.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📋</div>
                <div class="feature-title">Structured Insights</div>
                <div class="feature-desc">
                    Automatically generates a clean title, concise bullet-point summary, action items, decisions, and open questions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">💬</div>
                <div class="feature-title">Interactive RAG Chat</div>
                <div class="feature-desc">
                    Query your transcript directly using HuggingFace embeddings, ChromaDB retrieval, and Groq LLMs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    header_col, btn_col = st.columns([4, 1])
    with header_col:
        st.markdown(f"## {st.session_state.title}")
    with btn_col:
        markdown_notes = f"""# {st.session_state.title}

## Summary
{st.session_state.summary}

## Action Items
{st.session_state.action_items}

## Key Decisions
{st.session_state.key_decisions}

## Open Questions
{st.session_state.open_questions}

## Full Transcript
{st.session_state.transcript}
"""
        st.download_button(
            label="📥 Download Notes (.md)",
            data=markdown_notes,
            file_name="meeting_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📝 Summary",
            "✅ Action Items",
            "📌 Key Decisions",
            "❓ Open Questions",
            "📄 Transcript",
            "💬 Ask AI",
        ]
    )

    with tab1:
        st.markdown(st.session_state.summary)

    with tab2:
        st.markdown(st.session_state.action_items)

    with tab3:
        st.markdown(st.session_state.key_decisions)

    with tab4:
        st.markdown(st.session_state.open_questions)

    with tab5:
        st.text_area("Transcript", st.session_state.transcript, height=420, label_visibility="collapsed")

    with tab6:
        for role, message in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(message)

        user_query = st.chat_input("Ask a question about the video or meeting...")
        if user_query:
            st.session_state.chat_history.append(("user", user_query))
            with st.chat_message("user"):
                st.markdown(user_query)

            with st.chat_message("assistant"):
                with st.spinner("Searching transcript..."):
                    response = st.session_state.rag_chain.invoke(user_query)
                    answer = response if isinstance(response, str) else response.get("result", str(response))
                st.markdown(answer)
            st.session_state.chat_history.append(("assistant", answer))

st.markdown(
    """
    <div style="
        text-align: center;
        padding: 1.5rem 0 0.5rem 0;
        margin-top: 2.5rem;
        border-top: 1px solid rgba(154, 107, 76, 0.25);
        color: var(--text-color);
        opacity: 0.75;
        font-size: 0.85rem;
    ">
        ✨ &copy; 2026 Done and crafted with 💻 &amp; ⚡ by <strong>Shashikant</strong> 🚀
    </div>
    """,
    unsafe_allow_html=True,
)