"""
Smart Study Assistant - Streamlit Frontend
An Agentic AI-powered study platform with vector search, flashcards, quizzes, notes, and more.
"""

import streamlit as st
import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.embedding import EmbeddingGenerator
from backend.vectordb import VectorDatabase, EndeeVectorDatabase
from backend.document import DocumentProcessor
from backend.agent import StudyAgent
from backend.study_features import StudyFeatures


st.set_page_config(
    page_title="Smart Study AI Platform",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)


st.markdown(
    """
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

    /* Root Variables */
    :root {
        --primary: #00D4FF;
        --secondary: #7B68EE;
        --accent: #FF6B6B;
        --success: #4ECCA3;
        --warning: #FFD93D;
        --dark-bg: #0E0E0E;
        --card-bg: #1A1A2E;
        --sidebar-bg: #121212;
        --text-primary: #E0E0E0;
        --text-secondary: #A0A0A0;
        --glow-cyan: 0 0 20px rgba(0, 212, 255, 0.3);
        --glow-purple: 0 0 20px rgba(123, 104, 238, 0.3);
    }

    /* Base Styles */
    * {
        font-family: 'Poppins', sans-serif !important;
    }

    .stApp {
        background: #0E0E0E;
    }

    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1A1A2E;
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #00D4FF, #7B68EE);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #00D4FF, #4ECCA3);
    }

    /* Main Header */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00D4FF;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    /* Hero Section with Animated Gradient */
    .hero-section {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 1rem;
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
    }

    .hero-section::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        background: linear-gradient(45deg, transparent 40%, rgba(255,255,255,0.05) 50%, transparent 60%);
        animation: shimmer 3s infinite;
    }

    @keyframes shimmer {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00D4FF, #7B68EE, #FF6B6B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        animation: glow 2s ease-in-out infinite alternate;
    }

    @keyframes glow {
        from { filter: drop-shadow(0 0 10px rgba(0, 212, 255, 0.5)); }
        to { filter: drop-shadow(0 0 20px rgba(123, 104, 238, 0.8)); }
    }

    .hero-tagline {
        color: #A0A0A0;
        font-size: 1.1rem;
        margin-bottom: 1rem;
    }

    /* Typing Animation */
    .typing-container {
        display: inline-block;
        overflow: hidden;
        white-space: nowrap;
        border-right: 3px solid #00D4FF;
        animation: typing 3s steps(30) infinite, blink 0.7s step-end infinite;
        max-width: 100%;
    }

    @keyframes typing {
        from { width: 0; }
        to { width: 100%; }
    }

    @keyframes blink {
        50% { border-color: transparent; }
    }

    /* Quick Stats */
    .quick-stats {
        display: flex;
        gap: 1.5rem;
        margin-top: 1rem;
        flex-wrap: wrap;
    }

    .stat-item {
        background: rgba(255, 255, 255, 0.05);
        padding: 0.75rem 1.25rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(0, 212, 255, 0.2);
        backdrop-filter: blur(10px);
    }

    .stat-item:hover {
        transform: translateY(-3px);
        box-shadow: var(--glow-cyan);
        transition: all 0.3s ease;
    }

    .stat-icon {
        font-size: 1.5rem;
        margin-right: 0.5rem;
    }

    .stat-value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #00D4FF;
    }

    .stat-label {
        font-size: 0.8rem;
        color: #A0A0A0;
    }

    /* Enhanced Feature Cards */
    .feature-card {
        padding: 1.25rem;
        border-radius: 0.75rem;
        margin: 0.75rem 0;
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        border: 1px solid #333;
        border-left: 4px solid #00D4FF;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }

    .feature-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(0, 212, 255, 0.1), transparent);
        transition: left 0.5s ease;
    }

    .feature-card:hover::before {
        left: 100%;
    }

    .feature-card:hover {
        transform: translateX(5px);
        box-shadow: var(--glow-cyan);
        border-color: #00D4FF;
    }

    /* Enhanced Flashcard */
    .flashcard {
        padding: 2rem;
        border-radius: 1rem;
        margin: 1rem 0;
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 50%, #0F3460 100%);
        text-align: center;
        font-size: 1.2rem;
        border: 2px solid transparent;
        background-clip: padding-box;
        position: relative;
        transition: all 0.3s ease;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
    }

    .flashcard::before {
        content: '';
        position: absolute;
        top: -2px;
        left: -2px;
        right: -2px;
        bottom: -2px;
        background: linear-gradient(135deg, #00D4FF, #7B68EE, #FF6B6B, #4ECCA3);
        border-radius: 1rem;
        z-index: -1;
        animation: borderRotate 3s linear infinite;
    }

    @keyframes borderRotate {
        0% { background: linear-gradient(0deg, #00D4FF, #7B68EE, #FF6B6B, #4ECCA3); }
        100% { background: linear-gradient(360deg, #00D4FF, #7B68EE, #FF6B6B, #4ECCA3); }
    }

    .flashcard:hover {
        transform: scale(1.02);
        box-shadow: 0 15px 40px rgba(0, 212, 255, 0.2);
    }

    /* Note Card */
    .note-card {
        padding: 1.25rem;
        border-radius: 0.75rem;
        margin: 0.75rem 0;
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        border: 1px solid #333;
        border-left: 4px solid #FFD93D;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }

    .note-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 0 20px rgba(255, 217, 61, 0.2);
        border-color: #FFD93D;
    }

    /* Concept Card */
    .concept-card {
        padding: 1.25rem;
        border-radius: 0.75rem;
        margin: 0.75rem 0;
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        border: 1px solid #333;
        position: relative;
        overflow: hidden;
        transition: all 0.3s ease;
    }

    .concept-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--glow-purple);
        border-color: #7B68EE;
    }

    .concept-card .term {
        color: #7B68EE;
        font-weight: 600;
        font-size: 1.1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Quiz Card */
    .quiz-option {
        padding: 1rem;
        margin: 0.75rem 0;
        border-radius: 0.75rem;
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        border: 1px solid #333;
        cursor: pointer;
        transition: all 0.3s ease;
    }

    .quiz-option:hover {
        background: linear-gradient(135deg, #2D2D4D 0%, #16213E 100%);
        border-color: #00D4FF;
        transform: translateX(5px);
        box-shadow: var(--glow-cyan);
    }

    /* Sidebar Styles */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #121212 0%, #1A1A2E 100%);
        border-right: 1px solid rgba(0, 212, 255, 0.2);
    }

    .sidebar-profile {
        background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
        padding: 1.5rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(0, 212, 255, 0.2);
        text-align: center;
    }

    .sidebar-avatar {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }

    .sidebar-status {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-size: 0.8rem;
    }

    .status-online {
        background: rgba(78, 204, 163, 0.2);
        color: #4ECCA3;
    }

    .status-offline {
        background: rgba(255, 107, 107, 0.2);
        color: #FF6B6B;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        animation: pulse 2s infinite;
    }

    .status-online .status-dot {
        background: #4ECCA3;
    }

    .status-offline .status-dot {
        background: #FF6B6B;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }

    /* File Upload Drop Zone */
    .drop-zone {
        border: 2px dashed rgba(0, 212, 255, 0.3);
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        transition: all 0.3s ease;
        background: rgba(0, 212, 255, 0.02);
    }

    .drop-zone:hover {
        border-color: #00D4FF;
        background: rgba(0, 212, 255, 0.05);
        box-shadow: var(--glow-cyan);
    }

    .drop-zone-icon {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }

    /* Enhanced Tabs */
    .stTabs > div > div > button {
        background: #1E1E1E;
        color: #CCC;
        border-radius: 0.5rem 0.5rem 0 0;
        transition: all 0.3s ease;
    }

    .stTabs > div > div > button:hover {
        background: #2D2D2D;
        transform: translateY(-2px);
    }

    div[data-baseweb="tab-list"] button {
        background: #1E1E1E;
        color: #CCC;
    }

    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        background: linear-gradient(135deg, #00D4FF, #7B68EE);
        color: #000;
        font-weight: 600;
    }

    /* Enhanced Inputs */
    .stTextInput > div > div {
        background: #1E1E1E;
        border-radius: 0.5rem;
    }

    .stTextInput > div > div:focus-within {
        border-color: #00D4FF;
        box-shadow: var(--glow-cyan);
    }

    .stTextArea > div > div {
        background: #1E1E1E;
        border-radius: 0.5rem;
    }

    .stTextArea > div > div:focus-within {
        border-color: #00D4FF;
        box-shadow: var(--glow-cyan);
    }

    div[data-testid="stChatInput"] {
        background: #1E1E1E;
        border-radius: 0.75rem;
    }

    div[data-testid="stChatInput"]:focus-within {
        border-color: #00D4FF;
        box-shadow: var(--glow-cyan);
    }

    /* Enhanced Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #00D4FF, #7B68EE);
        color: #000;
        border-radius: 0.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        transform: scale(1.05);
        box-shadow: var(--glow-cyan);
    }

    .stButton > button:active {
        transform: scale(0.98);
    }

    /* Enhanced Select/Slider */
    .stSelectBox > div > div {
        background: #1E1E1E;
    }

    /* Custom Spinner */
    .custom-spinner {
        border: 3px solid rgba(0, 212, 255, 0.1);
        border-top: 3px solid #00D4FF;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
    }

    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }

    /* Loading Message */
    .loading-message {
        color: #00D4FF;
        font-size: 1rem;
        margin-top: 0.5rem;
        animation: fadeIn 0.3s ease;
    }

    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    /* Progress Bar */
    .progress-container {
        width: 100%;
        height: 6px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 3px;
        overflow: hidden;
    }

    .progress-bar {
        height: 100%;
        background: linear-gradient(90deg, #00D4FF, #7B68EE);
        border-radius: 3px;
        animation: progress 2s ease-in-out infinite;
    }

    @keyframes progress {
        0% { width: 0%; }
        50% { width: 70%; }
        100% { width: 100%; }
    }

    /* Skeleton Loader */
    .skeleton {
        background: linear-gradient(90deg, #1A1A2E 0%, #2D2D4D 50%, #1A1A2E 100%);
        background-size: 200% 100%;
        animation: skeleton-loading 1.5s infinite;
        border-radius: 0.5rem;
    }

    @keyframes skeleton-loading {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }

    /* Floating Particles Effect */
    .particles {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        overflow: hidden;
        pointer-events: none;
    }

    .particle {
        position: absolute;
        width: 5px;
        height: 5px;
        background: rgba(0, 212, 255, 0.5);
        border-radius: 50%;
        animation: float 6s ease-in-out infinite;
    }

    @keyframes float {
        0%, 100% { 
            transform: translateY(0) rotate(0deg); 
            opacity: 0;
        }
        10% { opacity: 1; }
        90% { opacity: 1; }
        100% { 
            transform: translateY(-100vh) rotate(720deg); 
            opacity: 0;
        }
    }

    /* Card Hover Lift Effect */
    .card-lift {
        transition: all 0.3s ease;
    }

    .card-lift:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 30px rgba(0, 0, 0, 0.3);
    }

    /* Gradient Border Card */
    .gradient-border-card {
        position: relative;
        background: #1A1A2E;
        border-radius: 0.75rem;
        padding: 1.25rem;
    }

    .gradient-border-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        bottom: 0;
        border-radius: 0.75rem;
        padding: 2px;
        background: linear-gradient(135deg, #00D4FF, #7B68EE, #FF6B6B, #4ECCA3);
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }

    /* Icon Headers */
    .icon-header {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
    }

    .icon-header .icon {
        font-size: 1.5rem;
    }

    /* Alert Messages */
    .stAlert {
        background: rgba(78, 204, 163, 0.1);
        border-left: 4px solid #4ECCA3;
    }

    /* Info Box */
    .info-box {
        background: linear-gradient(135deg, rgba(0, 212, 255, 0.1) 0%, rgba(123, 104, 238, 0.1) 100%);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 0.75rem;
        padding: 1rem;
        margin: 1rem 0;
    }

    /* Success Check */
    .success-icon {
        color: #4ECCA3;
        animation: bounce 0.5s ease;
    }

    @keyframes bounce {
        0%, 100% { transform: scale(1); }
        50% { transform: scale(1.2); }
    }
</style>
""",
    unsafe_allow_html=True,
)


def typing_animation():
    st.markdown(
        """
    <script>
    const text = "Smart Study AI";
    let i = 0;
    function typeWriter() {
        if (i < text.length) {
            document.getElementById("typing-text").innerHTML += text.charAt(i);
            i++;
            setTimeout(typeWriter, 100);
        }
    }
    if (document.getElementById("typing-text")) {
        typeWriter();
    }
    </script>
    """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def initialize_components():
    use_endee = st.session_state.get("use_endee", False)
    endee_url = st.session_state.get("endee_url", "http://localhost:8080")
    endee_token = st.session_state.get("endee_token", "")

    embedding_gen = EmbeddingGenerator()
    embedding_dim = embedding_gen.get_embedding_dimension()

    if use_endee:
        vector_db = EndeeVectorDatabase(
            embedding_dim=embedding_dim,
            server_url=endee_url,
            index_name="smartstudy_index",
            auth_token=endee_token if endee_token else None,
        )
    else:
        vector_db = VectorDatabase(embedding_dim)

    doc_processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
    agent = StudyAgent(
        embedding_generator=embedding_gen,
        vector_db=vector_db,
        threshold=0.5,
        use_llm=True,
    )
    study_features = StudyFeatures()
    return embedding_gen, vector_db, doc_processor, agent, study_features


def process_uploaded_file(uploaded_file, doc_processor, embedding_gen, vector_db):
    try:
        import os
        from pypdf import PdfReader
        import io

        file_pos = uploaded_file.tell()
        chunks = doc_processor.process_uploaded_file(uploaded_file)
        if not chunks:
            return False, "No text content found.", "", 0, 0

        full_text = " ".join(chunks)
        embeddings = embedding_gen.encode(chunks)
        vector_db.add_embeddings(embeddings, chunks)

        page_count = 0
        word_count = len(full_text.split())
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if ext == ".pdf":
            try:
                uploaded_file.seek(0)
                reader = PdfReader(io.BytesIO(uploaded_file.read()))
                page_count = len(reader.pages)
                uploaded_file.seek(file_pos)
            except:
                page_count = 0

        return (
            True,
            f"Processed {len(chunks)} chunks",
            full_text,
            page_count,
            word_count,
        )
    except Exception as e:
        return False, f"Error: {str(e)}", "", 0, 0


def main():
    embedding_gen, vector_db, doc_processor, agent, study_features = (
        initialize_components()
    )

    # Initialize session states
    if "all_text" not in st.session_state:
        st.session_state.all_text = ""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "notes" not in st.session_state:
        st.session_state.notes = []
    if "current_flashcards" not in st.session_state:
        st.session_state.current_flashcards = []
    if "quiz_questions" not in st.session_state:
        st.session_state.quiz_questions = []
    if "revealed_card" not in st.session_state:
        st.session_state.revealed_card = None
    if "stats_initialized" not in st.session_state:
        st.session_state.stats_initialized = True
        st.session_state.stats_docs = 0
        st.session_state.stats_flashcards = 0
        st.session_state.stats_notes = 0
        st.session_state.stats_quizzes = 0
    if "uploaded_files_status" not in st.session_state:
        st.session_state.uploaded_files_status = {}
    if "files_processing" not in st.session_state:
        st.session_state.files_processing = []

    # Enhanced Page Config
    st.markdown(
        '<p class="main-header">Smart Study AI - Your AI-Powered Learning Companion</p>',
        unsafe_allow_html=True,
    )

    # Hero Section
    with st.container():
        st.markdown(
            """
        <div class="hero-section">
            <div class="particles">
                <div class="particle" style="left: 10%; animation-delay: 0s;"></div>
                <div class="particle" style="left: 20%; animation-delay: 1s;"></div>
                <div class="particle" style="left: 30%; animation-delay: 2s;"></div>
                <div class="particle" style="left: 40%; animation-delay: 3s;"></div>
                <div class="particle" style="left: 50%; animation-delay: 4s;"></div>
                <div class="particle" style="left: 60%; animation-delay: 5s;"></div>
                <div class="particle" style="left: 70%; animation-delay: 1.5s;"></div>
                <div class="particle" style="left: 80%; animation-delay: 2.5s;"></div>
                <div class="particle" style="left: 90%; animation-delay: 3.5s;"></div>
            </div>
            <h1 class="hero-title">🤖 Smart Study AI</h1>
            <p class="hero-tagline">Your Personal AI-Powered Learning Companion | Upload, Learn, Quiz, Excel!</p>
            <div class="quick-stats">
                <div class="stat-item">
                    <span class="stat-icon">📄</span>
                    <span class="stat-value">{}</span>
                    <span class="stat-label">Documents</span>
                </div>
                <div class="stat-item">
                    <span class="stat-icon">🗃️</span>
                    <span class="stat-value">{}</span>
                    <span class="stat-label">Flashcards</span>
                </div>
                <div class="stat-item">
                    <span class="stat-icon">📝</span>
                    <span class="stat-value">{}</span>
                    <span class="stat-label">Notes</span>
                </div>
                <div class="stat-item">
                    <span class="stat-icon">❓</span>
                    <span class="stat-value">{}</span>
                    <span class="stat-label">Quizzes</span>
                </div>
            </div>
        </div>
        """.format(
                st.session_state.stats_docs,
                len(st.session_state.current_flashcards),
                len(st.session_state.notes),
                len(st.session_state.quiz_questions),
            ),
            unsafe_allow_html=True,
        )

    # Ask AI Section (Main Feature)
    st.markdown(
        """
        <div class="icon-header">
            <span class="icon">💬</span>
            <h2>Ask Questions About Your Documents</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f"<div class='feature-card'><strong>👤 You:</strong> {msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            source = msg.get("source", "LLM")
            score = msg.get("score", 0)
            source_icon = "🤖" if source == "LLM" else "📚"
            st.markdown(
                f"<div class='feature-card'><strong>{source_icon} Assistant ({source})</strong><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )

    user_input = st.chat_input("💭 Ask about your documents...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("🤔 Thinking..."):
            response, source, score = agent.query(user_input)
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response,
                "source": source,
                "score": score,
            }
        )
        st.rerun()

    st.divider()

    # Tabs for different features
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "📝 Notes",
            "🗂️ Flashcards",
            "❓ Quiz",
            "📋 Summary",
            "💡 Concepts",
        ]
    )

    # Sidebar
    with st.sidebar:
        # Profile Section
        st.markdown(
            """
        <div class="sidebar-profile">
            <div class="sidebar-avatar">🎓</div>
            <h3>Student</h3>
            <span class="sidebar-status status-online">
                <span class="status-dot"></span>
                Active
            </span>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.header("⚙️ Settings")

        # Endee Database Settings
        st.subheader("🗄️ Endee Database")
        use_endee = st.toggle(
            "Use Endee Server",
            value=st.session_state.get("use_endee", False),
            help="Use Endee vector database instead of local FAISS",
        )
        st.session_state.use_endee = use_endee

        if use_endee:
            endee_url = st.text_input(
                "Server URL",
                value=st.session_state.get("endee_url", "http://localhost:8080"),
                help="Endee server URL",
            )
            st.session_state.endee_url = endee_url

            endee_token = st.text_input(
                "Auth Token (optional)",
                value=st.session_state.get("endee_token", ""),
                type="password",
                help="Endee server authentication token",
            )
            st.session_state.endee_token = endee_token

            if st.button("🔄 Reconnect", help="Reinitialize with new settings"):
                st.rerun()

        st.divider()

        status = agent.get_status()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"""
            <div class="gradient-border-card" style="text-align: center;">
                <span style="font-size: 1.5rem;">📄</span>
                <div style="font-size: 1.5rem; font-weight: 600; color: #00D4FF;">{status["document_count"]}</div>
                <small style="color: #A0A0A0;">Chunks</small>
            </div>
            """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
            <div class="gradient-border-card" style="text-align: center;">
                <span style="font-size: 1.5rem;">📐</span>
                <div style="font-size: 1.5rem; font-weight: 600; color: #7B68EE;">{status["embedding_dim"]}</div>
                <small style="color: #A0A0A0;">Dimensions</small>
            </div>
            """,
                unsafe_allow_html=True,
            )

        new_threshold = st.slider(
            "🎯 Similarity Threshold", 0.0, 1.0, status["threshold"], 0.1
        )
        if new_threshold != status["threshold"]:
            agent.set_threshold(new_threshold)

        st.divider()
        st.subheader("📁 Upload Files")

        def format_file_size(size_bytes):
            if size_bytes < 1024:
                return f"{size_bytes} B"
            elif size_bytes < 1024 * 1024:
                return f"{size_bytes / 1024:.1f} KB"
            else:
                return f"{size_bytes / (1024 * 1024):.1f} MB"

        def get_file_icon(filename):
            ext = filename.split(".")[-1].lower()
            if ext == "pdf":
                return "📄"
            return "📝"

        uploaded_files = st.file_uploader(
            "Drag & drop files here",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="file_uploader",
        )

        if uploaded_files:
            new_files = []
            for uploaded_file in uploaded_files:
                file_id = f"{uploaded_file.name}_{uploaded_file.size}"
                if file_id not in st.session_state.uploaded_files_status:
                    new_files.append((file_id, uploaded_file))

            for file_id, uploaded_file in new_files:
                file_info = {
                    "name": uploaded_file.name,
                    "size": uploaded_file.size,
                    "status": "⏳ Pending",
                    "chunks": 0,
                    "pages": 0,
                    "words": 0,
                    "file": uploaded_file,
                }
                st.session_state.uploaded_files_status[file_id] = file_info

        if st.session_state.uploaded_files_status:
            file_ids = list(st.session_state.uploaded_files_status.keys())

            for file_id in file_ids:
                file_info = st.session_state.uploaded_files_status[file_id]
                if file_info["status"] == "⏳ Pending":
                    with st.spinner(f"Processing {file_info['name']}..."):
                        try:
                            uploaded_file = file_info["file"]
                            success, message, text, page_count, word_count = (
                                process_uploaded_file(
                                    uploaded_file,
                                    doc_processor,
                                    embedding_gen,
                                    vector_db,
                                )
                            )
                            if success:
                                file_info["status"] = "✅ Processed"
                                file_info["chunks"] = int(message.split()[1])
                                file_info["pages"] = page_count
                                file_info["words"] = word_count
                                st.session_state.all_text += " " + text
                                st.session_state.stats_docs = len(
                                    [
                                        f
                                        for f in st.session_state.uploaded_files_status.values()
                                        if f["status"] == "✅ Processed"
                                    ]
                                )
                            else:
                                file_info["status"] = "❌ Error"
                        except Exception as e:
                            file_info["status"] = "❌ Error"

            st.markdown("### 📋 Uploaded Files")
            for file_id, file_info in st.session_state.uploaded_files_status.items():
                icon = get_file_icon(file_info["name"])
                size_str = format_file_size(file_info["size"])
                status = file_info["status"]

                status_color = {
                    "⏳ Pending": "🟡",
                    "✅ Processed": "🟢",
                    "❌ Error": "🔴",
                }.get(status, "⚪")

                info_text = file_info["name"]
                if file_info["status"] == "✅ Processed":
                    info_text += f" • {file_info['chunks']} chunks"
                    if file_info["pages"] > 0:
                        info_text += f" • {file_info['pages']} pages"
                    info_text += f" • {file_info['words']} words"

                st.markdown(
                    f"{icon} **{file_info['name']}** ({size_str}) {status} {info_text}"
                )

            if any(
                f["status"] == "⏳ Pending"
                for f in st.session_state.uploaded_files_status.values()
            ):
                if st.button("⚡ Process All Files", use_container_width=True):
                    pass

            processed_count = len(
                [
                    f
                    for f in st.session_state.uploaded_files_status.values()
                    if f["status"] == "✅ Processed"
                ]
            )
            total_chunks = sum(
                f["chunks"]
                for f in st.session_state.uploaded_files_status.values()
                if f["status"] == "✅ Processed"
            )
            total_pages = sum(
                f["pages"]
                for f in st.session_state.uploaded_files_status.values()
                if f["status"] == "✅ Processed"
            )
            total_words = sum(
                f["words"]
                for f in st.session_state.uploaded_files_status.values()
                if f["status"] == "✅ Processed"
            )

            if processed_count > 0:
                st.markdown(
                    f"""
<div class="feature-card" style="background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);">
<b>📊 Processing Summary</b><br>
• Files: {processed_count}<br>
• Chunks: {total_chunks}<br>
• Pages: {total_pages}<br>
• Words: {total_words}
</div>
""",
                    unsafe_allow_html=True,
                )

        st.divider()
        if st.button("🗑️ Clear All Data", use_container_width=True):
            vector_db.clear()
            st.session_state.all_text = ""
            st.session_state.chat_history = []
            st.session_state.notes = []
            st.session_state.current_flashcards = []
            st.session_state.quiz_questions = []
            st.session_state.stats_docs = 0
            st.session_state.revealed_card = None
            st.session_state.uploaded_files_status = {}
            st.success("✅ All data cleared!")

    # Ask AI Section
    st.markdown(
        """
        <div class="icon-header">
            <span class="icon">💬</span>
            <h2>Ask Questions About Your Documents</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f"<div class='feature-card'><strong>👤 You:</strong> {msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            source = msg.get("source", "LLM")
            score = msg.get("score", 0)
            source_icon = "🤖" if source == "LLM" else "📚"
            st.markdown(
                f"<div class='feature-card'><strong>{source_icon} Assistant ({source})</strong><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )

    user_input = st.chat_input("💭 Ask about your documents...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("🤔 Thinking..."):
            response, source, score = agent.query(user_input)
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": response,
                "source": source,
                "score": score,
            }
        )
        st.rerun()

    st.divider()

    # Tabs for different features
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📝 Notes",
            "🗂️ Flashcards",
            "❓ Quiz",
            "📋 Summary",
            "💡 Concepts",
        ]
    )

    with tab1:
        st.markdown(
            """
        <div class="icon-header">
            <span class="icon">📝</span>
            <h2>My Notes</h2>
        </div>
        """,
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            note_title = st.text_input("📌 Title", placeholder="Note title...")
        with col2:
            note_content = st.text_area(
                "📄 Content", placeholder="Write your note...", height=2
            )

        if st.button("💾 Save Note", use_container_width=True):
            if note_title and note_content:
                st.session_state.notes.append(
                    {"title": note_title, "content": note_content}
                )
                st.session_state.stats_notes += 1
                st.success("✅ Note saved!")
            else:
                st.warning("⚠️ Enter title and content")

        st.divider()

        for i, note in enumerate(st.session_state.notes):
            st.markdown(
                f"<div class='note-card'><strong>📌 {note['title']}</strong><br><br>{note['content']}</div>",
                unsafe_allow_html=True,
            )
            if st.button(f"🗑️ Delete", key=f"del_{i}"):
                st.session_state.notes.pop(i)
                st.session_state.stats_notes -= 1
                st.rerun()

    # Tab 3: Flashcards
    with tab2:
        st.markdown(
            """
        <div class="icon-header">
            <span class="icon">🗂️</span>
            <h2>Flashcards</h2>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.session_state.all_text and st.button(
            "🎴 Generate Flashcards", use_container_width=True
        ):
            with st.spinner("🎲 Creating flashcards..."):
                with st.empty():
                    st.markdown(
                        """
                    <div class="progress-container">
                        <div class="progress-bar"></div>
                    </div>
                    <p class="loading-message">Generating study cards...</p>
                    """,
                        unsafe_allow_html=True,
                    )
                    cards = study_features.generate_flashcards(
                        st.session_state.all_text, 5
                    )
                    st.session_state.current_flashcards = cards
                    st.session_state.revealed_card = None
                st.success(f"✅ Created {len(cards)} flashcards!")

        if st.session_state.current_flashcards:
            if st.session_state.revealed_card is None:
                idx = random.randint(0, len(st.session_state.current_flashcards) - 1)
                card = st.session_state.current_flashcards[idx]
                st.markdown(
                    f"<div class='flashcard'><strong>❓ Question:</strong><br><br>{card[0]}</div>",
                    unsafe_allow_html=True,
                )
                if st.button("👁️ Show Answer", use_container_width=True):
                    st.session_state.revealed_card = idx
                    st.rerun()
            else:
                card = st.session_state.current_flashcards[
                    st.session_state.revealed_card
                ]
                st.markdown(
                    f"<div class='flashcard'><strong>❓ Question:</strong><br><br>{card[0]}<br><br><strong>💡 Answer:</strong><br><br>{card[1]}</div>",
                    unsafe_allow_html=True,
                )
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("➡️ Next Card", use_container_width=True):
                        st.session_state.revealed_card = None
                        st.rerun()
                with col2:
                    if st.button("🔄 Shuffle Cards", use_container_width=True):
                        random.shuffle(st.session_state.current_flashcards)
                        st.session_state.revealed_card = None
                        st.rerun()
        else:
            st.markdown(
                """
            <div class="info-box">
                <p>📤 Upload documents and click 'Generate Flashcards' to create study cards.</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Tab 4: Quiz
    with tab3:
        st.markdown(
            """
        <div class="icon-header">
            <span class="icon">❓</span>
            <h2>Quiz Mode</h2>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.session_state.all_text and st.button(
            "📑 Generate Quiz", use_container_width=True
        ):
            with st.spinner("🎯 Creating quiz..."):
                with st.empty():
                    st.markdown(
                        """
                    <div class="progress-container">
                        <div class="progress-bar"></div>
                    </div>
                    <p class="loading-message">Generating questions...</p>
                    """,
                        unsafe_allow_html=True,
                    )
                    quiz = study_features.generate_quiz(st.session_state.all_text, 3)
                    st.session_state.quiz_questions = quiz
                st.success(f"✅ Created {len(quiz)} questions!")

        if st.session_state.quiz_questions:
            for i, q in enumerate(st.session_state.quiz_questions):
                st.markdown(
                    f"<div class='feature-card'><strong>Q{i + 1}:</strong> {q['question']}</div>",
                    unsafe_allow_html=True,
                )
                for opt in q["options"]:
                    st.markdown(f"📝 {opt}")
                st.text_input(
                    "📝 Your answer:",
                    key=f"quiz_{i}",
                    placeholder="Type your answer...",
                )
                st.markdown(f"✅ *Answer: {q['correct']}*")
                st.divider()
        else:
            st.markdown(
                """
            <div class="info-box">
                <p>📤 Upload documents and click 'Generate Quiz' to test yourself.</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Tab 5: Summary
    with tab4:
        st.markdown(
            """
        <div class="icon-header">
            <span class="icon">📋</span>
            <h2>Document Summary</h2>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.session_state.all_text and st.button(
            "📑 Generate Summary", use_container_width=True
        ):
            with st.spinner("📝 Summarizing..."):
                with st.empty():
                    st.markdown(
                        """
                    <div class="progress-container">
                        <div class="progress-bar"></div>
                    </div>
                    <p class="loading-message">Analyzing and summarizing...</p>
                    """,
                        unsafe_allow_html=True,
                    )
                    summary = study_features.summarize_text(
                        st.session_state.all_text, 5
                    )
                st.success("✅ Summary ready!")

        if (
            hasattr(st.session_state, "generated_summary")
            and st.session_state.generated_summary
        ):
            st.markdown(
                f"<div class='concept-card'>{st.session_state.generated_summary}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
            <div class="info-box">
                <p>📤 Upload documents to generate a summary.</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Tab 6: Concepts
    with tab5:
        st.markdown(
            """
        <div class="icon-header">
            <span class="icon">💡</span>
            <h2>Key Concepts</h2>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.session_state.all_text and st.button(
            "💡 Extract Concepts", use_container_width=True
        ):
            with st.spinner("🔍 Extracting concepts..."):
                with st.empty():
                    st.markdown(
                        """
                    <div class="progress-container">
                        <div class="progress-bar"></div>
                    </div>
                    <p class="loading-message">Finding key concepts...</p>
                    """,
                        unsafe_allow_html=True,
                    )
                    concepts = study_features.extract_concepts(
                        st.session_state.all_text
                    )
                    st.session_state.extracted_concepts = concepts
                st.success(f"✅ Found {len(concepts)} concepts!")

        if (
            hasattr(st.session_state, "extracted_concepts")
            and st.session_state.extracted_concepts
        ):
            for c in st.session_state.extracted_concepts:
                st.markdown(
                    f"<div class='concept-card'><div class='term'>🔑 {c['term']}</div><br>{c['definition'][:150]}...<br><small>📊 Occurrences: {c['occurrences']}</small></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
            <div class="info-box">
                <p>📤 Upload documents to extract key concepts.</p>
            </div>
            """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
