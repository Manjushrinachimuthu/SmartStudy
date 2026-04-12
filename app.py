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
from backend.vectordb import VectorDatabase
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
    .main-header {font-size: 2.5rem;font-weight: bold;color: #00D4FF;text-align: center;margin-bottom: 0.5rem;}
    .feature-card {padding: 1rem;border-radius: 0.5rem;margin: 0.5rem 0;background: #1E1E1E;border: 1px solid #333;border-left: 4px solid #00D4FF;}
    .flashcard {padding: 1.5rem;border-radius: 0.5rem;margin: 0.5rem 0;background: #1E1E1E;text-align: center;font-size: 1.1rem;border: 1px solid #333;}
    .quiz-option {padding: 0.75rem;margin: 0.5rem 0;border-radius: 0.5rem;background: #1E1E1E;border: 1px solid #333;cursor: pointer;}
    .quiz-option:hover {background: #2D2D2D;}
    .note-card {padding: 1rem;border-radius: 0.5rem;margin: 0.5rem 0;background: #1E1E1E;border: 1px solid #333;border-left: 4px solid #FFA000;}
    .concept-card {padding: 1rem;border-radius: 0.5rem;margin: 0.5rem 0;background: #1E1E1E;border: 1px solid #333;}
    section[data-testid="stSidebar"] {background: #121212;}
    .stTabs > div > div > button {background: #1E1E1E;color: #CCC;}
    div[data-baseweb="tab-list"] button {background: #1E1E1E;color: #CCC;}
    div[data-baseweb="tab-list"] button[aria-selected="true"] {background: #00D4FF;color: #000;}
    .stTextInput > div > div {background: #1E1E1E;}
    .stTextArea > div > div {background: #1E1E1E;}
    div[data-testid="stChatInput"] {background: #1E1E1E;}
    .stApp {background: #0E0E0E;}
    div[data-testid="stVerticalBlock"] {background: #0E0E0E;}
    .stMarkdown {color: #E0E0E0;}
    p, li, div {color: #E0E0E0 !important;}
    h1, h2, h3, h4, h5, h6 {color: #E0E0E0 !important;}
    input, textarea {background: #1E1E1E !important;color: #E0E0E0 !important;}
    .stButton > button {background: #00D4FF;color: #000;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def initialize_components():
    embedding_gen = EmbeddingGenerator()
    embedding_dim = embedding_gen.get_embedding_dimension()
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
        chunks = doc_processor.process_uploaded_file(uploaded_file)
        if not chunks:
            return False, "No text content found.", ""

        full_text = " ".join(chunks)
        embeddings = embedding_gen.encode(chunks)
        vector_db.add_embeddings(embeddings, chunks)
        return True, f"Processed {len(chunks)} chunks", full_text
    except Exception as e:
        return False, f"Error: {str(e)}", ""


def main():
    embedding_gen, vector_db, doc_processor, agent, study_features = (
        initialize_components()
    )

    st.markdown(
        '<p class="main-header">📚 Smart Study AI Platform</p>', unsafe_allow_html=True
    )

    # Tabs for different features
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "💬 Ask AI",
            "📝 Notes",
            "🗂️ Flashcards",
            "❓ Quiz",
            "📋 Summary",
            "💡 Concepts",
        ]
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

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        status = agent.get_status()
        st.write(f"📄 Chunks: {status['document_count']}")
        st.write(f"📐 Embedding: {status['embedding_dim']}D")

        new_threshold = st.slider(
            "Similarity Threshold", 0.0, 1.0, status["threshold"], 0.1
        )
        if new_threshold != status["threshold"]:
            agent.set_threshold(new_threshold)

        st.divider()
        st.subheader("📁 Upload Files")

        uploaded_files = st.file_uploader(
            "PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True
        )

        if uploaded_files:
            for uploaded_file in uploaded_files:
                if st.button(
                    f"Process {uploaded_file.name}", key=f"btn_{uploaded_file.name}"
                ):
                    with st.spinner("Processing..."):
                        success, message, text = process_uploaded_file(
                            uploaded_file, doc_processor, embedding_gen, vector_db
                        )
                        if success:
                            st.session_state.all_text += " " + text
                        st.success(message)

        st.divider()
        if st.button("🗑️ Clear All"):
            vector_db.clear()
            st.session_state.all_text = ""
            st.session_state.chat_history = []
            st.session_state.notes = []
            st.success("Cleared!")

    # Tab 1: Ask AI
    with tab1:
        st.subheader("💬 Ask Questions")

        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='feature-card'><strong>You:</strong> {msg['content']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                source = msg.get("source", "LLM")
                score = msg.get("score", 0)
                st.markdown(
                    f"<div class='feature-card'><strong>Assistant ({source}):</strong> {msg['content']}</div>",
                    unsafe_allow_html=True,
                )

        user_input = st.chat_input("Ask about your documents...")

        if user_input:
            st.session_state.chat_history.append(
                {"role": "user", "content": user_input}
            )
            with st.spinner("Thinking..."):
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

    # Tab 2: Notes
    with tab2:
        st.subheader("📝 My Notes")

        col1, col2 = st.columns([2, 1])
        with col1:
            note_title = st.text_input("Title", placeholder="Note title...")
        with col2:
            note_content = st.text_area(
                "Content", placeholder="Write your note...", height=2
            )

        if st.button("💾 Save Note"):
            if note_title and note_content:
                st.session_state.notes.append(
                    {"title": note_title, "content": note_content}
                )
                st.success("Note saved!")
            else:
                st.warning("Enter title and content")

        st.divider()

        for i, note in enumerate(st.session_state.notes):
            st.markdown(
                f"<div class='note-card'><strong>{note['title']}</strong><br>{note['content']}</div>",
                unsafe_allow_html=True,
            )
            if st.button(f"Delete", key=f"del_{i}"):
                st.session_state.notes.pop(i)
                st.rerun()

    # Tab 3: Flashcards
    with tab3:
        st.subheader("🗂️ Flashcards")

        if st.session_state.all_text and st.button("🎴 Generate Flashcards"):
            with st.spinner("Creating flashcards..."):
                cards = study_features.generate_flashcards(st.session_state.all_text, 5)
                st.session_state.current_flashcards = cards
                st.session_state.revealed_card = None
            st.success(f"Created {len(cards)} flashcards!")

        if st.session_state.current_flashcards:
            if st.session_state.revealed_card is None:
                idx = random.randint(0, len(st.session_state.current_flashcards) - 1)
                card = st.session_state.current_flashcards[idx]
                st.markdown(
                    f"<div class='flashcard'><strong>Q:</strong> {card[0]}</div>",
                    unsafe_allow_html=True,
                )
                if st.button("👁️ Show Answer"):
                    st.session_state.revealed_card = idx
                    st.rerun()
            else:
                card = st.session_state.current_flashcards[
                    st.session_state.revealed_card
                ]
                st.markdown(
                    f"<div class='flashcard'><strong>Q:</strong> {card[0]}<br><br><strong>A:</strong> {card[1]}</div>",
                    unsafe_allow_html=True,
                )
                if st.button("➡️ Next Card"):
                    st.session_state.revealed_card = None
                    st.rerun()
        else:
            st.info(
                "Upload documents and click 'Generate Flashcards' to create study cards."
            )

    # Tab 4: Quiz
    with tab4:
        st.subheader("❓ Quiz Mode")

        if st.session_state.all_text and st.button("📑 Generate Quiz"):
            with st.spinner("Creating quiz..."):
                quiz = study_features.generate_quiz(st.session_state.all_text, 3)
                st.session_state.quiz_questions = quiz
            st.success(f"Created {len(quiz)} questions!")

        if st.session_state.quiz_questions:
            for i, q in enumerate(st.session_state.quiz_questions):
                st.markdown(
                    f"<div class='feature-card'><strong>Q{i + 1}:</strong> {q['question']}</div>",
                    unsafe_allow_html=True,
                )
                for opt in q["options"]:
                    st.markdown(f"• {opt}")
                st.text_input(
                    "Your answer:", key=f"quiz_{i}", placeholder="Type your answer..."
                )
                st.markdown(f"✅ *Answer: {q['correct']}*")
                st.divider()
        else:
            st.info("Upload documents and click 'Generate Quiz' to test yourself.")

    # Tab 5: Summary
    with tab5:
        st.subheader("📋 Document Summary")

        if st.session_state.all_text and st.button("📑 Generate Summary"):
            with st.spinner("Summarizing..."):
                summary = study_features.summarize_text(st.session_state.all_text, 5)
            st.session_state.generated_summary = summary
            st.success("Summary ready!")

        if (
            hasattr(st.session_state, "generated_summary")
            and st.session_state.generated_summary
        ):
            st.markdown(
                f"<div class='concept-card'>{st.session_state.generated_summary}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Upload documents to generate a summary.")

    # Tab 6: Concepts
    with tab6:
        st.subheader("💡 Key Concepts")

        if st.session_state.all_text and st.button("💡 Extract Concepts"):
            with st.spinner("Extracting..."):
                concepts = study_features.extract_concepts(st.session_state.all_text)
            st.session_state.extracted_concepts = concepts
            st.success(f"Found {len(concepts)} concepts!")

        if (
            hasattr(st.session_state, "extracted_concepts")
            and st.session_state.extracted_concepts
        ):
            for c in st.session_state.extracted_concepts:
                st.markdown(
                    f"<div class='concept-card'><strong>{c['term']}</strong><br>{c['definition'][:150]}...<br><small>🔑 Occurrences: {c['occurrences']}</small></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Upload documents to extract key concepts.")


if __name__ == "__main__":
    main()
