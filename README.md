# Smart Study Assistant

An Agentic AI-powered study assistant that uses vector search (FAISS) for document-based Q&A or falls back to LLM generation when no relevant context is found.

## Project Structure

```
smartstudy/
├── backend/
│   ├── __init__.py
│   ├── embedding.py      # Sentence-transformer embeddings
│   ├── vectordb.py       # FAISS vector database management
│   ├── agent.py          # Agentic decision logic
│   └── document.py       # PDF/TXT file processing
├── app.py                # Streamlit frontend
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Features

- **Agentic AI**: Automatically decides between vector search and LLM generation
- **Document Upload**: Supports PDF and TXT file uploads
- **Vector Search**: Uses FAISS with sentence-transformers (all-MiniLM-L6-v2)
- **Chat History**: Maintains conversation context
- **Threshold Logic**: Configurable similarity threshold for agent decision

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the sentence-transformer model (automatically done on first run)

## Usage

1. Run the Streamlit app:
```bash
streamlit run app.py
```

2. Open your browser at https://aismartstudygit-hbjjcmdir6s2oueuheqrgg.streamlit.app/

3. Upload PDF or TXT files using the sidebar

4. Ask questions about your documents

## Deployment

### Streamlit Cloud
1. Push your code to GitHub
2. Go to [Streamlit Cloud](https://share.streamlit.io)
3. Connect your repository
4. Deploy `app.py` as the main file

### Render
1. Create a `render.yaml` or use web service
2. Set build command: `pip install -r requirements.txt`
3. Set start command: `streamlit run app.py`

## Configuration

- **Similarity Threshold**: Default is 0.5 (configurable in agent.py)
- **Chunk Size**: Default is 500 characters (configurable in document.py)
- **Model**: all-MiniLM-L6-v2 (sentence-transformers)

## License

MIT
