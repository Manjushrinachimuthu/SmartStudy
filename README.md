# Smart Study Assistant

An Agentic AI-powered study assistant with optional Endee vector database integration for document-based Q&A, with fallback to LLM generation when no relevant context is found.
<img width="1906" height="938" alt="Screenshot 2026-04-12 192037" src="https://github.com/user-attachments/assets/6d6d81e9-6885-4f4f-bba6-d3a8afeb0a46" />

## Project Structure

```
smartstudy/
├── backend/
│   ├── __init__.py
│   ├── embedding.py      # Sentence-transformer embeddings
│   ├── vectordb.py       # FAISS + Endee vector database
│   ├── agent.py          # Agentic decision logic
│   ├── document.py       # PDF/TXT file processing
│   └── study_features.py # Flashcards, quiz, summary generation
├── endee-master/         # Endee vector database (source code)
│   ├── src/              # C++ source files
│   ├── docs/              # Documentation
│   ├── third_party/       # Dependencies
│   └── infra/             # Docker files
├── app.py                # Streamlit frontend
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

## Features

- **Agentic AI**: Automatically decides between vector search and LLM generation
- **Document Upload**: Supports PDF and TXT file uploads
- **Vector Search**: FAISS (local) or Endee (server-based)
- **Chat History**: Maintains conversation context
- **Threshold Logic**: Configurable similarity threshold for agent decision
- **Study Tools**: Flashcards, quizzes, summaries, notes

## Endee Vector Database

This project supports two vector databases:

1. **FAISS** (default, local) - No additional setup required
2. **Endee** (server-based) - High-performance vector database

### Running Endee Server

```bash
# Using Docker (recommended)
docker run \
  --ulimit nofile=100000:100000 \
  -p 8080:8080 \
  -v ./endee-data:/data \
  --name endee-server \
  endeeio/endee-server:latest
```

Or build from source:
```bash
cd endee-master
docker build --build-arg BUILD_ARCH=avx2 -t endee-server -f ./infra/Dockerfile .
docker run -p 8080:8080 -v ./endee-data:/data endee-server
```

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

5. Optional: Enable Endee server in the sidebar settings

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

- **Similarity Threshold**: Default is 0.5 (configurable in sidebar)
- **Chunk Size**: Default is 500 characters (configurable in document.py)
- **Model**: all-MiniLM-L6-v2 (sentence-transformers)
- **Endee Server**: Configure URL and auth token in sidebar

## License

MIT
