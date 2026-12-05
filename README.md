# LKY RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions in the voice of Lee Kuan Yew, grounded in a local corpus of historical speeches and interview transcripts.

The app is designed to stay source-bound: it retrieves relevant transcript chunks from ChromaDB, applies a hard similarity guardrail, and only generates an answer when the retrieved record is strong enough. When the question is off-topic or unsupported, it refuses instead of guessing.

## Features

- **Grounded answers only**: responses are generated from retrieved transcript excerpts.
- **Hard refusal guardrail**: if top similarity is below `0.30`, the app refuses without calling the LLM.
- **Cited responses**: grounded answers include exact citations in `[Speech Title, YYYY-MM-DD]` format.
- **Local retrieval stack**: `BAAI/bge-small-en-v1.5` embeddings + persistent ChromaDB.
- **Gemini generation**: uses `gemini-3.1-flash-lite` for grounded answer generation.
- **Streamlit UI**: chat interface with sample questions and a retrieval/guardrail debug panel.
- **CLI + evaluation suite**: quick terminal chat and automated checks for retrieval/refusal behavior.

## How It Works

```mermaid
flowchart TD
    A[User question] --> B[Embed query<br/>BAAI/bge-small-en-v1.5]
    B --> C[Retrieve top chunks<br/>ChromaDB]
    C --> D{Top similarity >= 0.30?}
    D -- No --> E[Return refusal<br/>No LLM call]
    D -- Yes --> F[Build grounded context]
    F --> G[Gemini generates answer<br/>LKY persona + rules]
    G --> H[Answer + exact citations]
    E --> I[UI / CLI output]
    H --> I
```

## Project Structure

```text
lky-chatbot/
├── app.py                     # Streamlit entrypoint
├── ingest.py                  # CLI ingestion entrypoint
├── retrieve_and_generate.py   # CLI + backwards-compatible RAG exports
├── evaluate.py                # Automated evaluation suite
├── requirements.txt
├── .env.example
├── data/                      # Transcript corpus (.txt, .md, .pdf)
├── assets/                    # Demo screenshots
├── chroma_db/                 # Local vector index (generated)
└── src/
    ├── config.py              # Paths, model names, thresholds, constants
    ├── prompts/
    │   └── lky_persona.py     # System prompt and evaluation prompt
    ├── ingestion/
    │   ├── parser.py          # File parsing, cleaning, metadata extraction
    │   └── indexer.py         # Chunking, embedding, Chroma indexing
    ├── rag/
    │   ├── retriever.py       # Cached model/collection loading + retrieval
    │   ├── guardrail.py       # Similarity threshold guardrail
    │   └── generator.py       # Gemini generation + ask_lky() orchestration
    └── ui/
        └── components.py      # Streamlit UI components
```

## Setup

### 1. Install dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file (or copy `.env.example`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

`GEMINI_API_KEY` is required for generated answers. Retrieval and guardrail checks can still run locally.

### 3. Build the vector index

```bash
python ingest.py
```

This reads supported transcripts from `data/`, cleans and chunks them, creates embeddings with the BGE `passage:` prefix, and stores them in `./chroma_db`.

## Usage

### Run the Streamlit app

```bash
streamlit run app.py
```

The UI includes sample questions, chat history, and a **“🔍 RAG Retrieval & Guardrail”** panel that shows the top similarity score and retrieved chunks.

### Run the CLI

```bash
python retrieve_and_generate.py
```

### Run evaluation

```bash
python evaluate.py
```

The evaluation suite checks:
- grounded questions retrieve on-theme sources above the threshold,
- out-of-scope questions trigger the hard refusal guardrail,
- live grounded answers (when `GEMINI_API_KEY` is set) include citations and avoid assistant filler.

## Python API

```python
from retrieve_and_generate import ask_lky

result = ask_lky("Why did Lee Kuan Yew emphasize integrity in government?")
# {
#   "answer": "... [Speech Title, YYYY-MM-DD]",
#   "sources": [...],
#   "max_score": 0.62,
#   "refused": False
# }
```

## Corpus Notes

- The `data/` directory contains the transcript corpus used for retrieval (`.txt`/`.md`/`.pdf`).
- For best metadata extraction, use filenames like `YYYY-MM-DD_Speech_Title.txt` or include `Title:` / `Date:` headers in text files.
- After adding or changing corpus files, rebuild the index with `python ingest.py`.

## Guardrail

Default refusal message:

```text
I have not addressed this specific matter in my public speeches or writings, and I do not speculate without facts.
```

This refusal is returned when retrieval confidence is too low (top similarity `< 0.30`).

## Screenshots

**Grounded answer**  
![Grounded answer](assets/ss1.png)

**Guardrail refusal**  
![Guardrail refusal](assets/ss2.png)

## Notes

- This is a portfolio/demo project, not a complete historical archive.
- Answers should be interpreted as grounded generations constrained by retrieved transcript excerpts.
- The local Chroma index (`chroma_db/`) is generated and ignored by git.
