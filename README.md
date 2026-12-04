# 🇸🇬 LKY RAG Chatbot – Grounded Persona AI

A Retrieval-Augmented Generation (RAG) chatbot that answers questions in **Lee Kuan Yew's voice**, grounded in real historical speech transcripts. It is designed to be **strictly source-bound**: when the record is weak or off-topic, the system refuses instead of guessing.

This fork upgrades the original project with a reusable RAG API, a broader multi-decade starter corpus, a clean Streamlit chat UI, and an automated evaluation suite.

## What’s included

- **Grounded persona RAG**: `BAAI/bge-small-en-v1.5` embeddings + ChromaDB retrieval + Gemini (`gemini-3.1-flash-lite`) generation.
- **Hard refusal guardrail**: if the top retrieved similarity score is `< 0.30`, the app returns a refusal **without calling the LLM**.
- **Authentic voice constraints**: pragmatic, unsentimental, direct, structured; no “As an AI” / assistant filler.
- **Exact citations**: grounded answers cite sources as `[Speech Title, YYYY-MM-DD]`.
- **Reusable Python API**: `ask_lky(question: str) -> {answer, sources, max_score, refused}`.
- **Expanded ingestion**: parses `.txt`, `.md`, and `.pdf` from `data/` and extracts title/date metadata.
- **Seed corpus (out of the box)**: 5 starter transcripts spanning 1965–2009, plus the original 1965 PDFs.
- **Streamlit web UI**: chat interface with sample questions and a retrieval/guardrail inspector.
- **Automated evaluation**: `evaluate.py` checks guardrail behavior and (optionally) live grounded answers.

## Project structure

```text
lky-chatbot/
├── app.py                     # Streamlit web chat UI
├── evaluate.py                # Automated evaluation suite
├── ingest.py                  # Parse/chunk/embed transcripts into ChromaDB
├── retrieve_and_generate.py   # RAG retrieval + hard guardrail + Gemini generation
├── requirements.txt           # Python dependencies
├── README.md
├── .env.example
├── data/                      # Source transcripts (.txt/.md/.pdf)
├── assets/                    # Demo screenshots
└── chroma_db/                 # Local vector DB (generated, gitignored)
```

## Quick start

### 1. Install dependencies

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file (or copy `.env.example`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> `GEMINI_API_KEY` is required for generated answers. Retrieval/guardrail logic still works locally, and the evaluation suite can run its retrieval checks without it.

### 3. Build the vector index

```bash
python ingest.py
```

This reads supported transcripts from `data/`, cleans them, chunks them, embeds them with `BAAI/bge-small-en-v1.5` (`passage:` prefix), and stores vectors in `./chroma_db`.

### 4. Run the web UI (recommended)

```bash
streamlit run app.py
```

The UI includes:
- sample grounded questions,
- an out-of-scope question to trigger the guardrail,
- chat history,
- a collapsible **“🔍 RAG Retrieval & Guardrail”** panel showing top similarity score and retrieved chunks.

### 5. Run the CLI

```bash
python retrieve_and_generate.py
```

## How the RAG guardrail works

1. **Embed the question** with the BGE query prefix (`query: ...`).
2. **Retrieve top chunks** from ChromaDB (`n_results=8`).
3. **Compute top similarity** as `1 - cosine_distance`.
4. **Hard refusal guardrail**: if top similarity `< 0.30`, return the refusal immediately (no LLM call).
5. **Grounded generation**: otherwise pass the top chunks to Gemini (`gemini-3.1-flash-lite`) with a strict LKY persona prompt and require exact `[Speech Title, YYYY-MM-DD]` citations.

Default refusal:

```text
I have not addressed this specific matter in my public speeches or writings, and I do not speculate without facts.
```

## Reusable Python API

```python
from retrieve_and_generate import ask_lky

result = ask_lky("Why was meritocracy important to Singapore?")
# {
#   "answer": "... [Speech Title, YYYY-MM-DD]",
#   "sources": [...],      # retrieved chunks with score/metadata
#   "max_score": 0.52,
#   "refused": False
# }
```

## Seed corpus (starter transcripts)

The `data/` folder includes 5 curated starter `.txt` transcripts so the app works immediately after ingestion:

1. `1965-08-09_Separation_Press_Conference.txt` — independence and survival of a small nation
2. `1971-04-26_Commonwealth_Speech_Meritocracy.txt` — meritocracy, clean government, anti-corruption
3. `1984-08-19_National_Day_Rally_Bilingualism.txt` — education, bilingualism, pragmatism
4. `2000-10-01_From_Third_World_to_First_Excerpts.txt` — rule of law, economic strategy, talent
5. `2009-10-27_US_China_Geopolitics_Speech.txt` — US-China balance and small-state diplomacy

It also keeps the original 1965 NAS PDF transcripts from the upstream project.

### Adding your own transcripts

Drop `.txt`, `.md`, or `.pdf` files into `data/` and rerun `python ingest.py`.

For best metadata extraction, use filenames like:

```text
YYYY-MM-DD_Speech_Title.txt
```

Or include a simple header at the top of text files:

```text
Title: Speech Title Here
Date: 1971-04-26
```

## Automated evaluation

Run:

```bash
python evaluate.py
```

The suite checks:
- **Retrieval/guardrail**: grounded questions retrieve on-theme sources above the threshold; out-of-scope questions fall below it.
- **Hard refusal behavior**: out-of-scope prompts trigger the refusal path.
- **Live grounded answers (optional)**: when `GEMINI_API_KEY` is set, verifies grounded responses include citations and avoid AI filler.

## Demo screenshots

**ss1 - Grounded question success**  
![ss1 - Grounded question success](assets/ss1.png)

**ss2 - Hard guardrail refusal**  
![ss2 - Hard guardrail refusal](assets/ss2.png)

## Notes on sources & safety

- **Data source**: public-domain/open historical transcripts (including NAS speech material in the original corpus).
- **Safety property**: the hard refusal guardrail prevents unsupported persona answers when retrieval confidence is low.
- **Limitation**: this is a persona-grounded demo, not a complete historical archive or a scholarly citation system.

## License

Uses public-domain/open source materials for educational and demonstration purposes. See upstream repository context for original project history.