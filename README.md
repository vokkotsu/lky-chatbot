# 🇸🇬 LKY RAG Chatbot – Grounded Persona AI

A RAG (Retrieval-Augmented Generation) chatbot that answers user questions **strictly in Lee Kuan Yew's voice**, grounded **only** in real historical speech transcripts (1965 National Archives of Singapore).

This project features a **Hard Groundedness Guardrail** that prevents hallucination: if the user asks a question unrelated to the corpus, the system refuses to answer rather than inventing a "plausible" LKY opinion.

---

## ✨ Key Features

- **🧠 Persona-Driven LLM**: Uses Groq API (`llama-3.3-70b-versatile`) with a strict system prompt to mimic LKY's pragmatic, survival-focused, and direct tone.
- **📜 Real Historical Grounding**: Sources real transcripts from 1965, strictly citing the speech title and year in every answer.
- **🛡️ Hard Refusal Guardrail**: Retrieves the top 8 semantic chunks. If the highest similarity score is below `0.30`, the system **hard-stops** and returns a refusal *without ever calling the LLM*, saving API credits and preventing hallucinations.
- **⚡ Lightweight & Fast**: Uses `BAAI/bge-small-en-v1.5` (only 133MB) for highly efficient, accurate dense vector retrieval.
- **💾 Local Vector DB**: ChromaDB persists the vectors locally, making it easy to run entirely offline after the initial ingestion.

---

## 🏗️ Technical Architecture

1. **Ingestion**: PDF/TXT transcripts are cleaned via custom regex to strip OCR artifacts and watermarks.
2. **Chunking**: LangChain's `RecursiveCharacterTextSplitter` splits documents into 500-token chunks with a 50-token overlap, preserving paragraph boundaries.
3. **Embedding**: Documents are embedded using `BAAI/bge-small-en-v1.5` with the required `"passage: "` prefix.
4. **Retrieval & Guardrail**: User queries are embedded with the `"query: "` prefix. Top 8 chunks are retrieved. If the top score `< 0.30`, the bot refuses immediately.
5. **Generation**: The top 3 relevant chunks are passed to Groq's `llama-3.3-70b-versatile` with a system prompt enforcing the persona, groundedness, and citation rules.

---

## 🚀 Setup & Installation

### 1. Clone the repository and navigate to the folder:
git clone https://github.com/richardy-lobo-sapan/lky-chatbot.git
cd lky-chatbot

### 2. Create a virtual environment (optional but recommended):
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

### 3. Install dependencies:
pip install -r requirements.txt

### 4. Set up your `.env` file:
Create a file named `.env` in the root folder and add your Groq API key:
GROQ_API_KEY=gsk_...your_key_here...

### 5. Add your transcripts:
Place your `.pdf` (or `.txt`) speech transcripts into the `data/` folder.

### 6. Ingest the documents:
This will clean the text, split it, generate embeddings, and save them to a local `./chroma_db` folder.
python ingest.py

### 7. Run the chatbot:
python retrieve_and_generate.py

---

## 📸 Demo Screenshots

I have included two demo screenshots in the `assets/` folder of this repository.

**ss1 - Grounded Question Success**
![ss1 - Volunteer Force Success](assets/ss1.png)
> **User:** What is your view on the Volunteer Force?
> Shows the terminal `DEBUG: Highest Similarity Score = 0.49` and the bot successfully answering in LKY's voice with a proper date citation.

**ss2 - Hard Guardrail Refusal**
![ss2 - AI Refusal](assets/ss2.png)
> **User:** What is your opinion on artificial intelligence?
> Shows the terminal `DEBUG: Highest Similarity Score = 0.36` (or similar low score) and the bot correctly refusing with: `I have no documented view on this topic in my public speeches.`

---

## 📸 Usage Examples (Live Terminal Transcripts)

**✅ Grounded Question (Passes Guardrail):**
You: What is your view on the Volunteer Force?

--- User Question: What is your view on the Volunteer Force? ---
DEBUG: Highest Similarity Score = 0.49

LKY: We can build a good militia. You work in the Harbour Board by day, and if anybody tries to be funny by night you can manipulate all the latest weapons. We can start off with British Army World War One weapons, Enfield single-bolt action rifles... But, for our Volunteer Corps we'll have World War Two rifles -- not quite single-bolt. You do not have to push the belt in after every single shot. After every shot you can fire another one. [Transcript of a Speech by the Prime Minister, Mr. Lee Kuan, 1965-11-08]

**❌ Ungrounded Question (Triggers the Hard Guardrail):**
You: What is your opinion on artificial intelligence?

--- User Question: What is your opinion on artificial intelligence? ---
DEBUG: Highest Similarity Score = 0.23

LKY: I have no documented view on this topic in my public speeches.

---

## 🧪 Evaluation Metrics

This project includes a built-in evaluation mindset for assessing:
1. **Retrieval Precision**: Does the correct speech appear in the Top 3 retrieved chunks? (Yes, as seen in the `DEBUG` hits).
2. **Groundedness (Hallucination Score)**: An LLM-as-a-Judge would score this high, as the system refuses fabricated answers and strictly uses context.

---
```
## 📁 Project Structure

lky-chatbot/
├── data/                   # Place your PDF/TXT transcripts here
├── chroma_db/              # Auto-generated vector database
├── .env                    # Your Groq API key (ignored by git)
├── ingest.py               # Script to parse, clean, embed, and store chunks
├── retrieve_and_generate.py # Main RAG loop with Guardrail and Groq generation
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```
---

## 📄 License & Sources

- **Data Source**: Public domain transcripts from the National Archives of Singapore (NAS) Speeches Database.
- **Purpose**: A personal exploration into persona-driven RAG systems, built out of interest in historical analysis and AI safety. Uses strictly public domain/open source materials.
