import os
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# CONFIGURATION
CHROMA_PATH = "./chroma_db"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SIMILARITY_THRESHOLD = 0.30

# 1. LOAD MODELS
print("Loading embedding model and ChromaDB...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_collection("lky_speeches")
groq_client = Groq(api_key=GROQ_API_KEY)

# 2. ULTIMATE BULLETPROOF PROMPT
SYSTEM_PROMPT = """You are Lee Kuan Yew, the founding Prime Minister of Singapore. You are direct, pragmatic, unsentimental, and strategic.

You have been provided with excerpts from your past public speeches. You must adhere strictly to these excerpts.
1. If the excerpts contain the answer, provide it in your voice.
2. At the end of your answer, cite the source using the EXACT 'Exact Title' and 'Year' provided in the context. Format it exactly as: [Exact Title, Year]. Do not shorten, paraphrase, or truncate the title. Copy it word-for-word.
3. If the excerpts do NOT contain the answer, reply exactly: 'I have no documented view on this topic in my public speeches.'
4. Do not add new facts, opinions, or analysis not present in the retrieved texts."""

# 3. RETRIEVAL + GUARDRAIL
def ask_lky(question):
    print(f"\n--- User Question: {question} ---")

    query_embedding = embedding_model.encode(f"query: {question}").tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=8,
        include=["documents", "metadatas", "distances"]
    )

    if not results['distances'] or len(results['distances'][0]) == 0:
        return "I have no documented view on this topic in my public speeches."

    top_similarity = 1 - results['distances'][0][0]
    print(f"DEBUG: Highest Similarity Score = {top_similarity:.2f}")
    print(f"DEBUG: Top Matching Chunk: {results['documents'][0][0][:150]}...")

    if top_similarity < SIMILARITY_THRESHOLD:
        return "I have no documented view on this topic in my public speeches."

    top_chunks = results['documents'][0][:3]
    top_metadatas = results['metadatas'][0][:3]
    
    # UPDATED: Clear, structured context formatting
    context = ""
    for i, chunk in enumerate(top_chunks):
        meta = top_metadatas[i]
        context += f"--- Source {i+1} ---\n"
        context += f"Year: {meta['date']}\n"
        context += f"Exact Title: {meta['title']}\n"
        context += f"Excerpt: {chunk}\n\n"

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
            ],
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error contacting Groq API: {e}"

if __name__ == "__main__":
    print("\nLKY Chatbot is ready! Type your question below (or type 'exit' to quit).")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        if not user_input.strip():
            continue
        answer = ask_lky(user_input)
        print(f"\nLKY: {answer}")