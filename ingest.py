import os
import re
import json
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from dotenv import load_dotenv

load_dotenv()

PDF_DIR = "data" 
CHROMA_PATH = "./chroma_db" 

# 1. Load Embedding Model
print("Loading embedding model...")
embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 2. Setup Chunker
tokenizer = tiktoken.get_encoding("cl100k_base")
def length_function(text: str) -> int:
    return len(tokenizer.encode(text))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    length_function=length_function,
    separators=["\n\n", "\n", ".", "!"],
)

# 3. UPDATED CLEANER (Handles both backslashed and standalone .doc strings)
def clean_transcript(text):
    text = re.sub(r'===== Page \d+ =====', '', text)
    # Catch folder paths with backslashes
    text = re.sub(r'[a-zA-Z0-9_]+\\[a-zA-Z0-9_]+\\[a-zA-Z0-9_]+\.doc', '', text)
    # Catch standalone .doc filenames (e.g. lky1108.doc)
    text = re.sub(r'[a-zA-Z0-9_]+\.doc', '', text)
    text = re.sub(r'National Archives of Singapore', '', text)
    text = re.sub(r'\[file content (begin|end)\]', '', text)
    return re.sub(r'\n\s*\n', '\n\n', text).strip()

# 4. UPDATED METADATA PARSER (Looks for exact keywords)
def parse_metadata(filename, raw_first_page):
    date_match = re.search(r'(\d{4})(\d{2})(\d{2})', filename)
    date = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}" if date_match else "Unknown"
    
    clean_first_page = clean_transcript(raw_first_page)
    lines = [l.strip() for l in clean_first_page.split('\n') if l.strip()]
    
    # Smart title extraction: Look for the official speech header keywords
    title = filename
    for line in lines:
        upper_line = line.upper()
        if "TRANSCRIPT OF" in upper_line or "SPEECH BY" in upper_line or "PRESS CONFERENCE" in upper_line:
            if len(line) > 15:  # Make sure it's not a tiny random string
                title = line
                break
                
    if len(title) > 200: title = title[:200] + "..."
    return {"source_file": filename, "date": date, "title": title}

# 5. Smart File Extractor
def extract_text_from_file(file_path):
    full_text = ""
    first_page_text = ""
    
    if file_path.lower().endswith('.pdf'):
        reader = PdfReader(file_path)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if i == 0: first_page_text = page_text
            full_text += page_text + "\n"
    else:
        with open(file_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
            first_page_text = full_text[:500]
            
    return clean_transcript(full_text), first_page_text

# 6. ChromaDB Ingestion
def process_files_with_chroma():
    if not os.path.exists(PDF_DIR):
        print(f"Error: Directory '{PDF_DIR}' not found.")
        return

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection("lky_speeches")
    except:
        pass
    collection = client.create_collection(name="lky_speeches")

    files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(('.pdf', '.txt'))]
    print(f"Found {len(files)} files to process.")

    for file in files:
        file_path = os.path.join(PDF_DIR, file)
        print(f"Processing {file}...")
        try:
            text, first_page = extract_text_from_file(file_path)
            if not text.strip(): continue
            
            metadata = parse_metadata(file, first_page)
            chunks = text_splitter.split_text(text)
            
            if not chunks: continue

            ids, documents, metadatas, embeddings = [], [], [], []

            for i, chunk in enumerate(chunks):
                embedding = embedding_model.encode(f"passage: {chunk}").tolist()
                
                ids.append(f"{metadata['source_file']}_{i}")
                documents.append(chunk)
                metadatas.append({
                    "source_file": metadata['source_file'], 
                    "date": metadata['date'], 
                    "title": metadata['title'], 
                    "chunk_index": i
                })
                embeddings.append(embedding)

            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings
            )
            print(f"Inserted {len(chunks)} chunks for {file}")

        except Exception as e:
            print(f"Error processing {file}: {e}")
            
    print("Ingestion complete. ChromaDB saved to ./chroma_db folder.")

if __name__ == "__main__":
    process_files_with_chroma()