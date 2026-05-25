import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Suppress the LangChain User-Agent warning
os.environ["USER_AGENT"] = "UniversalWebRAG/1.0"

def get_user_links():
    print("=" * 60)
    print("  Universal Web RAG - Data Ingestion Setup")
    print("=" * 60)
    print("Please paste your URLs below (documentation, articles, blogs, etc.).")
    print("Press Enter on a blank line when you are finished.")
    print("-" * 60)
    
    urls = []
    while True:
        url = input(f"Enter URL #{len(urls) + 1}: ").strip()
        if not url:
            break
        urls.append(url)
        
    return urls

def main():
    urls = get_user_links()
    
    if not urls:
        print("❌ No links provided. Exiting ingestion process.")
        return

    print(f"\nProceeding with {len(urls)} links...")

    print("Fetching web pages...")
    loader = WebBaseLoader(urls)
    docs = loader.load()
    print("printing the fethced docs .....")
    print(docs)
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    splits = text_splitter.split_documents(docs)

    print("Generating embeddings and saving to ChromaDB (with rate limit protection)...")
    # Initialize the embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    
    # Initialize the empty database
    vectorstore = Chroma(
        persist_directory="./chroma_db", 
        embedding_function=embeddings
    )
    
    # Add documents in small batches to respect Google's free-tier rate limits
    batch_size = 50
    
    for i in range(0, len(splits), batch_size):
        batch = splits[i : i + batch_size]
        print(f"Saving chunks {i + 1} to {min(i + batch_size, len(splits))} out of {len(splits)}...")
        print(batch)
        vectorstore.add_documents(batch)
        
        # If there are more batches left, sleep to prevent HTTP 429 quota errors
        if i + batch_size < len(splits):
            print("Pausing for 15 seconds to respect API rate limits...")
            time.sleep(15)

    print(f"\n✨ Success! Data from {len(urls)} pages stored in the ./chroma_db directory.")
    print("You can now run 'python app.py' to ask questions.")

if __name__ == "__main__":
    main()