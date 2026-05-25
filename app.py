import os
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

os.environ["USER_AGENT"] = "UniversalWebRAG/1.0"

print("Loading database and AI models...")

# 1. Setup Database & Embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# 2. Setup the LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

print("\n✨ Ready! You can now ask questions based on your provided web links.")
print("Type 'exit' or 'quit' to stop.")
print("=" * 60)

chat_history = []

# 5. Manual RAG Loop
while True:
    user_input = input("\nYour Question: ").strip()
    
    if user_input.lower() in ['exit', 'quit']:
        print("Exiting. Goodbye!")
        break
    if not user_input:
        continue
        
    print("Thinking...\n")
    
    # -------------------------------------------------------------------------
    # STEP 1: Contextualize the question using history (Manual Query Rewriting)
    # -------------------------------------------------------------------------
    search_query = user_input
    
    if chat_history:
        # Convert history list into a plain text string for the model
        history_str = ""
        for msg in chat_history[-4:]: # Look at the last 2 turns (4 messages)
            role = "User" if isinstance(msg, HumanMessage) else "AI"
            history_str += f"{role}: {msg.content}\n"
            
        rewrite_prompt = (
            f"Given the following chat history and a new question, rewrite the question "
            f"to be a standalone search query that requires NO past context.\n\n"
            f"Chat History:\n{history_str}\n"
            f"New Question: {user_input}\n\n"
            f"Standalone Query (Output ONLY the rewritten question):"
        )
        try:
            rewrite_response = llm.invoke(rewrite_prompt)
            search_query = rewrite_response.content.strip()
            # Clean up quotes if the LLM wraps the query in them
            if search_query.startswith('"') and search_query.endswith('"'):
                search_query = search_query[1:-1]
        except Exception as e:
            print(f"⚠️ Query rewriting failed, falling back to original text. Error: {e}")
            search_query = user_input

    # -------------------------------------------------------------------------
    # STEP 2: Retrieve Relevant Chunks from Vector DB
    # -------------------------------------------------------------------------
    try:
        # Fetch the top 3 matching chunks
        retrieved_docs = vectorstore.similarity_search(search_query, k=3)
    except Exception as e:
        print(f"❌ Database Retrieval Failed: {e}")
        print("Please wait a moment and try your question again.")
        continue

    # -------------------------------------------------------------------------
    # STEP 3: Construct Prompt and Generate Final Answer
    # -------------------------------------------------------------------------
    # Combine the text from our retrieved chunks
    context_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    qa_prompt = (
        "You are an expert knowledge assistant. Use ONLY the following pieces of "
        "retrieved context to answer the question. If you don't know the answer "
        "or it isn't in the context, say that you don't know. Do not use outside knowledge.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {user_input}\n\n"
        "Answer:"
    )
    
    try:
        response = llm.invoke(qa_prompt)
        answer = response.content
    except Exception as e:
        print(f"❌ Answer Generation Failed: {e}")
        continue

    # -------------------------------------------------------------------------
    # STEP 4: Output Results & Update History
    # -------------------------------------------------------------------------
    print(f"Answer:\n{answer}\n")
    
    print("-" * 40)
    print("References used:")
    sources = set([doc.metadata.get("source") for doc in retrieved_docs])
    for source in sources:
        if source:
            print(f"- {source}")
    print("=" * 60)
    
    # Save current turn to conversational memory
    chat_history.extend([
        HumanMessage(content=user_input),
        AIMessage(content=answer)
    ])