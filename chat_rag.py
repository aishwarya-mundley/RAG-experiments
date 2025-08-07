import os
from langchain.document_loaders import UnstructuredFileLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import ollama

# --- Load Documents ---
def load_documents_from_folder(folder_path):
    docs = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        loader = UnstructuredFileLoader(file_path)
        docs.extend(loader.load())
    return docs

# --- Chunking ---
def chunk_documents(documents, chunk_size=500, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)

# --- Store in ChromaDB ---
def store_in_chroma(texts, ids, collection_name="my_docs"):
    chroma_client = chromadb.Client()
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = chroma_client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    collection.add(documents=texts, ids=ids)
    print(f"✅ Stored {len(ids)} chunks in ChromaDB.")

# --- Query ChromaDB ---
def query_chroma(query_text, collection_name="my_docs", k=3):
    chroma_client = chromadb.Client()
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = chroma_client.get_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    return collection.query(query_texts=[query_text], n_results=k)

# --- Generate LLM Response ---
def generate_answer_with_ollama(question, retrieved_chunks, model="mistral"):
    context = "\n\n".join(retrieved_chunks)
    prompt = f"""You are a helpful assistant answering questions based on provided context.

Context:
{context}

Question:
{question}

Answer:"""

    response = ollama.chat(model=model, messages=[
        {"role": "user", "content": prompt}
    ])
    return response['message']['content']

# --- One-Time Setup ---
def setup_if_needed():
    index_path = os.path.expanduser("~/.chromadb/")
    if not os.path.exists(index_path) or not os.listdir(index_path):
        print("📥 First run: loading documents and building index...")
        docs = load_documents_from_folder("./data")
        chunks = chunk_documents(docs)
        texts = [chunk.page_content for chunk in chunks]
        ids = [f"chunk-{i}" for i in range(len(texts))]
        store_in_chroma(texts, ids)
    else:
        print("✅ Found existing Chroma index.")

# --- CLI Chat Loop ---
def chat_loop():
    print("\n🤖 Welcome to your local RAG chatbot! (type 'exit' to quit)\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break
        results = query_chroma(user_input)
        top_chunks = results['documents'][0]
        answer = generate_answer_with_ollama(user_input, top_chunks)
        print("\nAssistant:\n", answer, "\n")

# --- Run Everything ---
if __name__ == "__main__":
    setup_if_needed()
    chat_loop()