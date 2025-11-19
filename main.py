# Here i created a Simple RAG Q&A System for Ambedkar's Speech
# This script builds a command-line Q&A system using LangChain, ChromaDB, HuggingFace embeddings, and Ollama.
# It ingests speech.txt, creates a vector store, and answers questions based on retrieved chunks.

from langchain_community.document_loaders import TextLoader  # Step 1: Load the text file
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter 
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)  # Step 2: Split into chunks
from langchain_community.embeddings import HuggingFaceEmbeddings  # Step 3: Create embeddings
from langchain_community.vectorstores import Chroma  # Step 3: Store in ChromaDB
from langchain_community.llms import Ollama  # Step 5: Use Mistral via Ollama
from langchain_classic.chains import RetrievalQA  # Step 4-5: Retrieval chain for Q&A

import os

# Ensure Ollama is running (run 'ollama serve' in another terminal if needed)

def build_rag_pipeline():
    """
    Builds the full RAG pipeline: load -> split -> embed -> store -> QA chain.
    Returns the RetrievalQA chain.
    """
    # Step 1: Load the document
    loader = TextLoader("speech.txt")
    documents = loader.load()
    print("Loaded document from speech.txt")

    # Step 2: Split into chunks (chunk_size=500, overlap=50 for small text)
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    texts = text_splitter.split_documents(documents)
    print(f"Split into {len(texts)} chunks")

    # Step 3: Create embeddings and store in ChromaDB
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # Persist the vector store in a local directory
    db = Chroma.from_documents(texts, embeddings, persist_directory="./chroma_db")
    db.persist()  # Save to disk for reuse
    print("Created and persisted vector store in ./chroma_db")

    # Step 4-5: Set up LLM and RetrievalQA chain
    llm = Ollama(model="mistral")  # Local Mistral 7B via Ollama
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # Simple stuffing of context into prompt
        retriever=db.as_retriever(search_kwargs={"k": 3}),  # Retrieve top 3 chunks
        return_source_documents=True,  # For debugging: shows retrieved docs
    )
    return qa_chain

def main():
    """Command-line interface: Build pipeline and answer questions interactively."""
    print("Building RAG pipeline...")
    qa = build_rag_pipeline()

    print("\n=== Ambedkar Q&A System ===")
    print("Ask questions about the speech (type 'quit' to exit).")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() == 'quit':
            print("Goodbye!")
            break

        # Generate answer
        result = qa({"query": question})
        answer = result["result"]
        sources = result["source_documents"]

        print(f"\nAnswer: {answer}")
        print("\nRetrieved chunks (for reference):")
        for i, doc in enumerate(sources, 1):
            print(f"{i}. {doc.page_content[:200]}...")  # Truncate for brevity

if __name__ == "__main__":
    main()