# Here we  Import necessary classes from LangChain.
#  Then TextLoader: Loads text content from a file.
# CharacterTextSplitter: Splits large text into smaller, managable chunks.
from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter

# Step 1: Load the text file
# TextLoader reads the entire content of "speech.txt" and wraps it into LangChain Document objects
# Each Document contains page_content (the text) and metadata (e.g., source file path)
loader = TextLoader("speech.txt", encoding="utf-8")  # Explicitly specify UTF-8 to avoid encoding issues
docs = loader.load()  # Returns a list of Document objects (usually just one for a single file)

# Step 2: Initialize the text splitter
# chunk_size=500: Each chunk will be approximately 500 characters long
# chunk_overlap=50: Overlap of 50 characters between consecutive chunks to preserve context
# This is crucial for RAG (Retrieval-Augmented Generation) to avoid cutting sentences awkwardly
splitter = CharacterTextSplitter(
    chunk_size=500,     # Target size of each chunk
    chunk_overlap=50,   # Overlap to maintain context across chunks
    separator="\n",     # Split on newlines (default behavior, can be customized)
    length_function=len # Use Python's built-in len() to measure text length
)

# Step 3: Split the loaded documents into smaller chunks
# split_documents returns a list of smaller Document objects
chunks = splitter.split_documents(docs)

# Step 4: Output results
print(f"Number of chunks created: {len(chunks)}")  # Show how many pieces the text was split into
print("-" * 50)

# Step 5: Print each chunk for inspection
# Useful for debugging and verifying that splitting worked as expected
for i, chunk in enumerate(chunks, start=1):
    print(f"Chunk {i}:")
    print(chunk.page_content)
    print(f"(Length: {len(chunk.page_content)} characters)")
    print("-" * 50)