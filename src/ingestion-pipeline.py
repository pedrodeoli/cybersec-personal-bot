import os

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir) 

load_dotenv(os.path.join(base_dir, ".env"))

# List of files to load into the vector store
files_to_load = [
    os.path.join(base_dir, "data", "sqli-text1.txt"),
    os.path.join(base_dir, "data", "sqli-text2.txt"),
]
persistent_directory = os.path.join(base_dir, "db", "chroma_db")

# Checking if the chroma vector store already exists
if not os.path.exists(persistent_directory):
    print("Persistent directory does not exists. Initializing vector store...")
    
    # Initializer the text splitter
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    all_chunks = []

    # Loop through each file
    for file_path in files_to_load:
        if not os.path.exists(file_path):
            print(f"Warning: The file {file_path} does not exist.")
            continue

        print(f"\n-> Processing: {os.path.basename(file_path)}")

        loader = TextLoader(file_path)

        documents = loader.load()
        docs = text_splitter.split_documents(documents)
        all_chunks.extend(docs)

        print(f"Number of chunks: {len(docs)}")

    print("\n--- Summary ---")
    print(f"Total documents processed: {len(files_to_load)}")
    print(f"Total document chunks created: {len(all_chunks)}")

    if not all_chunks:
        raise ValueError("No documents were loaded. Please check the file paths.")

    # Creating embeddings
    print("\n----- Creating embeddings -----")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Creating the vector store
    print("\n----- Creating vector store -----")
    db = Chroma.from_documents(
        all_chunks, embeddings, persist_directory=persistent_directory    
    )


    print(f"\nVector store created at: {persistent_directory}")

else:
    print(f"\nVector store already exists at: {persistent_directory}")






