import os

from langchain_chroma import Chroma 
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.dirname(current_dir)
persistent_directory = os.path.join(base_dir, "db", "chroma_db")

load_dotenv(os.path.join(base_dir, ".env"))

# Initialize the embedding model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load de the existing vector store
db = Chroma(persist_directory=persistent_directory, embedding_function=embeddings)

# Creater the retriever
retriever = db.as_retriever(
    search_type = "similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.3},
)

# Define the prompt template for the RAG chain
prompt_template = """
You are a cybersecurity expert. Answer the question based only on the following context:
{context}

Question: {question}
"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# Initialize the language model
llm = ChatOpenAI(model="gpt-6-luna")

# Format the retrieved documents
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Create RAG chain using LCEL
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    query = input("Make a question: ")

    response = rag_chain.invoke(query)
    relevant_docs = retriever.invoke(query)

    print("\n--- Relevant Documents ---")
    for i, doc in enumerate(relevant_docs, 1):
        print(f"Document {i}:\n{doc.page_content}\n")
        if doc.metadata:
            print(f"Source: {doc.metadata.get('source', 'Unknown')}\n")

    print("\n--- AI-Generated Answer ---")
    print(response)
