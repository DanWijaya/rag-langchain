import os
from langchain_community.document_loaders import GitLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import RetrievalQA

# 1. Configuration
GITHUB_URL = "https://github.com/langchain-ai/langchain"
REPO_PATH = "./repo"
DB_PATH = "./chroma_db"
# Focus on core logic to speed up indexing
TARGET_EXTENSIONS = [".py", ".md"]

def setup_rag_pipeline():
    print("--- Load Github Repository ---")
    if not os.path.exists(REPO_PATH):
        loader = GitLoader(repo_path=REPO_PATH,clone_url = GITHUB_URL, branch="master")
    else:
        loader = GitLoader(repo_path=REPO_PATH, branch="master")
    
    all_docs = loader.load()
    docs = [d for d in all_docs if any(d.metadata["file_path"].endswith(ext) for ext in TARGET_EXTENSIONS)]
    print(f"Loaded {len(docs)} relevant files.")

    print("--- Splitting Documents ---")
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=1500,
        chunk_overlap=150
    )

    texts = splitter.split_documents(docs)

    print("--- Creating Vector databases ---")
    embeddings = OpenAIEmbeddings(model = "text-embedding-3-small")

    vectorstore = Chroma.from_documents(
        documents = texts, 
        embedding = embeddings,
        persist_directory = DB_PATH
    )

    # 5 Building the Retrieval Chain
    llm = ChatOpenAI(model="gpt-4-turbo", temperature = 0)
    qa_chain = RetrievalQA.from_chain_type(
        llm = llm,
        chain_type = "stuff",
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    )

    return qa_chain


if __name__ == "__main__":
    chain = setup_rag_pipeline()

    print("\n--- RAG Ready! ---")
    while True:
        user_query = input("\nAsk a question about the LangChain codebase (or type 'exit'): ")
        if user_query.lower() == 'exit':
            break
        
        response = chain.invoke(user_query)
        print(f"\nAnswer:\n{response['result']}")