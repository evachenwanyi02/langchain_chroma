import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
# 我們改用簡單的組合，不再依賴那個找不到的 RetrievalQA
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 設定
FILE_NAME = "data.txt"
DB_DIR = "./my_db"

def run():
    if not os.path.exists(FILE_NAME):
        print(f"找不到 {FILE_NAME}！請先建立並寫入文字。")
        return

    # 1. 讀取與切分
    loader = TextLoader(FILE_NAME, encoding="utf-8")
    docs = loader.load()
    splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    chunks = splitter.split_documents(docs)

    # 2. 向量化 (Embedding)
    print("正在處理向量資料（第一次運行需下載模型）...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 3. 存入資料庫
    vectordb = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
    retriever = vectordb.as_retriever()

    # 4. 呼叫本地 Llama3
    print("正在詢問 AI...")
    llm = OllamaLLM(model="llama3")

    # 5. 建立 RAG 流程 (這就是現代版的 RetrievalQA)
    template = """請根據以下提供的資料回答問題。如果你不知道答案，就說你不知道。
    資料：{context}
    問題：{question}
    回答："""
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 這一串就是「鏈 (Chain)」
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 6. 提問
    question = "這份文件的重點是什麼？"
    print(f"\n提問: {question}")
    
    try:
        res = rag_chain.invoke(question)
        print("\n--- AI 回答 ---")
        print(res)
    except Exception as e:
        print(f"執行時出錯：{e}")

if __name__ == "__main__":
    print("--- 環境準備就緒，啟動程式 ---")
    run()