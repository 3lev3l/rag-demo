import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

from langchain_community.embeddings import OllamaEmbeddings
embedding = OllamaEmbeddings(model="nomic-embed-text")

# 1. 加载 PDF、切片、向量库（你之前已经跑通的部分）
pdf_path = r"D:\sx\test.pdf"
loader = PyPDFLoader(pdf_path)
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("chunks 数量：", len(chunks))
if chunks:
    print("第一个片段：", chunks[0].page_content[:100])
db = FAISS.from_documents(chunks, embedding)
retriever = db.as_retriever(search_kwargs={"k": 3})

# 2. 调用本地 Ollama 的 Qwen
llm = Ollama(model="qwen:1.8b")

question = "文档里面的重点是什么？"
res = retriever.invoke(question)
context = "\n".join([doc.page_content for doc in res])

prompt = f"""
你是文档问答助手，只根据下面的上下文回答，不要编造。
上下文：
{context}
问题：
{question}
"""

ans = llm.invoke(prompt)
print("=====召回片段=====")
for i, doc in enumerate(res):
    print(f"【片段{i+1}】\n{doc.page_content}\n")
print("=====模型回答=====")
print(ans)
