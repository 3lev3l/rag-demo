# 本地 RAG 文档问答系统
基于 Python + LangChain + FAISS + Ollama，实现离线知识库问答。
全程不调用云端 API，数据本地保存。

## 功能
1. 加载 PDF 文档，自动拆分文本
2. 向量化存入 FAISS 向量库
3. 根据问题召回相关片段
4. 调用本地大模型生成回答

## 环境依赖
Python 3.10+
Ollama 提前装好，并拉取对应模型（如 qwen）

## 运行步骤
1. 安装依赖
pip install -r requirements.txt
2. 把需要问答的 PDF 放到项目目录
3. 运行
python main.py
