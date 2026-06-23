# HDG-RAG
Hierarchical Directory-Guided Graph-RAG，先将知识图谱组织成多层级目录结构，让 LLM 或检索模块像人类查目录一样逐层定位相关知识区域，再在局部子图中执行 Graph-Walk Compression，最后使用 SPARQL Chain-of-Thought Prompting 完成多跳推理。
