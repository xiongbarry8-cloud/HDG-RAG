# HDG-RAG

Hierarchical Directory-Guided Graph-RAG：先将知识图谱组织成多层级目录结构，让 LLM 或检索模块像人类查目录一样逐层定位相关知识区域，再在局部子图中执行 Graph-Walk Compression，最后使用 SPARQL Chain-of-Thought Prompting 完成多跳推理。

本仓库包含 HDG-RAG 知识图谱构建与检索流水线的实现，核心代码位于 [`hdg_rag_kg/`](hdg_rag_kg/)。

## 已实现阶段

| 阶段 | 说明 |
|------|------|
| Stage 1 | KG Construction MVP |
| Stage 1.5 | Recursive Community Detection + Multi-level Directory Cards |
| Stage 2 | LLM-Guided Hierarchical Directory Navigation |
| Stage 3 | Graph-Walk Compression |

## 快速开始

```bash
cd hdg_rag_kg
pip install -r requirements.txt
cp .env.example .env
# 配置 LOCAL_LLM_* 或 API_LLM_* 后运行 demo
python examples/build_kg_demo.py --llm-mode local
```

端到端 smoke test（Stage 1 → Stage 3）：

```bash
cd hdg_rag_kg
python examples/run_stage1_to_stage3_smoke_test.py --llm-mode local
```

详细文档见 [hdg_rag_kg/README.md](hdg_rag_kg/README.md)。

## 目录结构

```text
HDG-RAG/
├── hdg_rag_kg/          # 主 Python 包（pipeline / navigation / compression）
├── scripts/             # 环境与 vLLM 启动脚本
└── README.md
```

## 测试报告

Stage 1–3 验收报告：`hdg_rag_kg/data/outputs/test_report_stage1_to_stage3.md`
