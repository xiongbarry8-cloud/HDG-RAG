# HDG-RAG 知识图谱构建模块

层级目录引导的 Graph-RAG（HDG-RAG）项目中的**知识图谱构建 MVP**。从原始文档抽取实体与关系，构建知识图谱、检测社区并生成目录索引卡片，为后续目录导航、Graph-Walk Compression 和 SPARQL-CoT 推理预留数据结构。

## 功能流程

```
Documents → Chunking → Entity Extraction → Relation Extraction
→ Entity Resolution → Evidence Binding → KG Construction
→ Community Detection (multi-level) → Directory Card Generation → Directory Index Graph
```

### 社区发现算法

支持两种社区算法（`configs/default.yaml` → `community.algorithm`）：

| 算法 | 说明 |
|------|------|
| `greedy_modularity` | **Baseline**：单层 L1 划分 + ROOT |
| `recursive_greedy_modularity` | **默认**：递归 Greedy Modularity，最多 `max_depth` 层 |

多层级目录结构示例：

```
COMM_ROOT (level 0)
  ├── COMM_L1_0001 (level 1, coarse)
  │     ├── COMM_L2_0001 (level 2, fine)
  │     └── COMM_L2_0002
  └── COMM_L1_0002
        └── COMM_L3_0001 (level 3, leaf)
```

### 本阶段已实现 / 未实现

**已实现（Stage 1.5）：**
- 递归多层级社区发现
- 全层级 Directory Card 生成（ROOT 规则生成，其余 LLM）
- 改进 Directory Index Graph（parent_child / sibling / cross_community_edge / predicate_overlap 等）

**已实现（Stage 2）：**
- LLM-Guided Hierarchical Directory Navigation
- 输出 `candidate_communities.json` 与 `directory_navigation_trace.json`
- Fallback keyword ranker（LLM 失败或低置信时）

**已实现（Stage 3）：**
- Graph-Walk Compression（候选局部子图 + BFS + 路径打分）
- 输出 `compressed_context.json` 与 `graph_walk_trace.json`

**尚未实现：**
- SPARQL-CoT
- 端到端问答系统

## 安装

```bash
cd hdg_rag_kg
pip install -r requirements.txt
cp .env.example .env
```

## 配置 LLM

### 本地模型（Qwen / vLLM / Ollama）

`.env` 示例：

```env
LOCAL_LLM_BASE_URL=http://localhost:8000/v1
LOCAL_LLM_API_KEY=EMPTY
LOCAL_LLM_MODEL=qwen-7b
```

启动本地 OpenAI 兼容服务后运行：

```bash
python -m src.main --input data/raw --output data/outputs --llm-mode local
```

### 远程 API（OpenAI 等）

```env
API_LLM_BASE_URL=https://api.openai.com/v1
API_LLM_API_KEY=your_api_key
API_LLM_MODEL=gpt-4o-mini
```

```bash
python -m src.main --input data/raw --output data/outputs --llm-mode api
```

## 运行 Demo

### 原始 Demo（baseline 社区算法）

```bash
python examples/build_kg_demo.py --llm-mode local
```

使用 `configs/baseline.yaml`（`greedy_modularity`，兼容原有两文档样例）。

### 多层级社区 Demo

```bash
python examples/build_multilevel_kg_demo.py --llm-mode local
```

使用 `configs/default.yaml`（`recursive_greedy_modularity`），样本文档在 `examples/sample_docs_multilevel/`（10 篇短文本），输出到 `data/outputs/multilevel_demo/`。

旧版两文档样例仍在 `examples/sample_docs/`。

### Stage 2：目录导航 Demo

在已完成 KG 构建的输出目录上运行（需已有 `communities.json`、`directory_cards.json`、`directory_index_graph.json`）：

```bash
python examples/run_directory_navigation_demo.py \
  --output data/outputs/multilevel_demo \
  --question "Inception 的导演出生在哪个城市？" \
  --llm-mode local
```

输出：
- `candidate_communities.json` — 候选知识社区
- `directory_navigation_trace.json` — 完整导航轨迹

### Stage 3：Graph-Walk Compression Demo

在已完成 Stage 2 目录导航的输出目录上运行：

```bash
python examples/run_graph_walk_compression_demo.py \
  --output data/outputs/multilevel_demo \
  --question "Inception 的导演出生在哪个城市？" \
  --llm-mode local
```

输出：
- `compressed_context.json` — 压缩后的推理上下文（triples / entities / evidences）
- `graph_walk_trace.json` — Graph-Walk 轨迹

本阶段不生成最终答案，最终问答将在 Stage 4 SPARQL-CoT 中完成。

## CLI 参数

| 参数 | 说明 |
|------|------|
| `--input` | 输入目录（`.txt` / `.md`） |
| `--output` | 输出目录 |
| `--llm-mode` | `local` 或 `api` |
| `--config` | 配置文件路径（默认 `configs/default.yaml`） |
| `--resume` | `true`/`false`，断点续跑 |

## 输出文件

Pipeline 完成后 `output_dir` 包含：

| 文件 | 说明 |
|------|------|
| `chunks.jsonl` | 文档分块 |
| `entities.raw.jsonl` | 原始实体候选 |
| `relations.raw.jsonl` | 原始关系候选 |
| `entities.jsonl` | 消歧后的规范实体 |
| `relations.jsonl` | 映射 entity_id 后的关系 |
| `evidences.jsonl` | 证据记录 |
| `kg.json` / `kg.graphml` | 知识图谱 |
| `communities.json` | 社区结构 |
| `directory_cards.json` | 目录卡片 |
| `directory_index_graph.json` / `directory_index.graphml` | 目录索引图 |
| `pipeline_report.json` | 运行统计（含 `num_communities_by_level` 等层级统计） |
| `errors.jsonl` | 错误记录 |
| `failed_llm_outputs/` | LLM JSON 解析失败的原始输出 |

## 断点续跑

```bash
python -m src.main --input data/raw --output data/outputs --llm-mode local --resume true
```

每个阶段会保存中间结果；实体/关系抽取按 `chunk_id` 差集续跑；单个 chunk 失败不会中断整个 pipeline。

## 运行测试

```bash
cd hdg_rag_kg
pytest tests/ -v
```

## 项目结构

```
hdg_rag_kg/
├── configs/default.yaml
├── src/
│   ├── llm/          # LLM 抽象接口
│   ├── schema/       # Pydantic 数据模型
│   ├── prompts/      # Prompt 模板
│   ├── pipeline/     # 流水线各阶段
│   ├── storage/      # JSONL / Graph 存储
│   └── utils/
├── examples/
├── tests/
└── data/
```

## 后续扩展

- Leiden / 层次 Leiden 社区检测
- LLM-based 实体消歧
- JSONL / PDF 文档加载
- 外部 Embedding API
