# HDG-RAG Stage 1–3 Test Report

## 1. Environment

- Python version: 3.10.20 (conda env `hdg-rag`)
- OS: Linux
- LLM mode: `local` (OpenAI-compatible vLLM at `http://127.0.0.1:8000/v1`, HTTP 200)
- LLM model: configured via `LOCAL_LLM_MODEL` in `.env` / `configs/default.yaml`
- Test time: 2026-06-23

## 2. Unit Tests

- Command: `pytest tests/ -v`
- Total: 49
- Passed: 49
- Failed: 0

All unit tests passed before and after the GraphML fix.

### Fix applied during testing

| Issue | Severity | Fix |
|-------|----------|-----|
| `build_kg_demo.py` crashed at Stage 10 with `NetworkXError: GraphML writer does not support NoneType` when `parent=None` on directory index nodes | Medium | Updated `src/storage/graph_store.py` `_serialize_attrs()` to convert `None` and other non-primitive values to GraphML-safe strings |

## 3. Stage 1 Baseline Demo

- Command: `python examples/build_kg_demo.py --llm-mode local --resume`
- Output dir: `data/outputs/demo/`
- Documents: 2
- Chunks: 2
- Entities: 10
- Relations: 7
- Communities: 3 (level 0: 1, level 1: 2)
- Directory cards: 3
- Errors: 0

### Output files

All required files present:

- `chunks.jsonl`, `entities.raw.jsonl`, `relations.raw.jsonl`
- `entities.jsonl`, `relations.jsonl`, `evidences.jsonl`
- `kg.json`, `kg.graphml`
- `communities.json`, `directory_cards.json`
- `directory_index_graph.json`, `directory_index.graphml`
- `pipeline_report.json`

### Entity / relation check

- Inception: yes
- Christopher Nolan: yes
- London: yes
- `directedBy`: yes
- `bornIn`: yes
- Root directory card: yes

**Result: PASS**

## 4. Stage 1.5 Multilevel Demo

- Command: `python examples/build_multilevel_kg_demo.py --llm-mode local`
- Output dir: `data/outputs/multilevel_demo/`
- Documents: 11
- Chunks: 11
- Entities: 43
- Relations: 26
- Communities by level: `{0: 1, 1: 3}`
- Max depth: 1
- Leaf communities: 3
- Directory cards: 4 (all communities covered, including `COMM_ROOT`)
- Algorithm: `recursive_greedy_modularity`
- Errors: 0

### Directory index edge types

| Edge type | Count |
|-----------|-------|
| `parent_child` | 3 |
| `sibling` | 6 |
| `cross_community_edge` | 6 |
| `predicate_overlap` | 1 |

- `predicate_overlap` is used (not legacy edge_id overlap)
- `keyword_overlap` / `semantic_neighbor`: not present in this run; sample graph is small and embedding-based neighbor edges did not meet thresholds

### Level 2 observation

With 11 sample documents and `min_community_size=5`, recursive splitting produced only level 0 + level 1. No level 2 communities in this run. This is a **data / config limitation**, not a pipeline crash.

**Result: PASS** (multilevel structure valid; level 2 not reached on current sample)

## 5. Stage 2 Directory Navigation

- Command:
  ```bash
  python examples/run_directory_navigation_demo.py \
    --output data/outputs/multilevel_demo \
    --question "Inception 的导演出生在哪个城市？" \
    --llm-mode local
  ```
- Question: Inception 的导演出生在哪个城市？
- Steps: 1
- Start community: `COMM_ROOT`
- Candidate communities: `COMM_L1_0001` (黑暗骑士与电影配乐, score=0.90)
- Fallback used: no

### Trace validation

- `steps` non-empty: yes
- Each step has `current_frontier`, `available_candidates`, `llm_selected`, `fallback_used`, `next_frontier`: yes
- `next_frontier` uses selected community IDs (not direct children jump): yes
- Illegal `community_id` filtering: covered by unit tests (`test_invalid_community_id_filtered_with_fallback`)

### Observations

- Navigation stopped after 1 step because selected `COMM_L1_0001` is a leaf (`is_leaf=true`, `stop_when_leaf=true`)
- Only one candidate community selected; film/director knowledge is concentrated in `COMM_L1_0001`
- Did not separately select a biography/birthplace community, but selected community still contains director + birthplace entities

**Result: PASS**

## 6. Stage 3 Graph-Walk Compression

- Command:
  ```bash
  python examples/run_graph_walk_compression_demo.py \
    --output data/outputs/multilevel_demo \
    --question "Inception 的导演出生在哪个城市？" \
    --llm-mode local
  ```
- Query plan:
  - `seed_entity_mentions`: Inception
  - `required_relations`: directedBy, bornIn
  - `target_type`: Location
  - `expected_hops`: 2
  - `question_type`: single-hop (LLM output; rule fallback would use bridge)
- Seed entities: `E_000029 Inception` (exact, score=1.0)
- Candidate subgraph: 43 entities, 26 relations
- BFS: max_depth=3, max_fanout=10, num_paths_found=23
- Top path score: 0.48
- Selected paths: non-empty
- Evidence chunks: 9
- `estimated_tokens`: 281 / `token_budget`: 4000
- Fallback used: false
- Errors: []

### Top paths

1. **score=0.48** — `Inception -- directedBy --> Christopher Nolan | Christopher Nolan -- bornIn --> London` (selected)
2. score=0.40 — same 2-hop path extended with `London -- capitalOf --> England`
3. score=0.29 — director / Dark Knight distractor
4. score=0.15 — `Inception -- stars --> Leonardo DiCaprio | ...` (actor distractor, much lower)

### Selected reasoning triples (core)

- Inception -- directedBy --> Christopher Nolan
- Christopher Nolan -- bornIn --> London

Additional related triples (Zimmer, Dark Knight, UCL) were also included from other high-scoring paths under current `top_k_paths` / assembly policy.

**Result: PASS**

## 7. Key Path Check

- Expected path:
  - Inception -- directedBy --> Christopher Nolan
  - Christopher Nolan -- bornIn --> London
- Found: **yes**
- Top path score: **0.48**
- Distractor paths:
  - Actor path (`Inception -- stars --> Leonardo DiCaprio ...`) score ≤ 0.15
  - No `Leonardo DiCaprio -- bornIn --> Los Angeles` in current multilevel KG (relation not extracted)
- Result: **PASS** — director birthplace path ranks first

## 8. End-to-End Smoke Test

- Script: `examples/run_stage1_to_stage3_smoke_test.py` (new)
- Command:
  ```bash
  python examples/run_stage1_to_stage3_smoke_test.py \
    --llm-mode local \
    --output data/outputs/stage1_to_stage3_smoke
  ```
- Result: **SMOKE TEST PASSED**
- Output: `data/outputs/stage1_to_stage3_smoke/`

Summary from smoke run:

- Documents: 11
- Entities: 43
- Relations: 24
- Communities by level: `{0: 1, 1: 2}`
- Selected candidate: `COMM_L1_0001`
- Top graph-walk path: `Inception -- directedBy --> Christopher Nolan | Christopher Nolan -- bornIn --> London`
- Evidence chunks: 9

## 9. Issues Found

### Issue 1: GraphML export fails on `None` node attributes

- Severity: Medium
- Status: **Fixed** in `src/storage/graph_store.py`
- Suggested fix: applied — coerce `None` to `""` before GraphML write

### Issue 2: Multilevel demo does not reach level 2 on 11-document sample

- Severity: Low (design / config)
- Cause: `min_community_size=5`, graph size/structure limits recursive splits
- Suggested fix: lower `min_community_size` or use larger corpus if deeper hierarchy is required; no code change needed for MVP

### Issue 3: Directory navigation stops after one step for leaf L1 communities

- Severity: Low (expected behavior)
- Cause: `stop_when_leaf=true` and all L1 communities are leaves when `max_community_depth=1`
- Suggested fix: document behavior; optional future tuning of `allow_intermediate_candidates` / depth config

### Issue 4: Compressed context includes extra triples beyond the 2-hop answer path

- Severity: Low (design)
- Cause: `top_k_paths` and path assembly collect multiple selected/high-score paths
- Suggested fix: Stage 4 may add stricter path filtering; optional `max_reasoning_triples` config

### Issue 5: `run_stage1_to_stage3_smoke_test.py` initially missing `sys.path` insert

- Severity: Low
- Status: **Fixed** during testing

## 10. Conclusion

**PASS**

- All 49 unit tests pass
- Stage 1 baseline demo runs successfully
- Stage 1.5 multilevel demo runs successfully
- Stage 2 navigation demo runs successfully
- Stage 3 graph-walk demo runs successfully
- End-to-end smoke test passes
- Expected Inception director birthplace path found and ranked highest
- One production bug fixed (GraphML `None` serialization)
- No architecture changes; Stage 4 not implemented
