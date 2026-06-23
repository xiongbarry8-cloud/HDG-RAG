"""Relation extraction prompt."""


def build_relation_extraction_prompt(chunk_text: str, entity_list: list[str]) -> str:
    entities_str = "\n".join(f"- {e}" for e in entity_list)
    return f"""你是一个知识图谱关系抽取器。
请根据给定文本和实体列表，抽取实体之间有明确证据支持的语义关系。

规则：
1. subject 和 object 必须来自实体列表。
2. predicate 使用简洁英文关系名，例如 directedBy、bornIn、methodUses、evaluatedOn、partOf、improves、reduces。
3. 每条关系必须有 evidence。
4. 不要抽取没有证据支持的关系。
5. 不要输出解释文字，只输出严格 JSON 数组。

输出格式：
[
  {{
    "subject": "...",
    "predicate": "...",
    "object": "...",
    "description": "...",
    "evidence": "...",
    "confidence": 0.0
  }}
]

实体列表：
{entities_str}

文本：
{chunk_text}"""
