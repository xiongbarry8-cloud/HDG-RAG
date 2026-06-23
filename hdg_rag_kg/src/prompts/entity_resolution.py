"""Entity resolution prompt (reserved for LLM-based resolution)."""


def build_entity_resolution_prompt(entity_pairs: list[tuple[str, str]]) -> str:
    pairs_str = "\n".join(f"- {a} | {b}" for a, b in entity_pairs)
    return f"""你是一个实体消歧与合并助手。
请判断以下实体对是否指向同一实体，输出 JSON 数组。

输出格式：
[
  {{"entity_a": "...", "entity_b": "...", "same": true, "reason": "..."}}
]

实体对：
{pairs_str}"""
