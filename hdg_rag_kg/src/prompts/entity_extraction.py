"""Entity extraction prompt."""


def build_entity_extraction_prompt(chunk_text: str) -> str:
    return f"""你是一个知识图谱实体抽取器。
请从给定文本中抽取关键实体。
实体可以包括人物、组织、地点、事件、论文、方法、模型、数据集、指标、任务、概念、系统、工具、算法和领域实体。

规则：
1. 只抽取文本中明确出现或明确表达的实体。
2. 不要臆造文本中不存在的实体。
3. description 必须简短。
4. evidence 必须来自原文。
5. 输出必须是严格 JSON 数组，不要输出解释文字。

输出格式：
[
  {{
    "name": "...",
    "type": "...",
    "description": "...",
    "aliases": ["..."],
    "evidence": "...",
    "confidence": 0.0
  }}
]

文本：
{chunk_text}"""
