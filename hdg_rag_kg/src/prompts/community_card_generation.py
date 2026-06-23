"""Community directory card generation prompt."""


def build_community_card_prompt(
    entities: str,
    relations: str,
    evidence_snippets: str,
) -> str:
    return f"""你是一个层级目录卡片生成器。
请根据给定 community 中的实体、关系和证据摘要，为该 community 生成一个可用于目录导航的 Directory Card。

规则：
1. title 要短，像书籍目录标题。
2. summary 说明这个 community 主要包含什么知识。
3. keywords 用于后续目录检索。
4. useful_for 描述这个 community 适合回答哪些问题。
5. 不要编造不存在的实体和关系。
6. 只输出严格 JSON 对象。

输出格式：
{{
  "title": "...",
  "summary": "...",
  "keywords": ["..."],
  "useful_for": ["..."]
}}

Community 实体：
{entities}

Community 关系：
{relations}

证据摘要：
{evidence_snippets}"""
