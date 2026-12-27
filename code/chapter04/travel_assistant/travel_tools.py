# 【读】文件地图（travel_tools.py）：两个最朴素的工具实现 —— read_document（读本地旅行资料）与 search_web（Tavily 搜网页）
# 【读】read_document 重点：解析后的路径必须仍在 documents/ 目录内，防 ../ 目录穿越；只读 UTF-8
# 【读】search_web 只返回标题/链接/摘要（截断 1500 字符），不把整页网页塞进上下文
"""第一章的读取和搜索函数。"""
from pathlib import Path

# 【读】以本文件所在目录为基准定位 documents/
ROOT = Path(__file__).resolve().parent

# 【读】参数校验 → 解析相对路径 → 防越界 → 读文件，返回 {ok, name, text}
def read_document(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name 必须是非空的相对文件路径")
    relative = Path(name)
    base = (ROOT / "documents").resolve()
    # 【读】防目录穿越：先 resolve() 再判断 is_relative_to(base)（≈ Java Path.normalize() 后 startsWith）；绝对路径/盘符也拒绝
    path = (base / relative).resolve()
    if relative.is_absolute() or relative.drive or not path.is_relative_to(base):
        raise ValueError("只允许读取资料目录内的文件")
    if not path.is_file():
        raise ValueError("文件不存在或路径不是文件")
    return {
        "ok": True,
        "name": path.relative_to(base).as_posix(),
        "text": path.read_text(encoding="utf-8"),
    }

# 【读】校验 query：1 到 200 字符；调 Tavily 只要 basic 结果、最多 3 条、不要 answer 和 raw_content
def search_web(client, query):
    if not isinstance(query, str) or not query.strip() or len(query) > 200:
        raise ValueError("query 必须为 1 到 200 个字符的非空文本")
    response = client.search(
        query=query, search_depth="basic", max_results=3,
        include_answer=False, include_raw_content=False, timeout=30,
    )
    return {
        "ok": True,
        "query": query,
        "results": [
            # 【Py】列表推导式 + 切片：[:1500] 把摘要截到 1500 字符（切片不会越界报错）
            {"title": item["title"], "url": item["url"], "content": item["content"][:1500]}
            for item in response["results"]
        ],
    }
