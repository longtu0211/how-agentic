# 【读】文件地图（knowledge.py）：第 4 章检索层 —— 扫描本地 Markdown、切片、BM25 检索、按版本回读、失效证据替换
# 【读】职责：documents（读文件+算版本）→ chunks（滑动窗口切片）→ rank_lexical（BM25 打分）→ search（选排序器）
# 【读】版本校验：每篇 md 的 version 是全文 sha256；read_source 与 refresh_evidence 都靠它判断“资料是否变了”
# 【读】读法：从 terms() 开始（中文怎么切词），然后 documents / chunks / search / read_source 四个函数
"""扫描本地 Markdown，按词项检索；返回可回查的原文位置和版本。"""
import copy
import hashlib
import json
from pathlib import Path
import re
from rank_bm25 import BM25Okapi

from registry import object_schema, TEXT


# 【读】terms()：把文本切成“词项”供 BM25 使用
# 【Py】re.findall 配合 [\u4e00-\u9fff]+ 匹配连续汉字；没有中文分词库，用相邻双字（bigram）近似
# 【坑】单字成段（如“塔”）取不到 bigram，所以下面要单独补一个；否则单字查询永远无命中
def terms(text):
    # 中文采用相邻双字，英文按词切分；查询和材料使用相同规则。
    # 【读】英文/数字按正则切词；连续汉字段逐 2 字切片（“杭州东站”→“杭州”“州东”“东站”）
    result = re.findall(r"[a-z0-9]+", text.lower())
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        result.extend(part[i:i + 2] for i in range(len(part) - 1))
        if len(part) == 1:
            result.append(part)
    return result


# 【读】documents()：扫描目录下所有 *.md，返回 {文件名: {name, text, version}}
# 【Py】Path.glob("*.md") 返回生成器；sorted 保证遍历顺序稳定
# 【坑】is_relative_to(root)：防符号链接 / .. 指到目录外
def documents(directory):
    root = Path(directory).resolve()
    result = {}
    # 【读】每篇文档的版本 = 全文 sha256 十六进制串；资料一改，version 立刻变，后续 read_source 即可发现
    for path in sorted(root.glob("*.md")):
        if not path.resolve().is_relative_to(root):
            continue
        text = path.read_text(encoding="utf-8")
        result[path.name] = {"name": path.name, "text": text,
                             "version": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return result


# 【读】chunks()：把长文档切成固定长度、带重叠的片段
# 【读】size=420、overlap=100：相邻片段重叠 100 字，避免切在句子中间导致信息丢失
def chunks(docs, size=420, overlap=100):
    # 【读】切分循环：起点步长 = size - overlap；最后一片截到文末就 break，避免产生空片
    # 【读】每个片段都带 name/version/start/end，后面 read_source 靠这些字段回读原文与校验版本
    if not 0 <= overlap < size:
        raise ValueError("重叠量须小于片段长度")
    result = []
    for doc in docs.values():
        for start in range(0, len(doc["text"]), size - overlap):
            end = min(start + size, len(doc["text"]))
            result.append({"name": doc["name"], "version": doc["version"],
                           "start": start, "end": end, "text": doc["text"][start:end]})
            if end == len(doc["text"]):
                break
    return result


# 【读】rank_lexical()：用 BM25 给候选片段打分，只保留“和查询有共同词项”的片段
def rank_lexical(candidates, query):
    """由现成 BM25 组件评分，将结果与原来的来源记录对应。"""
    # 【读】语料 = 每个片段用同样的 terms() 切词；查询词项去重成集合
    # 【坑】query_terms 或 corpus 全空时空 BM25 会报错，所以先短路返回 []
    corpus = [terms(item["text"]) for item in candidates]
    query_terms = set(terms(query))
    if not query_terms or not any(corpus):
        return []
    # 【读】rank_bm25 是第三方库 BM25Okapi（按词频 + 逆文档频率打分）；get_scores 返回每个片段的分数
    scores = BM25Okapi(corpus).get_scores(list(query_terms))
    # 【读】只保留命中至少一个查询词项的片段（没有共同词项 = 不相关，不进结果）
    # 【读】分数写进 score 字段；不是概率，只是相对顺序
    # 无共同词项的片段不进入词项候选；分数本身不是相关概率。
    scored = [{**item, "score": float(score)}
              for item, words, score in zip(candidates, corpus, scores)
              if query_terms.intersection(words)]
    # 【读】按分数从高到低排序（负号 = 降序）
    return sorted(scored, key=lambda item: -item["score"])


# 【读】search()：检索总入口 —— 校验参数 → 切块 → 调排序器 → 截取前 limit 条
def search(directory, query, limit=3, size=420, overlap=100, ranker=None):
    # 【读】参数校验：query 非空、1 ≤ limit ≤ 10
    if not query.strip() or not 1 <= limit <= 10:
        raise ValueError("查询不能为空，候选数量为 1 到 10")
    candidates = chunks(documents(directory), size, overlap)
    # 默认只用词项检索；加入其他排序器不改变工具协议。
    # 【读】ranker 是“可替换排序器”钩子：不传时默认 rank_lexical（BM25）；retrieval.py 提供 dense/hybrid/rerank，但工具协议完全相同
    ranking = (ranker or rank_lexical)(candidates, query)
    return ranking[:limit]


# 【读】read_source()：按 文件名 + 版本 + 字符区间 回读原文，返回可核对的片段
# 【读】这是模型“核对引用”的工具：search_knowledge 只给片段，要看上下文必须用它回读
def read_source(directory, name, version, start=0, end=None):
    doc = documents(directory).get(name)
    # 【读】两个前置校验：文件不存在 → source_not_found；版本对不上（资料改过）→ source_changed（要求重新检索）
    if doc is None:
        return {"ok": False, "error": "source_not_found"}
    if doc["version"] != version:
        return {"ok": False, "error": "source_changed", "hint": "资料已更新，请重新检索。"}
    length = len(doc["text"])
    # 【读】默认窗口：不给 end 时读 start 起 2000 字
    # 【坑】type(end) is not int 而不是 isinstance：Python 里 bool 是 int 的子类（True 会被当成 1）
    if end is None:
        end = min(start + 2000, length)
    if (type(start) is not int or type(end) is not int
            or not 0 <= start < end <= length or end - start > 2000):
        return {"ok": False, "error": "invalid_range", "length": length,
                "hint": "按检索命中的字符位置回读，每次最多 2000 字符；end 不包含在范围内。"}
    # 【读】返回：原文切片 + start/end + 全文长度 + partial（是否没读到全文，提醒模型继续回读）
    return {"ok": True, **doc, "text": doc["text"][start:end],
            "start": start, "end": end, "length": length, "partial": start > 0 or end < length}


# 【读】refresh_evidence()：提交新输入前，检查历史里所有检索/回读结果是否还“新鲜”
# 【读】关键：deepcopy 只改本次输入的副本，完整 messages（messages.json）保持原样
def refresh_evidence(messages, directory):
    """在提交新输入前移除已失效的工具证据，完整历史保持原样。"""
    # 【读】先给当前版本文档做快照（name → version）；再扫描 view 里所有 tool_calls 建立 id → 工具名 映射
    view = copy.deepcopy(messages)
    latest = documents(directory)
    calls = {}
    for message in view:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]["name"]
        if message["role"] != "tool":
            continue
        tool = calls.get(message.get("tool_call_id"))
        # 【读】只看 tool 结果里由 检索/回读/归档 产生的消息：其它工具的返回不参与版本校验
        if tool not in {"search_knowledge", "read_source", "read_archive"}:
            continue
        try:
            result = json.loads(message["content"])
            # 【读】解析 tool 的 JSON 结果；read_archive 回读的可能正是以前检索工具的结果，所以再嵌套解析一层 text
            # 【坑】JSON 解析失败/结构不对就跳过（continue），不让一条坏数据中断整个刷新
            # read_archive 可能回读了此前的检索工具结果。
            evidence = json.loads(result["text"]) if tool == "read_archive" else result
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(evidence, dict):
            continue
        # 【读】从结果里取 hits（检索）或单条（read_source）；逐条对比“记录里的 version”和“最新文档版本”
        items = evidence.get("hits", [evidence])
        stale = [item["name"] for item in items if isinstance(item, dict)
                 and "name" in item and "version" in item
                 and latest.get(item["name"], {}).get("version") != item["version"]]
        # 【读】只要有任一条失效（改了或删了），整条 tool 消息换成 source_changed 错误 + 失效文件名，提示模型重新检索
        if stale:
            message["content"] = json.dumps({
                "ok": False, "error": "source_changed", "sources": sorted(set(stale)),
                "hint": "这些资料已更新或删除，请重新检索并回读；旧结果不再作为当前依据。",
            }, ensure_ascii=False)
    return view


# 【读】register_knowledge()：把检索层注册成两个模型可调用的工具
def register_knowledge(registry, directory, size=420, overlap=100, ranker=None):
    def retrieve(query):
        return {"ok": True, "query": query,
                "hits": search(directory, query, size=size, overlap=overlap, ranker=ranker)}

    # 【读】search_knowledge：包装 search()，返回 {ok, query, hits}；limit 用默认 3
    # 【读】schema 里 query 限 200 字；ranker 在注册时钉死（由 retrieval.mode 决定），模型只传 query
    registry.add("search_knowledge", "检索本地资料，返回候选片段、文件名、版本和位置。",
                 object_schema(query={**TEXT, "maxLength": 200}), retrieve)
    # 【读】read_source：在 object_schema(name, version) 基础上加 start/end 两个可选字段
    # 【读】描述写清使用规则：长文围绕命中位置回读、每次最多 2000 字、partial 表示未读完、版本变化要重新检索
    schema = object_schema(name=TEXT, version=TEXT)
    schema["properties"].update(start={"type": "integer", "minimum": 0},
                                end={"type": "integer", "minimum": 1})
    registry.add("read_source", "按文件名、版本和字符位置回读原文。短文可省略位置；长文应围绕命中 start/end 扩展上下文，每次最多 2000 字符。partial 表示尚未读完整篇；版本变化须重新检索。",
                 schema, lambda name, version, start=0, end=None:
                 read_source(directory, name, version, start, end))
