# 【读】文件地图（experience.py）：第 4 章实验主程序 —— 用同一个助手跑 RAG / 记忆场景，并生成可展开的 evidence 页面
# 【读】两个模式：rag（实验 4-2：有依据的回答）、memory（实验 4-3：对话记忆）；输入来自 questions.json / dialogue.json 或交互输入
# 【读】输出：每轮一个目录（messages.json / answer.md / requests.jsonl）+ experience.html 证据页 + transcript.json
# 【读】读法：先看 evidence()（怎么统计实际工具证据），再看 page() 的页面结构，最后看 main() 的轮次循环
"""用同一旅行助手体验长文检索与对话记忆，并生成可回看的证据页面。"""
import argparse
import asyncio
import copy
from datetime import datetime
import html
import json
import os
from pathlib import Path
import shutil
import tomllib
import uuid

from dotenv import load_dotenv
from markdown_it import MarkdownIt
from context import Archive, ContextBuilder, TaskState
from harness import run_agent
from knowledge import documents, chunks
from memory import current
from memory_review import MemoryReview, LABELS
from model_client import ChatCompletionsClient

ROOT = Path(__file__).resolve().parent
GUIDE = ROOT / "cases/long_guide"


# 【读】save()：写 JSON 文件的小工具（ensure_ascii=False 保留中文）
def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


# 【读】evidence()：从本轮 messages.json 里只统计“实际发生的工具结果”（检索命中 / 回读原文）
# 【读】只看最后一条 user 消息之后的记录 = 只统计本轮取证，不把上一轮的证据算进来
def evidence(path):
    """只统计实际工具结果，不把离线参考答案算进模型取得的证据。"""
    messages = json.loads((path / "messages.json").read_text(encoding="utf-8"))
    last_user = max(i for i, message in enumerate(messages) if message["role"] == "user")
    messages = messages[last_user:]
    # 【读】建立 tool_call_id → 工具名 的映射（tool 消息本身只有 tool_call_id，要看是哪次调用得回查 assistant）
    calls = {call["id"]: call["function"]["name"] for message in messages
             for call in message.get("tool_calls") or []}
    result = []
    # 【读】遍历 tool 结果：search_knowledge → 摊平成“检索命中”条目（含 name/version/start/end/text）；read_source 且成功 → “回读原文”
    # 【坑】data.get("ok") 判断回读成功；失败结果不计入证据
    for message in messages:
        if message["role"] != "tool":
            continue
        name = calls.get(message["tool_call_id"])
        data = json.loads(message["content"])
        if name == "search_knowledge":
            result.extend({"action": "检索命中", **hit} for hit in data.get("hits", []))
        elif name == "read_source" and data.get("ok"):
            result.append({"action": "回读原文", **data})
    return result


# 【读】page()：把 records 渲染成 experience.html（每轮回答、证据折叠块、记忆变化表、对比卡片）
def page(output, records, mode, corpus):
    escape = lambda value: html.escape(str(value))
    # 【读】MarkdownIt 把模型回答里的 Markdown 渲染成 HTML（html=False 禁用原始 HTML，防注入）；escape 用于普通文本
    markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
    panels = []
    # 【读】逐条记录生成一个 <section>；每条「回读原文」的 evidence 做成 <details> 折叠块，点开看原文
    # 【读】glance 统计“本轮回读 N 段原文，累计 X 字符”（只看回读，不含检索片段）
    for record in records:
        sections = []
        glance = ""
        reads = [item for item in record.get("evidence", []) if item["action"] == "回读原文"]
        if reads:
            read_chars = sum(len(item["text"]) for item in reads)
            glance = f"<p class='measure'>本轮回读 {len(reads)} 段原文，累计 {read_chars:,} 字符（含重复，不含检索片段）。</p>"
        for item in record.get("evidence", []):
            label = f"{item['action']} · {item['name']} · [{item.get('start', 0)}, {item.get('end', '')})"
            sections.append(f"<details><summary>{escape(label)}</summary><pre>{escape(item['text'])}</pre></details>")
        # 【读】memory 模式额外画“本轮记忆变化”表：每个字段一行，保存前 → 保存后
        if mode == "memory":
            def value(item):
                if item is None:
                    return "尚未保存"
                content = item["value"]
                return "已撤回" if content is None else "、".join(content) if isinstance(content, list) else str(content)
            before, after = record.get("before", {}), record.get("after", record.get("before", {}))
            rows = []
            for field in sorted(before.keys() | after.keys()):
                rows.append(f"<tr><th>{escape(LABELS.get(field, field))}</th><td>{escape(value(before.get(field)))}</td><td>→</td><td>{escape(value(after.get(field)))}</td></tr>")
            glance += ("<div class='changes'><b>本轮记忆变化</b><table><thead><tr><th>偏好</th><th>保存前</th><th></th><th>保存后</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>") if rows else "<p class='measure'>当前范围尚无已保存的偏好。</p>"
            # 【读】把记忆四个阶段（before / candidates / accepted / after）做成折叠块留档
            for key, title in [("before", "本轮之前的记忆"), ("candidates", "模型提取的候选与原话"),
                               ("accepted", "用户确认的写入"), ("after", "本轮之后的记忆")]:
                sections.append(f"<details><summary>{title}</summary><pre>{escape(json.dumps(record.get(key), ensure_ascii=False, indent=2))}</pre></details>")
        # 【读】组装一条记录的面板：id / 是否新会话 / 问题 / 统计 / 回答正文 / 证据折叠块
        answer_label = "助手回复（随后由用户确认保存）" if record.get("accepted") else "助手回复"
        panels.append(f"<section><small>{escape(record['id'])} · {'新会话' if record.get('new_session') else '当前会话'}</small>"
                      f"<h2>{escape(record['question'])}</h2>{glance}<small>{answer_label}</small><div class='answer'>{markdown.render(record.get('answer', record.get('error', '')))}</div>"
                      + "".join(sections) + "</section>")
    comparison = ""
    # 【读】memory 模式对比区：找“同一个问题在前后两次新会话里都问过”的记录，把两段回答并排展示
    # 【读】左卡是较早一次会话（当时兴趣列表），右卡是最后一次 —— 观察记忆改变后回答如何变化
    if mode == "memory":
        # 只对照实际重复提出的问题；不根据预期结果生成推荐摘要。
        pairs = {}
        for record in records:
            if record.get("new_session") and record.get("answer") and not record.get("error"):
                pairs.setdefault(record["question"], []).append(record)
        pair = next((items for items in pairs.values() if len(items) >= 2), [])
        if pair:
            cards = []
            for record in (pair[0], pair[-1]):
                interest = record.get("before", {}).get("travel_interests", {}).get("value") or []
                cards.append(f"<article><h2>兴趣：{escape('、'.join(interest) or '未保存')}</h2><small>实际回答，可滚动阅读</small>"
                             f"<div class='answer compared'>{markdown.render(record['answer'])}</div></article>")
            comparison = f"<h2>同一个问题，要求改变以后</h2><p>{escape(pair[0]['question'])}</p><div class='comparison'>{''.join(cards)}</div>"
    # 【读】有对比区就把完整记录折进 <details>；否则直接显示全部
    body = ''.join(panels)
    if comparison:
        body = comparison + f"<details><summary>查看完整对话与依据（{len(records)} 轮）</summary>{body}</details>"
    # 【读】两套标题（rag / memory）；CSP 只允许内联样式、禁外链资源；正文写明资料字符数与许可
    title = "让回答有据可查" if mode == "rag" else "记忆怎样影响下一次建议"
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title}</title><style>
body{{margin:0;background:#f4f5ef;color:#203d35;font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.75}}
main{{max-width:1000px;margin:auto;padding:38px 24px}}h1{{font-size:32px}}h2{{font-size:21px;font-weight:600}}small{{color:#658076}}
section{{padding:28px;margin:24px 0;background:white;border:1px solid #dce4dc;border-radius:16px}}
.answer{{padding:18px;background:#f3f7f2;border-radius:10px;color:#263a33;overflow-wrap:anywhere;overflow-x:auto}}
.answer table{{border-collapse:collapse;font-size:14px}}.answer td,.answer th{{padding:8px;border:1px solid #dce4dc}}.answer img{{max-width:100%}}
.comparison{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}}.compared{{max-height:480px;overflow:auto}}@media(max-width:650px){{.comparison{{grid-template-columns:1fr}}}}
.measure{{color:#587164;font-size:14px}}.changes{{padding:14px 18px;margin:16px 0;border:1px solid #dce4dc;border-radius:10px;overflow-x:auto}}.changes table{{width:100%;text-align:left;font-size:14px}}.changes th,.changes td{{padding:8px}}
details{{border-top:1px solid #e5ebe4;margin-top:16px;padding-top:12px}}summary{{cursor:pointer;color:#315f50}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 ui-monospace,monospace}}a{{color:#315f50}}
</style><main><small>第 4 章 · 旅行助手</small><h1>{title}</h1>
<p>本次资料共 {corpus:,} 字符。以下是实际模型回答与工具结果，回答是否正确仍需结合原文核对。</p>
<p><a href="transcript.json">查看完整对照数据</a> · <a href="sources.json">资料来源与许可</a></p>
{body}<footer><p>指南原文及其整理内容来自维基导游杭州、苏州条目贡献者，按 <a href="https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans">CC BY-SA 4.0</a> 提供；固定版本和贡献历史见来源清单。该快照不代表实时运营信息。</p></footer></main></html>"""
    # 【读】写出 experience.html 与 transcript.json（完整记录，供对照）
    (output / "experience.html").write_text(text, encoding="utf-8")
    save(output / "transcript.json", records)


# 【读】main()：解析参数 → 校验 .env 与输出目录 → 复制资料快照 → 组装 config → 按模式准备步骤列表 → 跑轮次循环并刷新页面
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # 【读】参数：mode 必填 rag/memory；--question 选 RAG 题目；--task 自定义问题；--replay 用公开示例对话；--once 只跑一轮；--retrieval 选排序器
    parser.add_argument("mode", choices=["rag", "memory"])
    parser.add_argument("--question", default="east_station", help="RAG 题目 ID，all 表示三题")
    parser.add_argument("--task", help="替换示例问题；记忆模式可配合 --once 在新进程中回忆")
    parser.add_argument("--replay", action="store_true", help="使用已公开的示例用户对话和确认选择；模型回复实时生成")
    parser.add_argument("--once", action="store_true", help="完成一轮，不自动确认记忆")
    parser.add_argument("--memory-path", type=Path)
    parser.add_argument("--user", default="reader")
    parser.add_argument("--trip", default="hangzhou")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retrieval", choices=["lexical", "dense", "hybrid", "rerank"], default="lexical")
    parser.add_argument("--embedding-path")
    parser.add_argument("--reranker-path")
    args = parser.parse_args()
    # 【读】--replay 只能用于 memory 模式，且不与 --task / --once 组合
    if args.replay and (args.mode != "memory" or args.task or args.once):
        parser.error("--replay 用于完整记忆示例，不与 --task、--once 组合")
    load_dotenv(ROOT / ".env", override=False)
    # 【读】检查 .env 的模型配置；缺则 parser.error 报错退出
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    if any(not os.getenv(key) for key in required):
        parser.error("请先配置助手 .env 中的 BOOK_BASE_URL、BOOK_API_KEY、BOOK_MODEL")
    # 【读】输出目录（默认 runs/<mode>-时间戳-随机码）；把资料目录复制进本次 output，防止资料更新影响复现
    output = (args.output or ROOT / "runs" / (args.mode + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(GUIDE / "knowledge", output / "knowledge")
    shutil.copy2(GUIDE / "sources.json", output / "sources.json")
    # 【读】读 config.toml 并覆盖：knowledge_dir 指向本次复制的资料，memory_path 指向本次隔离的记忆库，scope 绑定 user/trip
    # 【读】plugins 固定：knowledge 必开，memory 仅 memory 模式开；不开 mcp/skill/discovery
    config = tomllib.loads((ROOT / "config.toml").read_text(encoding="utf-8"))
    config.update(knowledge_dir=output / "knowledge", memory_path=(args.memory_path or output / "preferences.sqlite").resolve())
    config["scope"] = {"user_id": args.user, "task_id": args.trip}
    config["plugins"] = {"mcp": False, "skill": False, "discovery": False, "knowledge": True, "memory": args.mode == "memory"}
    config["retrieval"].update(mode=args.retrieval, size=420, overlap=100)
    # 【读】retrieval 参数传入 config；打印资料数与片段数，便于核对切分
    # 沿用配置中的预算：本轮多次回读与服务返回的推理字段也计入输入。
    for key in ("embedding_path", "reranker_path"):
        if getattr(args, key):
            config["retrieval"][key] = getattr(args, key)
    corpus = documents(config["knowledge_dir"])
    characters = sum(len(doc["text"]) for doc in corpus.values())
    print(f"资料：{len(corpus)} 篇，共 {characters:,} 字符，切为 {len(chunks(corpus, 420, 100))} 个片段。")
    print("证据页面：", output / "experience.html")
    print("记忆数据库：", config["memory_path"])
    # 【读】模型客户端（OpenAI 兼容 /chat/completions）
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    # 【读】rag 模式：从 questions.json 取题目（按 --question 过滤），每题一个独立新会话（new_session=True）
    if args.mode == "rag":
        questions = json.loads((GUIDE / "questions.json").read_text(encoding="utf-8"))
        steps = [{"id": q["id"], "message": q["question"], "new_session": True}
                 for q in questions if args.question in ("all", q["id"])]
        if args.task:
            steps = [{"id": "own_question", "message": args.task, "new_session": True}]
        if not steps:
            parser.error("未知题目 ID")
    # 【读】--replay：从 dialogue.json 读预置的用户消息与确认选择（示例对话可复现）
    elif args.replay:
        steps = json.loads((ROOT / "cases/preference_chat/dialogue.json").read_text(encoding="utf-8"))
        print("示例用户消息与确认选择来自 dialogue.json；所有模型提取和回答实时调用 API。")
    else:
        # 【读】memory 交互模式：steps 留空，下面用 input() 逐条读入
        steps = []
        print("用自然语言聊天；/new 清空对话，/memory 查看偏好，/quit 退出。")
    # 【读】records 累积每轮记录；messages 是跨轮历史（跨步骤按 new_session 决定是否清空）
    records, messages = [], []
    builder = ContextBuilder(TaskState(), Archive(output / "archive"), **config["context"])
    number = 0
    # 【读】轮次循环：前两种模式按 steps 顺序取一条；交互模式读一行（/new 清历史、/memory 查偏好、/quit 退出）
    while True:
        if args.mode == "rag" or args.replay:
            if number >= len(steps):
                break
            step = steps[number]
        else:
            try:
                user = args.task if number == 0 and args.task else input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if user == "/quit":
                break
            if user == "/new":
                messages.clear()
                builder.state.values.clear()
                print("已清空对话，保留已确认记忆。")
                continue
            if user == "/memory":
                print(json.dumps(current(config["memory_path"], **config["scope"], include_retracted=True), ensure_ascii=False, indent=2))
                continue
            if not user:
                continue
            step = {"message": user}
        number += 1
        # 【读】new_session=True 的步骤：清空 messages 和当前 TaskState（模拟“新会话”），但已保存记忆仍在新 SQLite 里
        if step.get("new_session"):
            messages.clear()
            builder.state.values.clear()
        # 【读】record 记录本轮 id、问题、是否新会话；每轮单独建目录存放本轮的 messages / answer / 请求日志
        record = {"id": step.get("id", f"turn-{number:02}"), "question": step["message"],
                  "new_session": not messages}
        path = output / record["id"]
        path.mkdir()
        # 【读】memory 模式：本轮开始前先记 before（已保存偏好快照），并为本轮新建 MemoryReview；把本轮问题设为 config["task"]
        before = current(config["memory_path"], **config["scope"], include_retracted=True) if args.mode == "memory" else {}
        review = MemoryReview(config["memory_path"], config["scope"], step["message"]) if args.mode == "memory" else None
        config["task"] = step["message"]
        print("\n你：", step["message"])
        record.update(before=before)
        # 【读】调 run_agent() 跑完本轮并把回答写进 answer.md；evidence() 从本轮目录收集工具证据
        try:
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config, path, None, messages, builder, memory_review=review))
            (path / "answer.md").write_text(answer, encoding="utf-8")
            record.update(answer=answer, evidence=evidence(path))
            print(answer)
            accepted = []
            # 【读】memory 模式处理模型提出的候选：--replay 需要实际候选与示例中用户愿意确认的一致才自动接受（保证示例可复现）
            if review:
                record["candidates"] = copy.deepcopy(list(review.pending.values()))
                if args.replay:
                    expected = step["approve"]
                    actual = {key: value["value"] for key, value in review.pending.items()}
                    normalize = lambda value: sorted(value) if isinstance(value, list) else value
                    if {k: normalize(v) for k, v in actual.items()} != {k: normalize(v) for k, v in expected.items()}:
                        raise ValueError("模型提出的候选与示例用户愿意确认的内容不一致，未自动保存；请查看候选。")
                    # 【读】非 replay：--once 时完全不确认；否则 review.ask() 逐个问用户
                    accepted = [review.accept(field) for field in expected]
                    print("示例用户确认：", json.dumps(accepted, ensure_ascii=False))
                elif not args.once:
                    accepted = review.ask()
                # 【读】把本轮确认结果写入 record.accepted 并记录 after 快照；有确认时往 messages 追加一条“已在确认入口保存”
                record["accepted"] = accepted
                record["after"] = current(config["memory_path"], **config["scope"], include_retracted=True)
                if accepted:
                    messages.append({"role": "user", "content": "我已在确认入口保存：" + json.dumps(accepted, ensure_ascii=False)})
        # 【读】任何异常：记录 error 并刷新页面（方便看到失败时已经跑到哪），然后继续向上抛（退出）
        except Exception as exc:
            record["error"] = type(exc).__name__ + "；本轮未完成，请检查调用轨迹和候选。"
            records.append(record)
            page(output, records, args.mode, characters)
            raise
        # 【读】每轮结束都把记录加进 records 并重新渲染整页（边跑边出页面）
        records.append(record)
        page(output, records, args.mode, characters)
        # 【读】--once 跑一轮退出
        if args.once:
            break
    print("\n完成。打开：", output / "experience.html")


if __name__ == "__main__":
    main()
