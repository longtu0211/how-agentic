# 【读】文件地图（practice.py）：第 4 章的无模型练习脚本，依次体验 4 个环节
# 【读】documents → chunks → retrieve → memory（命令行第一个参数选步骤）
# 【读】读法：先看 main() 的 4 个分支，每步对应的真实实现在 knowledge.py / memory.py 里
"""依次读取文档、切分片段、检索回读和保存偏好；这些步骤不调用模型。"""
import argparse
import json
from pathlib import Path
import tempfile

from context import Archive, ContextBuilder, TaskState
from knowledge import documents, chunks, search, read_source
from memory import current, confirm, build_with_memory

ROOT = Path(__file__).resolve().parent


# 【读】main()：argparse 选一个步骤；各步骤只读本地文件 / 临时库，不调用模型 API
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["documents", "chunks", "retrieve", "memory"])
    parser.add_argument("--query", default="杭州东站地铁", help="retrieve 步骤使用的查询")
    args = parser.parse_args()
    # 【读】documents：列出资料目录里每篇 md 的字符数与版本（sha256 前 12 位）
    if args.step == "documents":
        for doc in documents(ROOT / "cases/long_guide/knowledge").values():
            print(f"{doc['name']} · {len(doc['text'])} 字符 · 版本 {doc['version'][:12]}")
            print(doc["text"].splitlines()[0])
    # 【读】chunks：只拿杭州指南切前 6 个片段，打印边界与重叠，并用 assert 验证 text 就是原文的 [start,end) 切片
    elif args.step == "chunks":
        # 先看杭州指南的前六个片段，观察边界与重叠。
        doc = documents(ROOT / "cases/long_guide/knowledge")["hangzhou.md"]
        for item in chunks({doc["name"]: doc}, size=420, overlap=100)[:6]:
            assert item["text"] == doc["text"][item["start"]:item["end"]]
            print(f"\n{item['name']} · 字符 [{item['start']}, {item['end']})")
            print(item["text"])
    # 【读】retrieve：跑一次 BM25 检索，再围绕每个命中位置前后各扩 250 字调用 read_source 回读
    elif args.step == "retrieve":
        hits = search(ROOT / "cases/long_guide/knowledge", args.query, size=420, overlap=100)
        print("查询：", args.query)
        if not hits:
            print("没有匹配片段。请检查查询或资料内容。")
        for rank, hit in enumerate(hits, start=1):
            print(f"\n{rank}. {hit['name']} · 分数 {hit['score']:.3f} · 字符 [{hit['start']}, {hit['end']})")
            print(hit["text"])
        for hit in hits:
            print("\n围绕命中位置回读：", hit["name"])
            source = read_source(ROOT / "cases/long_guide/knowledge", hit["name"], hit["version"], max(0, hit["start"] - 250),
                                 min(len(documents(ROOT / "cases/long_guide/knowledge")[hit["name"]]["text"]), hit["end"] + 250))
            print(source["text"] if source["ok"] else json.dumps(source, ensure_ascii=False))
    else:
        # 【读】memory：用临时目录建 SQLite 隔离，不污染真实偏好库
        # 【读】流程：confirm 写入 8 公里（rev 0→1）→ current 快照 → confirm 写入 5 公里（rev 1→2）→ build_with_memory 看当前输入注入的偏好 → 其他行程查不到
        # 临时目录隔离练习，不覆盖使用者已保存的偏好。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "memory.sqlite"
            # 【读】confirm 参数：expected_revision=0 表示“建库后第一次写”；写入后 revision=1
            confirm(path, "u1", "hangzhou", "walk_km_per_day", 8, "/walk 8", 0)
            old = current(path, "u1", "hangzhou")
            # 【读】第二次写（5 公里）要传上一次返回的版本 1，否则会报“偏好版本已变化”
            confirm(path, "u1", "hangzhou", "walk_km_per_day", 5, "/walk 5", 1)
            builder = ContextBuilder(TaskState(), Archive(root / "archive"))
            view, _ = build_with_memory(builder, [{"role": "user", "content": "重新安排步行路线"}], [],
                                        path, "u1", "hangzhou")
            print("旧快照：", json.dumps(old, ensure_ascii=False))
            print("当前输入：", json.dumps(view, ensure_ascii=False, indent=2))
            print("其他行程：", current(path, "u1", "hiking"))


if __name__ == "__main__":
    main()
