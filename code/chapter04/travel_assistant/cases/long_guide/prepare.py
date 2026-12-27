# 【读】文件地图（prepare.py）：第 4 章资料准备脚本 —— 校验 / 刷新长文快照（杭州、苏州维基导游）
# 【读】默认只做校验：比对 sha256 是否仍与 sources.json 一致；--refresh 才会重新从维基导游 API 抓正文
"""校验随包的长文快照；--refresh 从维基导游更新正文并保留署名与版本。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

# 【读】ROOT 是本目录；PAGES：文件名 → 维基导游词条标题，资料放 knowledge/ 下
ROOT = Path(__file__).resolve().parent
PAGES = {"hangzhou.md": "杭州", "suzhou.md": "苏州"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    # 【读】sources.json 记录每篇资料的来源、修订号、字符数、sha256
    manifest = ROOT / "sources.json"
    # 【读】--refresh 分支：逐篇调用 MediaWiki API 抓取并重写 knowledge/*.md 与 sources.json
    if args.refresh:
        records = []
        # 【读】URL 参数：explaintext=1 取纯文本摘录；inprop=url 取页面地址
        for name, title in PAGES.items():
            params = {"action": "query", "prop": "extracts|info", "explaintext": "1",
                      "exsectionformat": "wiki", "titles": title, "inprop": "url", "format": "json"}
            url = "https://zh.wikivoyage.org/w/api.php?" + urllib.parse.urlencode(params)
            # 【读】带 User-Agent 的请求（维基要求可识别的 UA）；urllib.request 是标准库 HTTP 客户端（≈ Java HttpClient）
            request = urllib.request.Request(url, headers={"User-Agent": "HowAgenticTeaching/1.0"})
            # 【读】解析 JSON，取页面对象；lastrevid 是该页当前修订号
            with urllib.request.urlopen(request, timeout=45) as response:
                page = next(iter(json.load(response)["query"]["pages"].values()))
            # 【读】固定修订链接 oldid 与历史页链接：资料可溯源到具体版本
            revision = page["lastrevid"]
            fixed = f"https://zh.wikivoyage.org/w/index.php?oldid={revision}"
            history = page["fullurl"] + "?action=history"
            # 【读】在正文前加署名/许可/快照说明头，保留 CC BY-SA 4.0 归属
            text = (f"# {title}旅行指南 · 维基导游正文快照\n\n"
                    f"作者：维基导游{title}条目贡献者。来源：{fixed}\n"
                    f"许可：CC BY-SA 4.0，https://creativecommons.org/licenses/by-sa/4.0/\n"
                    "这是社区旅行指南的固定快照，段落可能保留较早年份的信息，不代表实时运营情况。\n"
                    "处理：通过 MediaWiki 提取纯文本，保留章节与正文，移除图片、网页导航和链接格式；另加此说明。\n\n"
                    + page["extract"] + "\n")
            # 【读】写入知识文件，并记录来源清单（file/title/revision/url/characters/sha256）
            (ROOT / "knowledge" / name).write_text(text, encoding="utf-8")
            records.append({"file": name, "title": title, "revision": revision, "url": fixed,
                            "authors": history, "license": "CC-BY-SA-4.0", "characters": len(text),
                            "sha256": hashlib.sha256(text.encode()).hexdigest()})
        # 【读】sources.json 带 downloaded_at 时间戳与 documents 列表
        manifest.write_text(json.dumps({"downloaded_at": datetime.now(timezone.utc).isoformat(),
                                       "documents": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    # 【读】默认校验分支：读 sources.json，逐篇重新算 sha256；不一致就失败退出（防止资料被悄悄改动）
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for record in data["documents"]:
        text = (ROOT / "knowledge" / record["file"]).read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != record["sha256"]:
            raise SystemExit("资料已改变：" + record["file"] + "；请明确更新来源清单后再验收。")
        print(f"{record['file']}：{len(text):,} 字符，版本 {record['revision']}，校验通过。")


if __name__ == "__main__":
    main()
