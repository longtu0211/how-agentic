# 【读】文件地图（3-1 run_experiment.py）：分词实验 —— 用真实 tokenizer 对比不同模型如何把文本切成 token（只在本地分词，不加载权重、不调模型 API）
# 【读】三个命令：list（列配置）/ prepare（按固定 revision 下载并校验 tokenizer 资产）/ run（跑实验）
# 【读】run 主流程：读 samples → 校验 pairs → 对每个 tokenizer 测 body / chat_template / pairs → 写 measurements.json、pairs.json、summary.csv → 更新 manifest → 渲染页面
# 【读】重点看 measure()：同一段文本三种口径 —— 纯正文 token / 自动加 special token / 套 chat 模板后的 token
# 【读】读法：main() → run() → measure() → encode_text()；prepare 和校验函数最后看
"""Compare real tokenizer representations; never load weights or call a model API."""
# 【Py】from __future__ import annotations：类型注解延迟求值（Python 3.7+ 风格，避免前向引用问题）
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import sys
import unicodedata
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
# 【读】FILES：允许下载的 tokenizer 仓库文件白名单 —— 只要分词相关小文件，不拿模型权重
FILES = {"config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt",
         "merges.txt", "tokenizer.model", "chat_template.jinja", "README.md", "LICENSE"}


# 【读】统一用 UTC ISO 时间戳记录，方便跨时区复现
def utc():
    return datetime.now(timezone.utc).isoformat()


# 【读】文件 sha256 指纹：校验资产和产物没被改过
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# 【读】只用公开仓库：自带 UA、60s 超时、单文件 50MB 上限；不读取 HF token 或任何凭据文件
def fetch(url, limit=50_000_000):
    # Public repositories only. No implicit HF token or credential file is read.
    request = urllib.request.Request(url, headers={"User-Agent": "agent-handbook-tokenizer-lab/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Download exceeds the per-file size limit: " + url)
    return data


def model_info(repo, revision):
    url = "https://huggingface.co/api/models/" + urllib.parse.quote(repo, safe="/")
    url += "/revision/" + urllib.parse.quote(revision, safe="")
    return json.loads(fetch(url))


# 【读】catalog（读 tokenizers.json）：校验 profile 名字是安全目录名、repo 是 owner/name、revision 是固定 40 位 SHA
def catalog(path):
    profiles = read_json(path)["profiles"]
    if not profiles:
        raise ValueError("No tokenizer profiles configured")
    for name, spec in profiles.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Profile names must be safe directory names")
        if not re.fullmatch(r"[^/\\]+/[^/\\]+", spec["repo_id"]):
            raise ValueError("Expected a public owner/repository identifier")
        if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            raise ValueError("Pin a 40-character commit SHA; use list --online to discover the current revision")
        # 【读】禁止 chat_kwargs 覆盖实验受控参数（tokenize / add_generation_prompt 等必须由实验统一传入）
        if set(spec.get("chat_kwargs", {})) & {"tokenize", "add_generation_prompt", "conversation", "return_dict"}:
            raise ValueError("chat_kwargs cannot override the experiment's controlled arguments")
    return profiles


def choose(profiles, selected):
    if not selected:
        for name, spec in profiles.items():
            print(name, spec["repo_id"], spec["revision"])
        if not sys.stdin.isatty():
            raise ValueError("Choose explicitly with --tokenizers NAME NAME; there is no default fallback")
        selected = input("选择至少两套分词器（空格分隔名称）：").split()
    if len(selected) < 2 or len(set(selected)) != len(selected):
        raise ValueError("Select at least two distinct profiles")
    unknown = set(selected) - set(profiles)
    if unknown:
        raise ValueError("Unknown tokenizer profiles: " + ", ".join(sorted(unknown)))
    return selected


def asset_folder(name, spec):
    return ASSETS / name / spec["revision"]


# 【读】资产完整性校验：manifest 的 repo/revision 与配置一致，且每个文件 sha256 与 manifest 记录一致
def check_assets(folder, spec):
    manifest = read_json(folder / "asset_manifest.json")
    if manifest["repo_id"] != spec["repo_id"] or manifest["revision"] != spec["revision"]:
        raise ValueError("Asset identity mismatch")
    if not manifest["files"]:
        raise ValueError("Empty asset manifest")
    for name, checksum in manifest["files"].items():
        if name not in FILES or digest(folder / name) != checksum:
            raise ValueError("Missing or changed asset: " + name)
    return manifest


# 【读】prepare：本地已有资产 → 直接校验并返回；没有 → 按 revision 下载白名单文件到 staging 目录
def prepare(name, spec):
    folder = asset_folder(name, spec)
    if folder.exists():
        check_assets(folder, spec)
        print(name, "verified existing assets", spec["revision"])
        return
    info = model_info(spec["repo_id"], spec["revision"])
    if info["sha"] != spec["revision"]:
        raise ValueError("Repository did not resolve to the requested commit")
    available = {x["rfilename"] for x in info["siblings"]}
    if not {"tokenizer.json", "tokenizer_config.json"} <= available:
        raise ValueError("This lab requires a standard fast tokenizer with tokenizer.json and tokenizer_config.json")
    folder.parent.mkdir(parents=True, exist_ok=True)
    # 【读】先下载到 staging 临时目录，校验通过后再 rename 成正式目录，避免留下半成品（≈ Java 先写临时文件再原子移动）
    staging = folder.parent / ("pending_" + uuid.uuid4().hex[:12])
    staging.mkdir()
    hashes = {}
    for filename in sorted(FILES & available):
        url = f"https://huggingface.co/{spec['repo_id']}/resolve/{spec['revision']}/{filename}"
        (staging / filename).write_bytes(fetch(url))
        hashes[filename] = digest(staging / filename)
    save_json(staging / "asset_manifest.json", {
        "repo_id": spec["repo_id"], "revision": spec["revision"], "retrieved_at": utc(),
        "license_metadata": (info.get("cardData") or {}).get("license"),
        "files": hashes, "weights_downloaded": False, "remote_code_allowed": False,
    })
    staging.rename(folder)
    print(name, "prepared", len(hashes), "files", spec["revision"])


# 【读】load_tokenizer：强制离线（不联网）、use_fast=True，并要求仓库带 chat_template 才能做实验
def load_tokenizer(folder):
    # 【Py】os.environ[...]：进程级环境变量（≈ Java System.setProperty）；HF_HUB_OFFLINE=1 让 transformers 不访问网络
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_TORCH"] = "0"
    os.environ["USE_TF"] = "0"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False,
                                               use_fast=True)
    # 【读】校验：必须是 fast tokenizer 且有显式 chat_template，否则不能用本地文件复现聊天模板 token 数
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("A fast tokenizer and an explicit repository chat template are required")
    return tokenizer


# 【读】样本对（pairs）的结构等价检查：JSON 值相等 / Python AST 相等 / Unicode NFC 相等；自然语言改写返回 None（无法机械证明）
def relation_check(left, right, relation):
    if relation == "json_value_equal":
        return json.loads(left) == json.loads(right)
    if relation == "python_ast_equal":
        # 【Py】ast.dump(ast.parse(s))：把源码解析成 AST 再序列化比较（≈ Java 用编译器 API 比语法树，不执行代码）
        return ast.dump(ast.parse(left), include_attributes=False) == ast.dump(ast.parse(right), include_attributes=False)
    if relation == "unicode_nfc_equal":
        return unicodedata.normalize("NFC", left) == unicodedata.normalize("NFC", right)
    if relation == "author_intended_paraphrase":
        return None  # Natural-language equivalence is not mechanically established here.
    raise ValueError("Unknown comparison relation")


# 【读】validate_samples：样本 id 唯一、id/text 格式合法，并且所有声明的 pairs 等价关系都成立，否则拒绝运行
def validate_samples(data):
    rows = data["samples"]
    index = {row["id"]: row for row in rows}
    if not rows or len(rows) != len(index):
        raise ValueError("Sample IDs must be nonempty and unique")
    for row in rows:
        if not isinstance(row["text"], str) or not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]):
            raise ValueError("Invalid sample")
    for pair in data["pairs"]:
        ok = relation_check(index[pair["left"]]["text"], index[pair["right"]]["text"], pair["relation"])
        if ok is False:
            raise ValueError("Declared structural equivalence does not hold: " + str(pair))


# 【读】求两串 token id 的公共前缀长度（一个都不相同则返回 0）
def common_prefix(left, right):
    n = 0
    for a, b in zip(left, right):
        if a != b:
            break
        n += 1
    return n


# 【读】核心测量 encode_text：tokenizer 编码 → 用 offset_mapping 拿到每个 token 对应原文的 [start, end) 区间
def encode_text(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, padding=False,
                        return_offsets_mapping=True)
    ids = encoded["input_ids"]
    pieces = tokenizer.convert_ids_to_tokens(ids)
    # 【读】每个 token 记录：位置序号、token id、词表里的原形、在原文中的起止字符、原文片段
    positions = [{"index": i, "id": token_id, "vocabulary_piece": piece,
                  "char_start": start, "char_end": end, "source_span": text[start:end]}
                 for i, (token_id, piece, (start, end)) in enumerate(zip(ids, pieces, encoded["offset_mapping"]))]
    return {"count": len(ids), "ids": ids, "tokens": positions,
            "decoded": tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)}


# 【读】measure：一次完整测量 = 三种口径 + 往返解码一致性
def measure(tokenizer, text, chat_kwargs):
    body = encode_text(tokenizer, text)
    automatic = tokenizer.encode(text, add_special_tokens=True, truncation=False)
    messages = [{"role": "user", "content": text}]
    # 【读】chat 模板两种算法：先渲染成字符串再普通编码，与 tokenize=True 直接编码 —— 下面断言两者 token id 必须一致
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **chat_kwargs)
    direct = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, **chat_kwargs)
    chat = encode_text(tokenizer, rendered)
    if direct != chat["ids"]:
        raise ValueError("Chat template tokenization differs from encoding its rendered text without extra special tokens")
    # 【读】返回字段：字符数(码点)、UTF-8 字节数、三种口径的 token 数、渲染后的 chat 文本、chat 比 body 多几个 token、解码能否还原原文
    return {
        "text": text, "unicode_codepoints": len(text), "utf8_bytes": len(text.encode("utf-8")),
        "body_no_special_tokens": body,
        "body_with_tokenizer_special_tokens": {"count": len(automatic), "ids": automatic},
        "messages": messages, "rendered_chat": rendered, "chat_template": chat,
        "chat_minus_body_tokens": chat["count"] - body["count"],
        "body_roundtrip_equal": body["decoded"] == text,
        "chat_roundtrip_equal": chat["decoded"] == rendered,
        "hosted_api_usage": None,
    }


def package_versions():
    return {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}


# 【读】run：正式实验主流程 —— 校验 samples 与资产 → 每个 tokenizer 测所有样本与 pairs → 写产物 → 更新 manifest → 渲染
def run(args, profiles, selected):
    data = read_json(args.samples)
    validate_samples(data)
    assets = {name: check_assets(asset_folder(name, profiles[name]), profiles[name]) for name in selected}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = Path(args.output_root).resolve() / run_id
    output.mkdir(parents=True)
    (output / "source").mkdir()
    # 【读】把实验脚本自身快照进 runs/.../source/，保证每份产物都知道“由哪份代码生成”
    for filename in ["run_experiment.py", "verify_run.py", "requirements.txt", "requirements-lock.txt"]:
        shutil.copy2(ROOT / filename, output / "source" / filename)
    save_json(output / "catalog.json", {"profiles": {name: profiles[name] for name in selected}})
    save_json(output / "samples.json", data)
    manifest = {
        "run_id": run_id, "status": "running", "started_at": utc(), "python": sys.version,
        "platform": platform.platform(), "packages": package_versions(), "selected": selected,
        "assets": assets, "model_inference_used": False, "hosted_api_used": False,
        "character_rule": "Python len(str): Unicode code points including whitespace; experiment does not pre-normalize; tokenizer may normalize internally",
        "controlled": {"padding": False, "truncation": False, "add_generation_prompt": True},
        "source_sha256": {p.name: digest(p) for p in (output / "source").iterdir()},
    }
    save_json(output / "manifest.json", manifest)
    try:
        rows, measurements, pairs, metadata = [], {}, [], {}
        for name in selected:
            spec = profiles[name]
            tokenizer = load_tokenizer(asset_folder(name, spec))
            metadata[name] = {"class": type(tokenizer).__name__, "length_with_added_tokens": len(tokenizer),
                              "vocab_size": tokenizer.vocab_size, "special_tokens_map": tokenizer.special_tokens_map,
                              # 【读】记录 tokenizer 元数据：类名、词表大小、special tokens、chat 模板、normalizer 配置
                              "chat_kwargs": spec.get("chat_kwargs", {}), "chat_template": tokenizer.chat_template,
                              "backend_normalizer": json.loads(tokenizer.backend_tokenizer.to_str())["normalizer"]}
            measurements[name] = {}
            for sample in data["samples"]:
                result = measure(tokenizer, sample["text"], spec.get("chat_kwargs", {}))
                measurements[name][sample["id"]] = result
                rows.append({"tokenizer": name, "sample": sample["id"], "category": sample["category"],
                             "codepoints": result["unicode_codepoints"], "utf8_bytes": result["utf8_bytes"],
                             "body_tokens": result["body_no_special_tokens"]["count"],
                             "body_auto_special_tokens": result["body_with_tokenizer_special_tokens"]["count"],
                             "chat_tokens": result["chat_template"]["count"],
                             "chat_minus_body": result["chat_minus_body_tokens"]})
            # 【读】pairs 对比：同一对文本在 body 和 chat_template 两种口径下 token 是否完全相同、公共前缀多长
            for pair in data["pairs"]:
                left, right = (measurements[name][pair[key]] for key in ["left", "right"])
                pair_result = {"tokenizer": name, **pair, "equivalence_check": relation_check(left["text"], right["text"], pair["relation"])}
                for mode in ["body_no_special_tokens", "chat_template"]:
                    a, b = left[mode]["ids"], right[mode]["ids"]
                    pair_result[mode] = {"identical": a == b, "left_count": len(a), "right_count": len(b),
                                         "common_prefix_tokens": common_prefix(a, b)}
                pairs.append(pair_result)
        save_json(output / "measurements.json", measurements)
        save_json(output / "tokenizer_metadata.json", metadata)
        save_json(output / "pairs.json", pairs)
        with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        manifest.update(status="completed", completed_at=utc(), measurements=len(rows))
        # 【读】manifest 记录所有产物 sha256 —— verify_run.py 靠它做离线审计
        manifest["artifact_sha256"] = {p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != "manifest.json"}
        save_json(output / "manifest.json", manifest)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from result_view import render
        render(output)
        print(json.dumps({"run": str(output), "measurements": len(rows), "model_inference_used": False}, ensure_ascii=False))
    except Exception as error:
        manifest.update(status="failed", completed_at=utc(), error_type=type(error).__name__, error=str(error))
        save_json(output / "manifest.json", manifest)
        raise


# 【读】命令行：list / prepare / run 三个子命令；--catalog、--samples、--output-root 可覆盖默认路径
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["list", "prepare", "run"])
    parser.add_argument("--catalog", type=Path, default=ROOT / "tokenizers.json")
    parser.add_argument("--tokenizers", nargs="+")
    parser.add_argument("--online", action="store_true", help="For list: query current repository revisions; never update the catalog")
    parser.add_argument("--samples", type=Path, default=ROOT / "samples.json")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    profiles = catalog(args.catalog)
    if args.command == "list":
        for name, spec in profiles.items():
            result = {"name": name, **spec, "local_assets": asset_folder(name, spec).exists()}
            if args.online:
                try:
                    result["current_repository_revision"] = model_info(spec["repo_id"], "main")["sha"]
                except Exception as error:
                    result["online_status"] = type(error).__name__ + ": " + str(error)
            print(json.dumps(result, ensure_ascii=False))
        return
    selected = choose(profiles, args.tokenizers)
    if args.command == "prepare":
        for name in selected:
            prepare(name, profiles[name])
    else:
        run(args, profiles, selected)


if __name__ == "__main__":
    main()
