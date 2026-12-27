# 【读】文件地图（context.py）：本章核心 —— 把完整历史组装成“本次真正发给模型”的输入
# 【读】三个类：TaskState（已确认约束）/ Archive（长内容归档、可按 key 回读）/ ContextBuilder（按预算挑历史、压缩旧轮）
# 【读】主线：build()：拆轮 → 必须保留 system+约束+当前轮 → 旧轮从上一条开始倒序尝试加入 → 放不下就停
# 【读】一句话：历史一直保存，每次只发当前任务真正需要的内容；压缩后留 preview + archive_key 可回读
"""从完整历史生成一次输入；保留当前轮、有效约束和完整工具交互。"""
import copy
import hashlib
import json
from pathlib import Path

import tiktoken

from registry import object_schema, TEXT


# 【读】错误类型：当前任务 + 约束 + 最新结果本身就超预算时抛它（没有可再压缩的历史，直接停止提交）
class ContextBudgetExceeded(ValueError):
    pass


# 【读】TaskState：已确认约束台账；values[字段] = {value, source}，同字段后确认的覆盖先前的
class TaskState:
    def __init__(self):
        self.values = {}

    # 【读】唯一写入口：只由“用户明确修改”触发（run.py 的 user_update / practice.py 构造场景）
    def confirm(self, field, value, source):
        # 只由用户确认入口调用；工具正文不经过这里。
        self.values[field] = {"value": value, "source": source}

    # 【读】拼成一条 user 消息塞进输入：明确告诉模型“以下是已确认约束，同字段以此为准，未列出的要求仍按原任务”
    def message(self):
        return {"role": "user", "content": (
            "以下是用户已明确确认的当前约束，同一字段以此替代较早要求；"
            "未列出的要求仍按原任务。\n" + json.dumps(self.values, ensure_ascii=False)
        )}


# 【读】Archive：内容仓库，文件名 = 内容的 sha256（天然去重 + 可校验）
class Archive:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, content):
        # 【Py】hashlib.sha256(...).hexdigest() 得到 64 位十六进制指纹，用作 key（≈ Java MessageDigest.getInstance("SHA-256")）
        key = hashlib.sha256(content.encode("utf-8")).hexdigest()
        path = self.directory / (key + ".txt")
        if not path.exists():
            path.write_text(content, encoding="utf-8")
        return key

    # 【读】read_archive 工具的最终实现：key 必须是 64 位 hex；文件不在 → archive_not_found；内容被改 → archive_changed
    def read(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("无效的归档标识")
        path = self.directory / (key + ".txt")
        if not path.is_file():
            return {"ok": False, "error": "archive_not_found", "key": key}
        content = path.read_text(encoding="utf-8")
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != key:
            return {"ok": False, "error": "archive_changed", "key": key}
        return {"ok": True, "key": key, "text": content}

    # 【读】把 read_archive 注册进工具表，模型才可以按归档 key 回读原文
    def register(self, registry):
        registry.add("read_archive", "按归档标识回读先前工具返回的完整内容。",
                     object_schema(key=TEXT), self.read)


# 【读】split_turns：按 role 把消息流拆成 system + 若干轮（每轮从一条 user 消息开始）
def split_turns(messages):
    """以用户消息分轮；一轮中的工具请求和结果不得被拆开。"""
    # 【读】pending = 已发出但还没拿到结果的 tool_call id 集合；保证“工具请求和工具结果成对，且不跨轮被拆开”
    system, turns, pending = [], [], set()
    for message in messages:
        role = message["role"]
        if role == "system":
            if turns:
                raise ValueError("系统消息应位于开头")
            system.append(message)
            continue
        # 【读】遇到新的 user 消息开新轮：若上一轮还有 pending 请求，历史不合法，直接报错
        if role == "user":
            if pending:
                raise ValueError("上一轮仍有未配对的工具请求")
            turns.append([])
        if not turns:
            raise ValueError("交互必须从用户消息开始")
        # 【读】tool 结果消息必须带 tool_call_id，从 pending 里消掉对应请求；对不上号就报错
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具结果没有对应的请求")
            pending.remove(call_id)
        else:
            if pending:
                raise ValueError("工具请求尚未取得全部结果")
            calls = message.get("tool_calls") or []
            # 【读】assistant 发出 tool_calls：id 必须是非空字符串、不能重复，全部登记进 pending
            ids = [call["id"] for call in calls]
            if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
                raise ValueError("调用标识缺失或重复")
            pending.update(ids)
        turns[-1].append(message)
    if pending:
        raise ValueError("工具请求尚未取得全部结果")
    return system, turns


# 【读】ContextBuilder：可用额度 limit = max_tokens - reserve_tokens（reserve 是预留给模型回答的空间）
class ContextBuilder:
    def __init__(self, state, archive, max_tokens=12000, reserve_tokens=3000):
        if not 0 <= reserve_tokens < max_tokens:
            raise ValueError("预留量必须小于总预算")
        self.state, self.archive = state, archive
        self.limit = max_tokens - reserve_tokens
        # 【Py】tiktoken 是 OpenAI 的分词库，cl100k_base 是 GPT 系词表；这里只当“统一估算口径”，不是远端模型的精确 token 数
        self.encoding = tiktoken.get_encoding("cl100k_base")

    # 【读】估算口径：把 messages + tools 一起序列化成 JSON 再数 token —— 工具定义也占输入预算
    def estimate(self, messages, tools):
        # 统一参考口径，包含工具定义；不是远端模型的精确 token 数。
        text = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
        return len(self.encoding.encode(text, disallowed_special=()))

    # 【读】压缩一轮：tool 结果超过 500 字符 → 原文存入 Archive，消息里换成 {archived, preview(前 200 字), archive_key, read_with}
    def compact(self, turn):
        # 【Py】copy.deepcopy 递归复制（≈ Java 深拷贝/序列化再反序列化），防止后续修改污染原始历史
        result = copy.deepcopy(turn)
        for message in result:
            content = message.get("content")
            if message["role"] == "tool" and isinstance(content, str) and len(content) > 500:
                key = self.archive.save(content)
                message["content"] = json.dumps({
                    "archived": True, "preview": content[:200],
                    "archive_key": key, "read_with": "read_archive",
                }, ensure_ascii=False)
        return result

    # 【读】核心方法 build：输入完整 messages + tools，输出 (view=本次发给模型的输入, diagnostics=诊断信息)
    def build(self, messages, tools):
        system, turns = split_turns(messages)
        # 【读】① 当前轮必须完整保留：system + 已确认约束 + 最新一轮；如果它们自己就超 limit → 抛 ContextBudgetExceeded
        if not turns:
            raise ValueError("缺少当前用户任务")
        state = [self.state.message()] if self.state.values else []
        required = system + state + turns[-1]
        if self.estimate(required, tools) > self.limit:
            raise ContextBudgetExceeded("当前任务、约束与新结果已超预算，停止提交。")
        # 【读】② 旧轮从最近一条开始倒序尝试：每轮先 compact 再试算总预算，放得下就加入，放不下就停（更早的轮全部丢弃）
        selected = []
        for turn in reversed(turns[:-1]):
            candidate = self.compact(turn)
            trial = system + candidate + selected + state + turns[-1]
            if self.estimate(trial, tools) > self.limit:
                break
            selected = candidate + selected
        # 【读】③ 返回 view（实际发给模型的 messages）和 diagnostics（估算 token、limit、消息数等，写进请求日志）
        view = copy.deepcopy(system + selected + state + turns[-1])
        return view, {"estimated_tokens": self.estimate(view, tools),
                      "input_limit": self.limit, "history_messages": len(messages),
                      "input_messages": len(view)}
