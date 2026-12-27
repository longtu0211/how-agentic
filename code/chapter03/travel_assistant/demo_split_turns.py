"""split_turns 流转演示：逐步打印 system / turns / pending 的变化。

运行：python demo_split_turns.py
逻辑与 context.py:72-108 完全一致，仅增加打印，无需第三方依赖。
"""

import copy


def split_turns_trace(messages, verbose=True):
    """以用户消息分轮；一轮中的工具请求和结果不得被拆开。"""

    def show(step, msg, system, turns, pending):
        if not verbose:
            return
        roles = [m["role"] for m in turns[-1]] if turns else []
        print(f"  -> system={len(system)} | turns={len(turns)} | "
              f"本轮role={roles} | pending={sorted(pending)}")

    system, turns, pending = [], [], set()
    for step, message in enumerate(messages, 1):
        role = message["role"]
        if verbose:
            print(f"\n[{step}] {role}: {message.get('content') or message.get('tool_calls')}")

        if role == "system":
            if turns:
                raise ValueError("系统消息应位于开头")
            system.append(message)
            show(step, message, system, turns, pending)
            continue

        if role == "user":
            if pending:
                raise ValueError("上一轮仍有未配对的工具请求")
            turns.append([])
        if not turns:
            raise ValueError("交互必须从用户消息开始")

        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("工具结果没有对应的请求")
            pending.remove(call_id)
        else:
            if pending:
                raise ValueError("工具请求尚未取得全部结果")
            calls = message.get("tool_calls") or []
            ids = [call["id"] for call in calls]
            if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
                raise ValueError("调用标识缺失或重复")
            pending.update(ids)

        turns[-1].append(message)
        show(step, message, system, turns, pending)

    if pending:
        raise ValueError("工具请求尚未取得全部结果")
    return system, turns


def main():
    print("=" * 70)
    print("一、合法流转：system + 2 轮对话，第 1 轮含一次并行工具调用")
    print("=" * 70)
    messages = [
        {"role": "system", "content": "你是旅行助手"},
        # ---- 第 1 轮 ----
        {"role": "user", "content": "帮我查北京天气和到上海的高铁"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "name": "get_weather", "arguments": {"city": "北京"}},
            {"id": "call_2", "name": "query_train", "arguments": {"from": "北京", "to": "上海"}},
        ]},
        # 故意先回 call_2 再回 call_1：按 tool_call_id 配对，不要求顺序一致
        {"role": "tool", "tool_call_id": "call_2", "content": "G1 08:00 有票"},
        {"role": "tool", "tool_call_id": "call_1", "content": "晴 25℃"},
        {"role": "assistant", "content": "北京晴25℃，G1有票"},
        # ---- 第 2 轮 ----
        {"role": "user", "content": "那就订 G1 吧"},
    ]
    system, turns = split_turns_trace(messages)
    print("\n最终结果：")
    print("  system =", system)
    for idx, turn in enumerate(turns, 1):
        print(f"  turns[{idx-1}] (第{idx}轮) = {[m['role'] for m in turn]}")

    print("\n" + "=" * 70)
    print("二、非法流转：每个 raise 分支各触发一次")
    print("=" * 70)
    cases = [
        ("system 不在开头", messages + [
            {"role": "system", "content": "后来才加的系统提示"},
        ]),
        ("第一条不是 user", [
            {"role": "assistant", "content": "你好"},
        ]),
        ("工具请求没给全结果就开新一轮", [
            {"role": "user", "content": "查天气"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "name": "get_weather", "arguments": {}},
            ]},
            {"role": "user", "content": "顺便查高铁"},
        ]),
        ("tool 结果的 id 找不到对应请求", [
            {"role": "user", "content": "查天气"},
            {"role": "tool", "tool_call_id": "unknown", "content": "晴"},
        ]),
        ("pending 未清空时 assistant 又发言", [
            {"role": "user", "content": "查天气"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "name": "get_weather", "arguments": {}},
            ]},
            {"role": "assistant", "content": "我先说一句"},
        ]),
        ("tool_calls 的 id 重复", [
            {"role": "user", "content": "查天气"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "name": "get_weather", "arguments": {}},
                {"id": "c1", "name": "query_train", "arguments": {}},
            ]},
        ]),
        ("消息流结尾仍有 pending", [
            {"role": "user", "content": "查天气"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "name": "get_weather", "arguments": {}},
            ]},
        ]),
    ]
    for name, case in cases:
        try:
            split_turns_trace(copy.deepcopy(case), verbose=False)
            print(f"  [未报错] {name}")
        except ValueError as exc:
            print(f"  [ValueError: {exc}] {name}")


if __name__ == "__main__":
    main()
