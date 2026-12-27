# 【读】文件地图（loop.py）：最短的行动循环 —— 问模型；有工具调用就执行并把结果追加回历史；没有就返回文字
# 【读】本章没有改循环本身；上下文裁剪发生在传入的 model 函数里（harness.py 的 model()）
# 【读】这个文件只有 15 行，先读它建立全局，再进 context.py
"""沿用第一章的行动循环；插件不改变这里的调用顺序。"""

# 【读】参数：messages=完整历史（会被原地 append）；model=调用模型并返回 assistant 消息的函数；run_tool=执行一次工具调用；max_calls=最多问模型几轮
def agent_loop(messages, model, run_tool, max_calls=6):
    for _ in range(max_calls):
        # 【读】调 model(messages)：harness 的 model() 会先做 ContextBuilder.build 裁剪，再发请求
        reply = model(messages)
        # 【读】把 assistant 回复（含 tool_calls）追加进历史
        messages.append(reply)
        # 【读】没有工具调用 → 结束，返回 content 文本作为最终回答
        calls = reply.get("tool_calls") or []
        if not calls:
            return reply.get("content") or ""
        # 【读】有工具调用 → 逐个执行；每个结果以 role=tool + tool_call_id 追加回历史（与请求配对）
        for call in calls:
            result = run_tool(call)
            # 【读】tool 消息里的 tool_call_id 必须等于请求的 id，下一轮 ContextBuilder 靠它校验配对
            messages.append({
                "role": "tool", "tool_call_id": call["id"], "content": result,
            })
    # 【读】达到 max_calls 还没得到最终回答 → 抛错，防止无限循环
    raise RuntimeError("已达到模型调用上限")
