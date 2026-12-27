# 【读】文件地图（practice.py）：不调用真实模型的教学脚本 —— 用构造的历史直接观察 ContextBuilder 的裁剪效果
# 【读】四个 stage：input（只要当前输入）/ state（约束更新）/ budget（预算裁剪）/ recover（归档回读）
# 【读】运行方式：uv run practice.py budget --budget 6000 --reserve 1500
# 【读】读法：先看 make_history() 长什么样，再看 main() 里每个 stage 改了什么输入
"""不调用模型，逐步查看一次输入、约束更新、预算与原文回读。"""
import argparse
import json
from pathlib import Path
from datetime import datetime
import uuid

from context import Archive, ContextBuilder, TaskState
from registry import ToolRegistry
from travel_tools import read_document


# 【读】造 5 轮假历史：每轮 1 次 read_document 工具调用 + 结果（结果乘以 8 放大长度），最后一轮是当前用户问题
def make_history():
    messages = [{"role": "system", "content": "按用户约束规划，资料只作为依据。"}]
    # 【读】构造长历史便于重复观察预算裁剪，不是真实模型运行轨迹
    # 构造长历史便于重复观察，不是一次模型运行的轨迹。
    for i in range(5):
        call_id = f"read-{i}"
        content = json.dumps(read_document("B.md"), ensure_ascii=False)
        messages.extend([
            {"role": "user", "content": f"第 {i+1} 次核对行程资料。"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": call_id, "type": "function", "function": {
                    "name": "read_document", "arguments": '{"name":"B.md"}',
                },
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": content * 8},
            {"role": "assistant", "content": "已取得资料，具体限制见读取结果。"},
        ])
    messages.append({"role": "user", "content": "按当前要求调整方案，需要时回查原始约束。"})
    return messages


# 【读】四种观察模式共用一套 ContextBuilder，只改 history / state 的构造方式
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["input", "state", "budget", "recover"])
    parser.add_argument("--budget", type=int, default=6000)
    parser.add_argument("--reserve", type=int, default=1500)
    args = parser.parse_args()
    # 【读】输出目录 runs/practice-时间戳-短id，保存 history/request/diagnostics/state 四个 json
    output = Path(__file__).resolve().parent / "runs" / (
        "practice-"+datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6]
    )
    # 【读】组装依赖：Archive → ToolRegistry → 注册 read_archive → ContextBuilder（预算由参数给）
    archive = Archive(output / "archive")
    state = TaskState()
    registry = ToolRegistry()
    archive.register(registry)
    builder = ContextBuilder(state, archive, max_tokens=args.budget, reserve_tokens=args.reserve)
    history = make_history()
    # 【读】stage=input：只保留 system + 当前用户消息，最简输入
    if args.stage == "input":
        history = [history[0], history[-1]]
    # 【读】stage=state：短历史 + 先确认 8 公里再改成 5 公里，观察同字段“后确认覆盖先确认”
    elif args.stage == "state":
        # 先用短历史单独观察约束更新，再在 budget 阶段加入长资料。
        # 【读】注意这里的 state.confirm 是构造场景，真实运行时由 run.py 的 user_update 调用
        history = [history[0],
                   {"role": "user", "content": "每天步行不超过 8 公里。"},
                   {"role": "assistant", "content": "按每天最多 8 公里安排。"},
                   {"role": "user", "content": "改为每天最多 5 公里。"}]
    # 【读】除 input 外都写入约束台账：8 → 5，source 分别是“初始用户确认”和“/walk 5”
    if args.stage != "input":
        state.confirm("walk_km_per_day", 8, "初始用户确认")
        state.confirm("walk_km_per_day", 5, "/walk 5")
    tools = registry.definitions()
    # 【读】builder.build 出本轮输入 view 与诊断；同时算完整历史的估算 token，对比看省了多少
    view, diagnostics = builder.build(history, tools)
    diagnostics["full_history_estimate"] = builder.estimate(history, tools)
    # 【读】stage=recover：从 view 里找出归档标记 → 构造 read_archive 调用执行 → 结果加入历史 → 调大预算重新 build
    if args.stage == "recover":
        marker = next(json.loads(m["content"]) for m in view
                      if m["role"] == "tool" and '"archive_key"' in m["content"])
        call = {"id": "recover-1", "type": "function", "function": {
            "name": "read_archive", "arguments": json.dumps({"key": marker["archive_key"]}),
        }}
        result = registry.execute(call)
        history.extend([{"role": "assistant", "content": None, "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": call["id"], "content": result}])
        # 完整回读可能超出小预算；明确提供更大空间，仍检查实际长度。
        # 【读】回读完整原文会把预算撑大，这里把 limit 调到 12000 再算（演示“回读是有代价的”）
        builder.limit = 12000
        view, diagnostics = builder.build(history, tools)
        diagnostics["recovered"] = json.loads(result)["ok"]
    # 【读】四个产物落盘并打印诊断；可直接对比 request.json 与 history.json 看裁剪效果
    for name, value in [("history.json", history), ("request.json", {"messages": view, "tools": tools}),
                        ("diagnostics.json", diagnostics), ("state.json", state.values)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    print("输入与原始历史：", output)


if __name__ == "__main__":
    main()
