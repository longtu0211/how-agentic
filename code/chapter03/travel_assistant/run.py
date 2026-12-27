# 【读】文件地图（run.py）：travel_assistant 的入口
# 【读】调用链：main() → asyncio.run(run_agent) → agent_loop() → registry.execute() 调工具
# 【读】读法：先看 user_update()（/walk 5 怎样变成“已确认约束”），再看 main() 的外层对话循环
# 【读】关键：每次调模型前，上下文由 context.py 的 ContextBuilder.build() 重新组装，而不是把 messages 原样发出去
"""继续对话、更新明确约束，并查看每轮真正提交的上下文。"""
import argparse
import asyncio
from datetime import datetime
import os
import json
import math
import re
from pathlib import Path
# 【Py】tomllib 是 Python 3.11+ 标准库，读 TOML 配置（≈ Java 用 Properties/YAML 读配置）
import tomllib
import uuid

from dotenv import load_dotenv

# 【读】三个本地核心模块：harness 装配并运行一轮；context 组装上下文；model_client 调模型 —— 本章主线就在这三处
from harness import run_agent
from context import Archive, ContextBuilder, TaskState
from model_client import ChatCompletionsClient

# 【Py】__file__ 是当前脚本路径；Path(...).resolve().parent 取所在目录（≈ Java Paths.get(...).toAbsolutePath().getParent()）
ROOT = Path(__file__).resolve().parent


# 【读】命令解析：把 “/walk 5” 这类用户输入变成“已确认约束”写进 TaskState；其他文本原样当普通任务返回
def user_update(text, state):
    # 【Py】str.partition(" ") 按第一个空格拆成 (前, 分隔符, 后)；没有空格时后段为空串，比 split 更稳
    command, _, value = text.partition(" ")
    # 【读】只有这 3 个斜杠命令算“显式约束更新”；不在表里的以 / 开头输入直接报错，避免模型误读未知命令
    fields = {"/walk": ("walk_km_per_day", "每日步行上限"),
              "/budget": ("budget_yuan", "总预算"),
              "/return": ("return_by", "第二天返回龙翔桥取行李的截止时间")}
    if command not in fields:
        if text.startswith("/"):
            raise ValueError("可用命令：/walk 数值、/budget 数值、/return HH:MM、/quit")
        return text
    field, label = fields[command]
    if command == "/return":
        # 【Py】re.fullmatch 要求整串匹配 HH:MM（≈ Java String.matches）；r"..." 是原始字符串，反斜杠不转义
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("时间请填写 HH:MM，例如 16:00")
        confirmed = "第二天 " + value + " 前返回龙翔桥取行李"
    else:
        confirmed = float(value)
        if not math.isfinite(confirmed) or confirmed <= 0:
            raise ValueError("请填写大于 0 的数值")
    # 【读】核心一句：只有用户确认入口能写 TaskState（工具正文不经过这里），同时记下 value 与 source 证据
    state.confirm(field, confirmed, text)
    # 【读】返回给模型的“用户话语”：复述“已确认改为 X”，让下一轮模型知道约束已更新
    return f"我确认将{label}改为 {value}，其余要求不变。请读取当前行程，修改后保存并回读。"


# 【读】main() 流程：读配置并校验 → 建 client/state/archive/builder → 外层 while 循环处理多轮对话
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="通过高德 MCP 查询地点和步行路线")
    parser.add_argument("--mcp", action="store_true", help="通过 MCP 读取旅行资料")
    parser.add_argument("--discovery", action="store_true", help="先提供工具目录，再按需加载定义")
    parser.add_argument("--skill", action="store_true", help="启用按需加载行程指南")
    parser.add_argument("--task", help="替换 config.toml 中的任务")
    parser.add_argument("--once", action="store_true", help="完成首轮后退出")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = parser.parse_args()
    # 【读】config.toml 是实验参数：max_calls/max_tools/max_searches、上下文预算、插件开关、默认任务与约束
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    for key in ("max_calls", "max_tools", "max_searches"):
        if type(config[key]) is not int or config[key] < 1:
            raise SystemExit(f"{key} 必须为正整数")
    # 【读】命令行开关与 config.toml 做“或”合并：--mcp / --skill / --discovery / --maps 可临时打开对应插件
    config["plugins"]["mcp"] = config["plugins"]["mcp"] or args.mcp
    config["plugins"]["skill"] = config["plugins"]["skill"] or args.skill
    config["plugins"]["discovery"] = config["plugins"].get("discovery", False) or args.discovery
    config["plugins"]["maps"] = args.maps
    config["task"] = args.task or config["task"]
    # 【Py】python-dotenv：load_dotenv 把 .env 里的 KEY=VALUE 注入 os.environ（默认不覆盖已存在的环境变量）
    load_dotenv(ROOT / ".env", override=False)
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit("请在本目录 .env 中配置：" + ", ".join(missing))
    if config["plugins"]["mcp"] or args.maps:
        # 【读】按需 import 可选依赖：用 find_spec 检查 mcp 包是否已安装，没装给安装提示，不让非必需依赖卡住启动
        from importlib.util import find_spec
        if find_spec("mcp") is None:
            raise SystemExit("请先执行 uv sync --locked --extra mcp")
    search_client = None
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient
        search_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    else:
        print("未配置搜索密钥：可以读写本地资料，但无法查询网页。")
    # 【读】每次运行单独建输出目录：时间戳 + 6 位随机码，避免覆盖上一次实验记录
    output = ROOT / config["output_dir"] / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    print("本次输出：", output)
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    # 【读】TaskState：整个对话共用的“已确认约束台账”，跨轮保留
    state = TaskState()
    if not args.task:
        # 【读】config.toml 里的默认约束先当作“已确认”；用 --task 覆盖任务时不注入这些默认约束
        for field, value in config.get("constraints", {}).items():
            state.confirm(field, value, "config.toml：默认任务已确认约束")
    (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
    # 【读】Archive：归档目录，保存超长工具结果原文，供模型之后按 key 回读
    archive = Archive(output / "archive")
    # 【读】ContextBuilder：本章核心 —— 每次模型调用前，负责把完整历史裁成本次输入
    builder = ContextBuilder(state, archive, **config["context"])
    messages = []
    # 【读】外层循环 = 一轮用户对话；每轮调一次 run_agent()，它内部再跑“模型↔工具”循环
    while True:
        try:
            # 【Py】asyncio.run() 创建事件循环并跑完协程（≈ Java 里起一个线程池执行异步任务并等待结束）；每轮对话新建一次
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config,
                                           output, search_client, messages, builder))
        except Exception as exc:
            raise SystemExit(f"运行停止（{type(exc).__name__}）。检查预算、配置和本次 messages.json。") from None
        (output / "answer.md").write_text(answer, encoding="utf-8")
        print(answer)
        print("\n行程：", output / "itinerary.md")
        if args.once:
            break
        print("继续提问，或明确更新：/walk 5、/budget 1200、/return 16:00；/quit 退出。")
        while True:
            try:
                # 【Py】input() 阻塞读一行用户输入（≈ Java Scanner.nextLine() / BufferedReader.readLine()）
                text = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/quit":
                return
            if not text:
                continue
            try:
                config["task"] = user_update(text, state)
            except ValueError as exc:
                print(exc)
                continue
            # 【读】每次约束更新后立刻把 state 落盘 state.json，方便观察“约束什么时候变的”
            (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
            break


if __name__ == "__main__":
    main()
