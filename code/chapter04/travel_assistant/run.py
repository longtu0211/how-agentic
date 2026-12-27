# 【读】文件地图（run.py）：第 4 章 travel_assistant 入口 —— 在第 3 章对话循环上加入本地资料检索与持久记忆
# 【读】相比第 3 章多了：--knowledge / --memory / --retrieval / --knowledge-dir / --memory-path / --memory-at / --remember / --forget 等开关
# 【读】一次性入口：--remember / --forget 直接写 SQLite，不调模型；否则进入对话循环，每轮调 run_agent()
# 【读】读法：先看 user_update()，再看 main() 的参数合并与 --remember 分支，最后看对话循环里 memory_review 确认入口
"""在同一循环上组合检索和记忆；--remember 保存明确确认的要求。"""
import argparse
import asyncio
from datetime import datetime
import os
import json
import math
import re
from pathlib import Path
# 【Py】tomllib：Python 3.11+ 标准库，读 TOML（≈ Java 用 Properties/YAML 读配置）
import tomllib
import uuid

from dotenv import load_dotenv

from harness import run_agent
from context import Archive, ContextBuilder, TaskState
from model_client import ChatCompletionsClient

# 【Py】Path(__file__).resolve().parent = 当前文件所在目录（≈ Java Paths.get("").toAbsolutePath()）
ROOT = Path(__file__).resolve().parent


# 【读】user_update()：解析 /walk /budget /return 三种命令 → 写 TaskState → 返回一句“我确认…”的 user 消息；其它文本原样返回
# 【读】第 4 章与第 3 章相同：只有这个用户入口能写 TaskState，工具正文永远进不来
def user_update(text, state):
    # 【读】命令表：命令 → (字段名, 中文标签)
    # 【Py】str.partition(" ") 按第一个空格拆成三段；无空格时后段为空串，不会抛异常
    command, _, value = text.partition(" ")
    fields = {"/walk": ("walk_km_per_day", "每日步行上限"),
              "/budget": ("budget_yuan", "总预算"),
              "/return": ("return_by", "第二天返回龙翔桥取行李的截止时间")}
    # 【读】不是已知命令：若以 / 开头 → 报错提示可用命令；否则当普通用户文本原样返回
    if command not in fields:
        if text.startswith("/"):
            raise ValueError("可用命令：/walk 数值、/budget 数值、/return HH:MM、/quit")
        return text
    field, label = fields[command]
    # 【读】/return 校验 HH:MM 格式并拼成“第二天 HH:MM 前返回…”；其余两个必须是 >0 的有限数
    # 【Py】re.fullmatch = 整串匹配（≈ Java String.matches）；math.isfinite 排除 inf/nan
    if command == "/return":
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("时间请填写 HH:MM，例如 16:00")
        confirmed = "第二天 " + value + " 前返回龙翔桥取行李"
    else:
        confirmed = float(value)
        if not math.isfinite(confirmed) or confirmed <= 0:
            raise ValueError("请填写大于 0 的数值")
    # 【读】写入 TaskState（value + source）并返回给模型看的“用户确认语”
    state.confirm(field, confirmed, text)
    return f"我确认将{label}改为 {value}，其余要求不变。请读取当前行程，修改后保存并回读。"


# 【读】main()：解析参数 → 读 config.toml 并合并命令行开关 → 处理 --remember/--forget（不调模型）→ 初始化输出目录、client、state、archive、builder → 对话循环
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", action="store_true", help="通过高德 MCP 查询地点和步行路线")
    parser.add_argument("--mcp", action="store_true", help="通过 MCP 读取旅行资料")
    parser.add_argument("--discovery", action="store_true", help="先提供工具目录，再按需加载定义")
    parser.add_argument("--skill", action="store_true", help="启用按需加载行程指南")
    parser.add_argument("--knowledge", action="store_true", help="加入本地资料检索与回读")
    parser.add_argument("--memory", action="store_true", help="读取本用户、本行程的已确认偏好")
    # 【读】--retrieval：选择 search_knowledge 内部用哪种排序器；指定了会自动开启 --knowledge
    parser.add_argument("--retrieval", choices=["lexical", "dense", "hybrid", "rerank"], help="选择同一个检索工具使用的排序方法")
    # 【读】--knowledge-dir / --memory-path：指向实验生成的副本，方便做对照实验；--memory-at 按时间点读取偏好（带时区的 ISO 时间）
    # 【读】--valid-from / --valid-until：本次保存的偏好生效区间（默认现在起永久）
    parser.add_argument("--knowledge-dir", type=Path, help="使用另一份资料目录，例如实验生成的副本")
    parser.add_argument("--memory-path", type=Path, help="使用另一份偏好数据库，例如实验生成的数据库")
    parser.add_argument("--memory-at", help="按指定的有效时间读取偏好，ISO 时间须带时区")
    parser.add_argument("--valid-from", help="本次保存的偏好从何时生效，默认现在")
    parser.add_argument("--valid-until", help="本次保存的偏好何时失效，默认持续有效")
    # 【读】--remember / --forget：用户显式确认入口，直接写记忆库，不调用模型（模型无权写记忆，只有这里能写）
    parser.add_argument("--remember", help='保存确认，例如 --remember "/walk 5"，无需模型')
    parser.add_argument("--forget", choices=["walk_km_per_day", "budget_yuan", "return_by", "travel_interests"], help="撤回一个已保存字段，无需模型")
    parser.add_argument("--task", help="替换 config.toml 中的任务")
    parser.add_argument("--once", action="store_true", help="完成首轮后退出")
    # 【读】读 config.toml；max_calls / max_tools / max_searches 在下一行做类型与范围校验
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    # 【读】配置值必须是正整数，否则直接退出（fail fast）
    for key in ("max_calls", "max_tools", "max_searches"):
        if type(config[key]) is not int or config[key] < 1:
            raise SystemExit(f"{key} 必须为正整数")
    # 【读】命令行开关与 config.toml 做“或”合并：任一为 True 即开启对应插件
    config["plugins"]["maps"] = config["plugins"].get("maps", False) or args.maps
    config["plugins"]["mcp"] = config["plugins"]["mcp"] or args.mcp
    config["plugins"]["skill"] = config["plugins"]["skill"] or args.skill
    config["plugins"]["discovery"] = config["plugins"].get("discovery", False) or args.discovery
    config["plugins"]["knowledge"] = config["plugins"]["knowledge"] or args.knowledge
    config["plugins"]["memory"] = config["plugins"]["memory"] or args.memory
    # 【读】--retrieval 会覆盖 config 里的 retrieval.mode，并强制打开 knowledge 插件
    if args.retrieval:
        config.setdefault("retrieval", {})["mode"] = args.retrieval
        config["plugins"]["knowledge"] = True
    # 【读】--memory-at：把用户输入的时间（须带时区）转成 UTC 规范串，并强制打开 memory 插件
    if args.memory_at:
        from memory import timestamp
        config["memory_at"] = timestamp(args.memory_at)
        config["plugins"]["memory"] = True
    # 【读】生效区间参数必须和 --remember/--forget 一起用，否则无意义报错
    if (args.valid_from or args.valid_until) and not (args.remember or args.forget):
        raise SystemExit("有效区间需与 --remember 或 --forget 一起使用")
    # 【读】把配置里的相对路径拼成相对项目根目录的绝对路径；命令行传的路径直接 resolve 并覆盖
    config["knowledge_dir"] = ROOT / config["knowledge_dir"]
    config["memory_path"] = ROOT / config["memory_path"]
    if args.knowledge_dir:
        config["knowledge_dir"] = args.knowledge_dir.resolve()
        config["plugins"]["knowledge"] = True
    if args.memory_path:
        config["memory_path"] = args.memory_path.resolve()
        config["plugins"]["memory"] = True
    # 【读】--remember / --forget 分支：纯用户入口，绕过模型和对话循环
    if args.remember or args.forget:
        from memory import latest_revision, confirm
        # 【读】一次只能保存或撤回一个字段（避免半成功）
        if args.remember and args.forget:
            raise SystemExit("一次只保存或撤回一个字段")
        # 【读】--remember：复用 user_update() 解析命令得到 field/value/source，必须恰好解析出一个字段
        # 【读】source 直接存用户原始命令（如 "/walk 5"），作为该偏好来源证据
        if args.remember:
            confirmed = TaskState()
            try:
                user_update(args.remember, confirmed)
            except ValueError as exc:
                raise SystemExit(str(exc)) from None
            if len(confirmed.values) != 1:
                raise SystemExit("请使用 /walk、/budget 或 /return 明确确认一个值")
            field, record = next(iter(confirmed.values.items()))
            value, source = record["value"], args.remember
        # 【读】--forget：value=None 表示撤回；source 记“用户撤回字段：…”
        else:
            field, value, source = args.forget, None, "用户撤回字段：" + args.forget
        # 【读】先查当前最大 revision 作为 expected_revision，再 confirm() 写新版本；成功打印新版本号后 return（不进入对话）
        expected = latest_revision(config["memory_path"], **config["scope"], field=field)
        revision = confirm(config["memory_path"], **config["scope"], field=field,
                           value=value, source=source, expected_revision=expected,
                           valid_from=args.valid_from, valid_until=args.valid_until)
        print(f"已{'撤回' if value is None else '保存'} {field}，版本 {revision}。")
        return
    # 【读】默认任务：knowledge 打开时优先用 config 的 knowledge_task（实验题面），否则用 config 的 task；--task 可覆盖
    default_task = config.get("knowledge_task", config["task"]) if config["plugins"]["knowledge"] else config["task"]
    config["task"] = args.task or default_task
    # 【读】加载 .env 并检查 BOOK_BASE_URL / BOOK_API_KEY / BOOK_MODEL 三个必填环境变量
    load_dotenv(ROOT / ".env", override=False)
    required = ("BOOK_BASE_URL", "BOOK_API_KEY", "BOOK_MODEL")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise SystemExit("请在本目录 .env 中配置：" + ", ".join(missing))
    # 【读】启用 mcp 或 maps 时必须已安装 mcp 包（用 find_spec 探测，不 import 也能判断）
    if config["plugins"]["mcp"] or config["plugins"].get("maps"):
        from importlib.util import find_spec
        if find_spec("mcp") is None:
            raise SystemExit("请先执行 uv sync --locked --extra mcp")
    # 【读】Tavily 搜索客户端是可选的：有 key 才建；没有就提示“无法查网页”，本地资料功能不受影响
    search_client = None
    if os.getenv("TAVILY_API_KEY"):
        from tavily import TavilyClient
        search_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    else:
        print("未配置搜索密钥：可以读写本地资料，但无法查询网页。")
    # 【读】每次运行新建独立输出目录（时间戳 + 随机码）；messages 等运行记录始终写在这里
    output = ROOT / config["output_dir"] / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    print("本次输出：", output)
    # 【读】client 调模型；state 是本轮对话的“已确认约束台账”（不跨进程持久化，持久化的是 memory.sqlite）
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    state = TaskState()
    # 【读】默认任务时把 config.toml 的 constraints 预填进 TaskState 并落盘 state.json；用 --task 覆盖任务时不注入默认约束
    if not args.task:
        for field, value in config.get("constraints", {}).items():
            state.confirm(field, value, "config.toml：默认任务已确认约束")
    (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
    # 【读】Archive 存档长工具结果；ContextBuilder 负责每次调模型前按预算裁剪上下文
    archive = Archive(output / "archive")
    builder = ContextBuilder(state, archive, **config["context"])
    # 【读】messages：跨轮保留的完整对话历史（system + 所有历史轮 + 工具调用与结果）
    messages = []
    while True:
        # 【读】每轮对话新建一个 MemoryReview：本轮的 propose_memory 候选只属于本轮，确认入口在下面
        review = None
        if config["plugins"]["memory"]:
            from memory_review import MemoryReview
            review = MemoryReview(config["memory_path"], config["scope"], config["task"])
        # 【读】run_agent() 跑“一轮用户任务”：内部是模型↔工具循环，返回最终回答；异常统一转成 SystemExit
        # 【Py】asyncio.run 创建并运行事件循环，直到协程结束（≈ Java 提交线程池并 get()）
        try:
            answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config,
                                           output, search_client, messages, builder, memory_review=review))
        except Exception as exc:
            raise SystemExit(f"运行停止（{type(exc).__name__}）。检查预算、配置和本次 messages.json。") from None
        # 【读】把回答写进 answer.md 并打印
        (output / "answer.md").write_text(answer, encoding="utf-8")
        print(answer)
        print("\n回答：", output / "answer.md")
        # 【读】本轮若模型提出了记忆候选（review.pending 非空）：--once 只打印候选（不确认不保存）；否则 review.ask() 逐个问用户
        # 【读】被接受（写入成功）的条目从 TaskState 里 pop 掉，并追加一条 user 消息告知模型“已在确认入口保存”
        if review and review.pending:
            if args.once:
                print("以下候选尚未保存；去掉 --once 可逐项确认：")
                print(json.dumps(list(review.pending.values()), ensure_ascii=False, indent=2))
            else:
                accepted = review.ask()
                for item in accepted:
                    state.values.pop(item["field"], None)
                if accepted:
                    messages.append({"role": "user", "content": "我已在确认入口保存以下偏好：" +
                                     json.dumps(accepted, ensure_ascii=False)})
        # 【读】如果模型保存了行程（itinerary.md），提示路径；--once 跑完一轮就退出
        if (output / "itinerary.md").exists():
            print("行程：", output / "itinerary.md")
        if args.once:
            break
        # 【读】内层 while：读取下一条用户输入 —— /quit 退出；/memory 打印当前偏好（含撤回）；/new 清空会话（历史 + 当前 TaskState）但保留已保存记忆
        print("继续聊天；/memory 查看已保存偏好；/new 新会话；/quit 退出。/walk 等命令只改当前任务。")
        while True:
            try:
                text = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if text == "/quit":
                return
            if not text:
                continue
            if text == "/memory":
                from memory import current
                print(json.dumps(current(config["memory_path"], **config["scope"], include_retracted=True), ensure_ascii=False, indent=2))
                continue
            if text == "/new":
                messages.clear()
                state.values.clear()
                print("已开始新会话。对话历史已清空，已确认记忆仍保留。")
                continue
            # 【读】普通输入或 /walk 等命令走 user_update()：解析成功就替换 config["task"] 作为新一轮任务，并更新 state.json；解析失败打印错误继续等输入
            try:
                config["task"] = user_update(text, state)
            except ValueError as exc:
                print(exc)
                continue
            (output / "state.json").write_text(json.dumps(state.values, ensure_ascii=False, indent=2), encoding="utf-8")
            break


if __name__ == "__main__":
    main()
