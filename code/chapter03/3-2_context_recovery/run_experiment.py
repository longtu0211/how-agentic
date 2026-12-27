# 【读】文件地图（3-2 run_experiment.py）：上下文恢复实验 —— 先真实跑完 3 轮多轮对话，再把同一份历史交给“宽预算/紧预算”各续一次，对比保留了什么
# 【读】依赖真实模型 + 高德 MCP（需要 travel_assistant/.env 的 4 个 key）
# 【读】主流程：ROUNDS 三轮对话 → 两个预算分支续写 FINAL → 输出 comparison.json + experience.html
# 【读】这是 4 个实验里唯一真实调用模型和地图服务的脚本，约 85 行
"""先完成真实多轮行程，再在两种输入预算下继续同一个修改任务。"""
import argparse
import asyncio
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import tomllib
import uuid

# 【读】复用 travel_assistant 的代码：把它的目录加进 sys.path 再 import（≈ Java classpath 里追加目录后 Class.forName）
APP = Path(__file__).resolve().parents[1] / "travel_assistant"
sys.path.insert(0, str(APP))
from dotenv import load_dotenv
from harness import run_agent
from model_client import ChatCompletionsClient
from context import Archive, ContextBuilder, TaskState
from experience_report import write_report, error_kind

# 【读】三轮预设用户任务：① 查路线 ② 改为每天步行上限 3 公里 ③ 确认 16:00 前返回龙翔桥
ROUNDS = [
    "我从杭州龙翔桥地铁站出发，想按顺序去断桥残雪、平湖秋月，最后回龙翔桥。请用地图查询准确地点和逐段步行路线，列出距离与估计时间。保存 itinerary.md 并回读。只用地图和文件工具，不读取 A.md、B.md，不查网页。",
    "同行者不适合久走，我确认总步行上限改为三公里，保留断桥，其他地点可以删减。读取已有行程，查证调整后的路线，注明哪些内部步行没有计入。保存并回读。",
    "现在我确认下午四点前要回到龙翔桥。按现有路线，给出包括参观停留的时间安排。地图时间只是估计，要留余量。保存并回读，其余要求不变。",
]
FINAL = "把最终行程整理为出发、参观、返回三个部分，保留最新步行上限与返回时间。需要时读取现有文件或归档，不能重新编造距离。保存 itinerary.md 并回读，解释这次保留了哪些要求。"

# 【读】实验主流程：准备对话 → 3 轮真实对话写入 messages → 分别用宽/紧预算续写 FINAL
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=12000, help="较紧组输入预算，使用统一参考分词口径")
    parser.add_argument("--wide-budget", type=int, default=28000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # 【读】参数校验：1000 <= budget < wide_budget，保证紧预算确实比宽预算紧
    if not 1000 <= args.budget < args.wide_budget:
        parser.error("预算应满足 1000 <= budget < wide-budget")
    load_dotenv(APP / ".env", override=False)
    # 【读】必须配齐 4 个环境变量，否则直接退出
    required = ["AMAP_API_KEY", "BOOK_BASE_URL", "BOOK_MODEL", "BOOK_API_KEY"]
    if any(not os.getenv(k) for k in required):
        raise SystemExit("请配置 travel_assistant/.env；地图 Key 申请见该目录的地图服务配置.md。")
    # 【读】输出目录：runs/时间戳-短码；conversation/ 存完整对话的准备阶段产物
    output = args.output or Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + '-' + uuid.uuid4().hex[:6])
    output.mkdir(parents=True, exist_ok=False)
    prepared = output / "conversation"; prepared.mkdir()
    config = tomllib.loads((APP / "config.toml").read_text("utf-8"))
    config.update(max_calls=20, max_tools=32)
    config["plugins"].update(maps=True, mcp=False, skill=True, discovery=False)
    state = TaskState(); messages = []; panels = []
    # 【读】阶段 1 用一个宽预算 ContextBuilder（wide_budget+4000，预留 4000）跑完准备对话
    builder = ContextBuilder(state, Archive(prepared / "archive"), args.wide_budget+4000, 4000)
    client = ChatCompletionsClient(os.environ["BOOK_API_KEY"], os.environ["BOOK_BASE_URL"])
    # 【读】阶段 1：逐轮跑真实对话；每轮把任务设为 ROUNDS[i] 并调 run_agent 调模型+地图工具
    for index, task in enumerate(ROUNDS):
        # 【读】模拟用户在对话中确认约束：第 2 轮确认步行 3 公里、第 3 轮确认 16:00 返回（直接写进 TaskState）
        if index == 1: state.confirm("walk_km_per_day", 3, task)
        if index == 2: state.confirm("return_by", "当日 16:00 前返回龙翔桥", task)
        config["task"] = task
        try: answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config, prepared, None, messages, builder))
        except Exception as exc:
            panels.append({"title": "对话未完成", "text": "本轮停止，不能作为完成样例。", "details": {"error": error_kind(exc), "round": index+1}})
            write_report(output, "多轮行程与上下文", panels)
            raise SystemExit("准备对话停止，已保留实际交互。") from None
        # 【读】助手必须真的保存了 itinerary.md，后续比较才有素材；否则停止实验
        plan = prepared / "itinerary.md"
        if not plan.exists(): raise SystemExit("助手没有保存行程，本轮不能进入后续比较。")
        snapshot = plan.read_text("utf-8")
        # 【读】保存每轮结束时的行程快照 turn-N.md，并记录 user 任务 / answer / 行程到报告 panels
        (prepared / f"turn-{index+1}.md").write_text(snapshot, encoding="utf-8")
        panels.append({"title": f"第 {index+1} 轮", "text": snapshot, "details": {"request": task, "answer": answer}})
        write_report(output, "多轮行程与上下文", panels)
    # 【读】阶段 2：对同一问 FINAL，分别用宽预算和紧预算各跑一次，看历史被压缩/丢弃后保留了哪些约束
    for label, budget in [("较宽输入预算", args.wide_budget), ("较紧输入预算", args.budget)]:
        folder = output / str(budget); folder.mkdir()
        shutil.copy2(prepared / "itinerary.md", folder / "itinerary.md")
        shutil.copytree(prepared / "archive", folder / "archive", dirs_exist_ok=True)
        # 【读】每个预算分支都：深拷贝 state + 新建 ContextBuilder，并复制行程与归档目录（两分支互不影响）
        branch = ContextBuilder(copy.deepcopy(state), Archive(folder / "archive"), budget+4000, 4000)
        config["task"] = FINAL; history = copy.deepcopy(messages); error = None
        # 【读】同一段历史深拷贝后交给 run_agent；错误不抛出而是记进 error（对比实验要保留证据）
        try: answer = asyncio.run(run_agent(client, os.environ["BOOK_MODEL"], config, folder, None, history, branch))
        except Exception as exc: answer = "本组未完成。"; error = error_kind(exc)
        requests = folder / "requests.jsonl"
        submitted = [json.loads(line) for line in requests.read_text("utf-8").splitlines()] if requests.exists() else []
        # 【读】记录每组结果：修改后的行程、模型回答、实际提交的请求 requests.jsonl、错误类型
        panels.append({"title": label, "text": (folder / "itinerary.md").read_text("utf-8"),
                       "note": ("运行停止，以下可能仍是修改前的行程："+error) if error else "检查三公里、16:00 返回要求与实际路线依据。",
                       "details": {"answer": answer, "input_budget": budget, "state": state.values,
                                   "requests": submitted, "messages": history, "error": error}})
        write_report(output, "同一行程，两种输入预算", panels)
    # 【读】所有分支结果写 comparison.json，并生成 experience.html，便于并排查看
    (output / "comparison.json").write_text(json.dumps(panels, ensure_ascii=False, indent=2), encoding="utf-8")
    print("打开结果页：", output / "experience.html")
    print("检查真实提交的输入；若两组没有删减差异，可调小预算，不预设效果。")
    # 【读】任一组出错 → 退出码 1，提示实验未完整完成
    if any(p.get("details", {}).get("error") for p in panels): raise SystemExit(1)

if __name__ == "__main__": main()
