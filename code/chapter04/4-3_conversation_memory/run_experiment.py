# 【读】文件地图（4-3 实验）：复用 experience.main() 的 memory 模式，并默认使用 rerank 检索
"""复用完整助手，运行对话记忆实验。"""
from pathlib import Path
import sys

APP = Path(__file__).resolve().parents[1] / "travel_assistant"
sys.path.insert(0, str(APP))
from experience import main

if __name__ == "__main__":
    # 【读】没显式传 --retrieval 时默认补上 rerank（沿用实验 4-1 的融合+重排）；用户显式传了就尊重用户
    # 沿用实验 4-1 的融合与重排；仍可显式换回其他方法比较。
    if not any(arg == "--retrieval" or arg.startswith("--retrieval=") for arg in sys.argv):
        sys.argv.extend(["--retrieval", "rerank"])
    # 【读】同样用 sys.argv.insert(1, "memory") 插入子命令 —— 必须有这一行才能进入 memory 模式
    sys.argv.insert(1, "memory")
    main()
