# 【读】文件地图（4-2 实验）：只做一件事 —— 复用 travel_assistant 的 experience.main()，在 argv 里插入 "rag" 模式
# 【读】理由：有依据的回答实验就是同一个助手跑 RAG 场景，不需要另写一套
"""复用完整助手，运行有依据的回答实验。"""
from pathlib import Path
import sys

# 【读】把 travel_assistant 加进 sys.path，直接 import experience
APP = Path(__file__).resolve().parents[1] / "travel_assistant"
sys.path.insert(0, str(APP))
from experience import main

# 【读】sys.argv.insert(1, "rag")：模拟用户在命令行输入 `python run_experiment.py rag ...`
# 【Py】sys.argv 是命令行参数列表；argv[0] 是脚本名，插在 1 号位就是子命令位置
if __name__ == "__main__":
    sys.argv.insert(1, "rag")
    main()
