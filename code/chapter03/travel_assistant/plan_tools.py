# 【读】文件地图（plan_tools.py）：行程文件读写工具 read_plan / save_plan —— 带版本号的乐观锁，防并发覆盖
# 【读】核心机制：文件内容的 sha256 当作 version；save_plan 必须带上你读到的 expected_version，不一致返回 version_conflict
# 【读】写入方式：先写临时文件再 os.replace 原子替换，不会留下写了一半的文件
"""只操作本次运行的行程文件；写入前检查内容版本。"""
import hashlib
import os
from pathlib import Path
import tempfile
from threading import Lock

from registry import object_schema, TEXT


# 【读】闭包工厂：把 output 目录和线程锁封装进工具函数，对外只注册 read_plan / save_plan
def register_plan_tools(registry, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 【Py】threading.Lock：互斥锁（≈ Java synchronized / ReentrantLock），保证同一时刻只有一个读写
    lock = Lock()

    # 【读】白名单：只允许操作 itinerary.md，拒绝符号链接（防目录穿越）
    def path_for(name):
        if name != "itinerary.md":
            raise ValueError("本次仅操作 itinerary.md")
        path = output / name
        if path.is_symlink():
            raise ValueError("不能操作符号链接")
        return path

    # 【读】返回当前文件快照：不存在 → version="missing"；存在 → version=内容 sha256，text=全文
    def snapshot(path):
        if not path.exists():
            return {"ok": True, "exists": False, "version": "missing", "text": ""}
        content = path.read_bytes()
        return {"ok": True, "exists": True,
                "version": hashlib.sha256(content).hexdigest(),
                "text": content.decode("utf-8")}

    # 【读】read_plan 工具：加锁取快照，返回 {ok, exists, version, text}
    def read_plan(name):
        with lock:
            return snapshot(path_for(name))

    # 【读】save_plan 工具：乐观锁写入 —— 先校验版本，再原子替换
    def save_plan(name, text, expected_version):
        path = path_for(name)
        with lock:
            current = snapshot(path)
            # 【读】版本比对：传入的 expected_version 必须等于当前文件 sha256，否则返回 version_conflict，要求先重新读取
            if current["version"] != expected_version:
                return {"ok": False, "error": "version_conflict",
                        "message": "行程已变化，请重新读取后修改。"}
            # 先完整写入临时文件，再替换目标，避免留下半个文件。
            temporary = None
            try:
                # 【读】原子替换：NamedTemporaryFile 写完整内容 → os.replace 换名（同一目录内原子操作，失败清理临时文件）
                with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(text.encode("utf-8"))
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    # 【Py】Path.unlink(missing_ok=True)：文件不存在也不报错（Python 3.8+）
                    temporary.unlink(missing_ok=True)
            return {"ok": True, "name": name, "version": snapshot(path)["version"]}

    # 【读】注册两个工具：name 用 enum 限定 itinerary.md；save 需要 name/text/expected_version 三个参数
    name_schema = {"type": "string", "enum": ["itinerary.md"]}
    registry.add("read_plan", "读取本次行程及内容版本；不存在时版本为 missing。",
                 object_schema(name=name_schema), read_plan)
    registry.add("save_plan", "保存本次行程。先读取版本，再传 expected_version；新建传 missing。",
                 object_schema(name=name_schema, text=TEXT, expected_version=TEXT), save_plan)
