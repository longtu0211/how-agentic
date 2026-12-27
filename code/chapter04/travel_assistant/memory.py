# 【读】文件地图（memory.py）：第 4 章持久记忆层 —— SQLite 中的偏好表，带版本号与有效时间区间
# 【读】表 preferences 主键 (user_id, task_id, field, revision)：每次确认插入新版本行，不改旧行
# 【读】三个核心操作：current() 按时间选当前有效值；confirm() 乐观锁写新版本；build_with_memory() 把记忆注入本轮输入
# 【读】读法：先看 database() 建表，再看 current() 的选行规则和 confirm() 的版本校验
"""保存用户明确确认的偏好；用范围和版本选择当前记录。"""
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from context import TaskState, ContextBuilder
from registry import object_schema


# 【读】database()：上下文管理器，负责建目录 / 连库 / 建表，with 结束自动 commit 并关闭连接
# 【Java】≈ try-with-resources 包住 Connection；@contextmanager 装饰器把生成器函数变成 with 可用的上下文
# 【Py】@contextmanager：yield 之前是 __enter__，yield 之后是 __exit__
@contextmanager
def database(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # 【读】SQLite 连接；row_factory = sqlite3.Row 让查询结果可以像字典一样按列名取值
    # 【读】建表字段：user_id / task_id / field / revision / value / source / recorded_at / valid_from / valid_until
    # 【读】value 存 JSON 文本；NULL 表示该版本是“撤回”（用户删掉了这条偏好）
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("""CREATE TABLE IF NOT EXISTS preferences (
            user_id TEXT, task_id TEXT, field TEXT, revision INTEGER,
            value TEXT, source TEXT, recorded_at TEXT, valid_from TEXT, valid_until TEXT,
            PRIMARY KEY(user_id, task_id, field, revision))""")
        connection.commit()
        # 【读】with connection: 自动提交/回滚；finally 保证连接关闭（异常时也关）
        with connection:
            yield connection
    finally:
        connection.close()


# 【读】timestamp()：把任意时间字符串规范成带时区的 UTC ISO 字符串；不传则取当前时间
# 【坑】naive datetime（不带时区）无法与带时区的时间比较，所以这里强制要求带时区
def timestamp(value=None):
    instant = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("时间必须包含时区，例如 2026-12-01T09:00:00+08:00")
    return instant.astimezone(timezone.utc).isoformat()


# 【读】latest_revision()：查某字段当前最大版本号（没有记录时返回 0）——写入时的乐观锁基线
def latest_revision(path, user_id, task_id, field):
    # 写入版本看全部记录，不使用某个有效时刻选中的历史版本。
    with database(path) as db:
        return db.execute("""SELECT COALESCE(MAX(revision), 0) FROM preferences
            WHERE user_id=? AND task_id=? AND field=?""", (user_id, task_id, field)).fetchone()[0]


# 【读】current()：按指定时刻 at（默认现在）选出每个字段“当时有效”的那条记录
# 【读】选行规则：valid_from <= at < valid_until（valid_until 为空表示永久）；同一字段取 valid_from 最新、再按 revision 最大
def current(path, user_id, task_id, include_retracted=False, at=None):
    at = timestamp(at)
    with database(path) as db:
        # 【读】SQL 先按 valid_from、revision 倒序排好；Python 里用 setdefault 取每组第一条（= 最新有效版本）
        # 【坑】时间字符串按 ISO 格式字典序比较有效，前提是都统一为 UTC（timestamp() 已规范化）
        rows = db.execute("""SELECT p.* FROM preferences p
            WHERE user_id=? AND task_id=? AND valid_from<=?
              AND (valid_until IS NULL OR ?<valid_until)
            ORDER BY field, valid_from DESC, revision DESC""", (user_id, task_id, at, at)).fetchall()
    # 【读】value JSON 反序列化；include_retracted=False 时过滤 value is None 的撤回记录
    # 【坑】“先选版本再过滤撤回”：不能先过滤再选，否则会把更旧的已撤回前值重新选出来
    selected = {}
    for row in rows:
        selected.setdefault(row["field"], {**dict(row), "value": json.loads(row["value"])})
    # 先选择版本再过滤撤回，不能让被撤回的旧值重新浮现。
    return {key: item for key, item in selected.items() if include_retracted or item["value"] is not None}


# 【读】confirm()：唯一写入口，只有用户明确入口（run.py --remember/--forget、memory_review.accept）会调用；模型工具没有写权限
# 【读】value=None 表示撤回该字段；expected_revision 是调用方读到的当前版本，防并发覆盖
def confirm(path, user_id, task_id, field, value, source, expected_revision,
            valid_from=None, valid_until=None):
    # 只有明确的用户入口调用；模型工具没有写权限。None 表示撤回。
    # 【读】参数校验：user_id / task_id / field / source 必须是非空字符串
    if not all(isinstance(x, str) and x.strip() for x in (user_id, task_id, field, source)):
        raise ValueError("用户、任务、字段和来源不能为空")
    # 【读】序列化 value；recorded_at 是写入时刻；valid_from 默认现在；valid_until 默认 None（永久）
    # 【坑】allow_nan=False：拒绝 NaN/Infinity，避免 JSON 里出现非法数值
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
    recorded_at = timestamp()
    valid_from = timestamp(valid_from) if valid_from else recorded_at
    valid_until = timestamp(valid_until) if valid_until else None
    if valid_until is not None and valid_until <= valid_from:
        raise ValueError("有效区间的结束必须晚于开始")
    # 【读】事务写入：BEGIN IMMEDIATE 拿写锁 → 读当前最大 revision → 与 expected_revision 不一致则报错（说明别人先改了）→ 插入 revision+1 新行
    # 【Java】≈ 乐观锁 / 版本号更新（UPDATE ... WHERE version = ?）
    # 【读】返回新版本号
    with database(path) as db:
        db.execute("BEGIN IMMEDIATE")
        revision = db.execute("""SELECT COALESCE(MAX(revision), 0) FROM preferences
            WHERE user_id=? AND task_id=? AND field=?""", (user_id, task_id, field)).fetchone()[0]
        if revision != expected_revision:
            raise ValueError("偏好版本已变化，请回读后再确认")
        db.execute("INSERT INTO preferences VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (user_id, task_id, field, revision + 1, serialized, source,
                    recorded_at, valid_from, valid_until))
    return revision + 1


# 【读】register_memory()：注册 read_memory 工具；scope（user_id / task_id）在注册时闭包绑定，模型不能改
def register_memory(registry, path, user_id, task_id, at=None):
    # 范围由宿主绑定，模型不能更换用户或行程。
    # 【读】read_memory 返回当前有效偏好（不含撤回项）；at 参数用于实验里模拟“过去某个时刻看到的记忆”
    registry.add("read_memory", "读取本用户在当前行程中已确认、仍有效的偏好及其来源。",
                 object_schema(), lambda: {"ok": True, "records": current(path, user_id, task_id, at=at)})


# 【读】build_with_memory()：把“已保存偏好”合进本轮输入的构建流程
# 【读】三步：① 读出偏好重建 TaskState，再叠加上本轮 state（本轮优先）② 历史里 read_memory 的旧结果改写成最新视图 ③ 调 ContextBuilder 按预算裁剪
def build_with_memory(builder, messages, tools, path, user_id, task_id, at=None):
    # 【读】include_retracted=True：撤回了的字段也要进 TaskState（value=None），让模型知道“这条限制已被取消”，不再从旧消息里捡回来
    # 【读】origin/revision 只是附带来源标记，方便排查
    state = TaskState()
    records = current(path, user_id, task_id, include_retracted=True, at=at)
    for field, record in records.items():
        # 撤回也要进入当前状态，避免旧工具结果继续充当有效偏好。
        state.confirm(field, record["value"], record["source"])
        state.values[field]["origin"] = "saved_memory"
        state.values[field]["revision"] = record["revision"]
    # 本轮明确要求覆盖历史偏好，但不回写长期存储。
    # 【读】本轮 TaskState 覆盖已保存偏好：用户刚说的话 > 长期保存的记忆；但不会自动写回数据库
    state.values.update(builder.state.values)
    # 保存完整历史，但本次输入中的旧读取结果必须使用当前视图。
    # 【读】deepcopy 完整历史后，把历史里 read_memory 的 tool 结果全部替换成当前 records：旧轮读到的旧记忆不应再影响本轮模型
    view = copy.deepcopy(messages)
    calls = {}
    for message in view:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = call["function"]["name"]
        if message["role"] == "tool" and calls.get(message.get("tool_call_id")) == "read_memory":
            message["content"] = json.dumps({"ok": True, "records": records}, ensure_ascii=False)
    # 【读】新建一个 ContextBuilder 复用原 archive 和 limit（reserve=0）再 build：因为 TaskState 已换成“记忆+本轮”合并版，预算裁剪要基于新内容重算
    view_builder = ContextBuilder(state, builder.archive, builder.limit, reserve_tokens=0)
    return view_builder.build(view, tools)
