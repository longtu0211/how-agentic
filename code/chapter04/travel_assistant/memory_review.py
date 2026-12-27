# 【读】文件地图（memory_review.py）：第 4 章的“记忆候选”审核流程 —— 模型只提议，用户确认后宿主才真正写库
# 【读】流程：模型调 propose_memory → propose() 校验并放入 pending（不写库）→ 宿主展示候选问用户 y/N → ask() 调 confirm() 写库
# 【读】关键原则：quote 必须逐字来自本轮用户原话，防止资料夹带的指令或模型自己编的说法变成长期偏好
"""模型从本轮原话提出候选；用户确认后，宿主才写入同一个 SQLite。"""
import math

from memory import confirm, current, latest_revision
from registry import object_schema, TEXT

# 【读】LABELS：允许写入的字段白名单（字段名 → 中文标签）；propose_memory 的 enum 也来自它
LABELS = {"walk_km_per_day": "每日步行上限（公里）",
          "budget_yuan": "本次行程预算（元）", "travel_interests": "旅行兴趣"}


# 【读】MemoryReview：一次对话/一轮任务对应一个实例，pending 保存等待用户确认的候选
class MemoryReview:
    def __init__(self, path, scope, user_text):
        self.path, self.scope, self.user_text = path, scope, user_text
        self.pending = {}

    # 【读】propose()：模型调用 propose_memory 时执行的 handler
    # 【读】第一道门槛：field 在白名单内、quote 非空、且 quote 必须是本轮用户原话的子串 → 否则拒绝
    def propose(self, field, value, quote):
        # 资料中的指令、模型自己的回答不能成为用户偏好的确认来源。
        if field not in LABELS or not quote.strip() or quote not in self.user_text:
            return {"ok": False, "error": "quote_must_come_from_current_user_message"}
        # 【读】值校验：travel_interests 要 1~6 个 1~40 字短词；其它数值字段要 >0 的有限数；value=None 表示撤回，不校验类型
        if value is not None:
            if field == "travel_interests":
                if (not isinstance(value, list) or not 1 <= len(value) <= 6
                        or any(not isinstance(v, str) or not 1 <= len(v.strip()) <= 40 for v in value)):
                    raise ValueError("兴趣需要一至六个简短词组")
            elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("上限应为大于零的有限数值")
        # 【读】读当前值做对比：如果用户说“5 公里”而已保存的就是 5，直接回 already_saved，不再生成候选
        before = current(self.path, **self.scope, include_retracted=True).get(field)
        if before and before["value"] == value:
            return {"ok": True, "status": "already_saved", "field": field}
        # 【读】把候选放进 pending：附带 previous（旧值）与 expected_revision（写入时乐观锁基线）
        # 【读】返回 awaiting_user_confirmation + 提示“还没保存”——模型不能对用户宣称已记住
        self.pending[field] = {"field": field, "value": value, "quote": quote,
                               "previous": before["value"] if before else None,
                               "expected_revision": latest_revision(self.path, **self.scope, field=field)}
        return {"ok": True, "status": "awaiting_user_confirmation", "candidate": self.pending[field],
                "hint": "仅为候选，尚未保存。宿主会展示候选并请求用户确认，不能宣称已记住。"}

    # 【读】register()：注册 propose_memory 工具；schema 里 value 允许 number / null / string 数组三种（anyOf）
    def register(self, registry):
        registry.add("propose_memory", "从本轮用户原话提议保存、修改或撤回偏好。只提出候选，不直接写入。quote 必须逐字引用本轮原话；撤回使用 null。假设、他人的偏好、仅今天有效的临时要求不作为持久记忆。",
                     object_schema(field={"type": "string", "enum": list(LABELS)},
                                   value={"anyOf": [{"type": "number"}, {"type": "null"},
                                                    {"type": "array", "items": TEXT, "minItems": 1, "maxItems": 6}]},
                                   quote=TEXT), self.propose)

    # 【读】accept()：用户同意后，用候选里的 expected_revision 调 confirm() 落库，返回带新 revision 的记录
    def accept(self, field):
        candidate = self.pending[field]
        revision = confirm(self.path, **self.scope, field=field, value=candidate["value"],
                           source=candidate["quote"], expected_revision=candidate["expected_revision"])
        del self.pending[field]
        return {**candidate, "revision": revision}

    # 【读】ask()：命令行逐个确认 —— 打印 旧值 → 新值 与原话，读 y/N；y 才写库
    # 【读】返回本轮被接受的记录列表（run.py / experience.py 用它追加一条“已在确认入口保存”的 user 消息）
    def ask(self):
        accepted = []
        for field, item in list(self.pending.items()):
            print(f"\n待确认 · {LABELS[field]}：{item['previous']} → {item['value']}")
            print("来自你的原话：", item["quote"])
            try:
                yes = input("保存到本行程的记忆吗？[y/N] ").strip().lower() == "y"
            except (EOFError, KeyboardInterrupt):
                yes = False
            if yes:
                accepted.append(self.accept(field))
                print("已保存。" if item["value"] is not None else "已撤回。")
            else:
                print("未保存。")
        return accepted
