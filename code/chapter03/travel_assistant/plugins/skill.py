# 【读】文件地图（plugins/skill.py）：“技能”按需加载 —— 把 SKILL.md 当资料由模型主动读取，而不是整篇塞进系统提示
# 【读】省上下文：系统提示只加一句“有 travel-plan 可用”；模型需要时调 load_skill 才拿到完整指导
"""按需读取一个随项目提供的 Skill；不自动执行其中的文字。"""
from pathlib import Path

from registry import object_schema


# 【读】技能文件路径固定为 plugins/skills/travel-plan/SKILL.md
def register_skill(registry):
    skill = Path(__file__).parent / "skills/travel-plan/SKILL.md"

    # 【读】load_skill(name)：直接读取 SKILL.md 全文返回（不执行里面的文字）
    def load_skill(name):
        return {"ok": True, "name": name, "text": skill.read_text(encoding="utf-8")}

    # 【读】注册 load_skill，name 用 enum 锁死 travel-plan；返回值追加到系统提示的一句话
    registry.add(
        "load_skill", "加载 travel-plan：整理旅行约束、备选安排以及保存和回读行程的方法。",
        object_schema(name={"type": "string", "enum": ["travel-plan"]}), load_skill,
    )
    # 【读】系统提示里只给一句话，完整内容留给模型按需读取
    return "可用技能 travel-plan：整理和修改旅行方案。需要这些方法时，先调用 load_skill 读取指导。"
