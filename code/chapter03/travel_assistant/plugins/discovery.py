# 【读】文件地图（plugins/discovery.py）：工具的“按需发现”模式 —— 模型先看目录，只加载自己需要的工具定义，省上下文 token
# 【读】关键：registry.visible 是集合时，只有集合内工具会出现在 definitions()、也才允许 execute
"""在原登记表中按需暴露工具定义，不改变工具的实现与执行路径。"""


# 【读】注册 discover_tools，并把 visible 初始设为 {discover_tools}（其他工具对模型不可见）
def register_discovery(registry):
    # 【读】不传 names → 返回工具目录（名称 + 一句说明），不占完整定义的大头 token
    def discover_tools(names=None):
        if not names:
            return {"ok": True, "catalog": [
                {"name": name, "description": definition[0]}
                for name, definition in registry.tools.items() if name != "discover_tools"
            ]}
        # 【读】传 names → 先校验都存在，再加入 visible 并返回这些工具的完整 definitions
        if any(name not in registry.tools for name in names):
            return {"ok": False, "error": "unknown_tool", "hint": "先查询目录，再选择其中的工具。"}
        registry.visible.update(names)
        return {"ok": True, "definitions": [item for item in registry.definitions()
                                              if item["function"]["name"] in names]}

    # 【读】schema：names 可选，最多 8 个、去重
    schema = {"type": "object", "properties": {
        "names": {"type": "array", "items": {"type": "string"}, "maxItems": 8, "uniqueItems": True}},
        "required": [], "additionalProperties": False}
    registry.add("discover_tools", "不传 names 时查看工具目录；传入工具名列表时加载完整定义，随后再调用。",
                 schema, discover_tools)
    # 【读】一行关键：初始只暴露 discover_tools；后面每加载一批，visible 集合变大
    registry.visible = {"discover_tools"}
    return "工具按需加载。先调用 discover_tools 查看目录，再加载所需工具的定义；未加载的工具不能执行。"
