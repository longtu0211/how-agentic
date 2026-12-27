# 【读】文件地图（registry.py）：工具登记表 —— 工具定义（JSON Schema）与实现函数登记在一起，执行前统一校验
# 【读】三个动作：add() 登记 / definitions() 导出给模型看的工具定义 / execute() 执行一次工具调用
# 【读】要点：工具执行失败不抛给循环，而是返回 {"ok": false, "error": ...} 给模型，让模型自己按说明修正
"""工具说明和函数登记在一起，执行前统一校验参数。"""
import json

from jsonschema import Draft202012Validator, ValidationError


# 【读】一个 registry = 工具表 + 调用计数 + 可见工具集合；一次运行/一轮对话一个实例
class ToolRegistry:
    def __init__(self, max_tools=16):
        self.tools = {}
        self.calls = 0
        self.max_tools = max_tools
        self.events = []
        # 【读】visible=None 表示全部工具都提供给模型；是集合时只暴露“已加载”的工具（discovery 模式用）
        self.visible = None  # None 表示全部提供；集合表示本轮已加载的工具。

    # 【读】登记工具：重名校验 + Draft202012Validator.check_schema 先校验参数 schema 本身合法
    def add(self, name, description, parameters, handler):
        if name in self.tools:
            raise ValueError(f"工具重复注册：{name}")
        Draft202012Validator.check_schema(parameters)
        self.tools[name] = (description, parameters, handler)

    # 【读】导出 OpenAI tools 格式：[{type: function, function: {name, description, parameters}}]；只输出可见工具
    def definitions(self):
        return [
            {"type": "function", "function": {
                "name": name, "description": description, "parameters": schema,
            }}
            for name, (description, schema, _) in self.tools.items()
            if self.visible is None or name in self.visible
        ]

    # 【读】执行一次工具调用：计数 → 取 function.name/arguments → 可见性检查 → schema 校验 → 调 handler → 统一包装结果
    def execute(self, call):
        # 超出总预算时停止循环；不会继续执行后面的工具。
        # 【读】总调用次数上限 max_tools：超了直接抛 RuntimeError 终止循环（不是返回错误让模型重试）
        if self.calls >= self.max_tools:
            raise RuntimeError("已达到工具调用上限")
        self.calls += 1
        name = "<invalid>"
        # 【读】参数解析链路：call["function"]["arguments"] 是 JSON 字符串，需 json.loads 变成 dict
        try:
            request = call["function"]
            name = request["name"]
            arguments = json.loads(request["arguments"])
            if self.visible is not None and name not in self.visible:
                raise ValueError("工具尚未加载")
            _, schema, handler = self.tools[name]
            Draft202012Validator(schema).validate(arguments)
            # 【Py】handler(**arguments)：把 dict 展开成关键字参数（要求 handler 形参名与 schema 属性名一致，≈ Java 反射按参数名调用）
            result = handler(**arguments)
        # 【读】错误分两类：参数/校验问题 → 返回“工具名称、参数或目标无效”；其他异常 → 泛化为“执行失败”（第三方异常原文可能带凭据，不能给模型）
        except (KeyError, TypeError, ValueError, ValidationError):
            result = {"ok": False, "error": "工具名称、参数或目标无效；请按工具说明修正。"}
        except Exception:
            # 外部服务异常可能带有凭据，不将原始异常正文交给模型。
            result = {"ok": False, "error": "执行失败，请检查连接或回读当前结果。"}
        # 【读】把每次工具事件记入 events；返回 json.dumps(result) 字符串作为 tool 消息的 content
        self.events.append({"tool": name, "result": result})
        print(f"  {name}: {'失败' if result.get('ok') is False else '完成'}")
        return json.dumps(result, ensure_ascii=False)


# 【读】便捷构造对象 schema：required=所有属性、additionalProperties=false（模型不能多传参数）
def object_schema(**properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


# 【读】常用 schema 片段：非空字符串
TEXT = {"type": "string", "minLength": 1}
