# 【读】文件地图（model_client.py）：OpenAI 兼容 /chat/completions 的薄 HTTP 客户端（用标准库 urllib 手写，不依赖 openai SDK）
# 【读】读法：__init__ 校验 base_url → request() 发请求并把状态码翻译成排查提示 → complete() 拼请求体
# 【读】安全设计：拒绝重定向；异常只给排查提示，不回显响应体或凭据
"""第一章的 HTTP 客户端；工具说明改为由调用方传入。"""
import copy
import json
import urllib.error
import urllib.request
from urllib.parse import urlsplit

# 【读】自定义重定向处理器：return None 表示拒绝跟随 3xx，防止 Authorization 头被转发到别的主机
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class APIError(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)

class ModelListUnavailable(RuntimeError):
    pass

# 【读】只做三件事：校验地址、发请求、把 HTTP 错误翻译成人话
class ChatCompletionsClient:
    def __init__(self, api_key, base_url):
        # 【读】base_url 校验：必须是 http/https 根地址；不能带用户名密码、query、#片段，也不能直接带 /chat/completions（路由由客户端拼）
        base_url = base_url.strip().rstrip("/")
        parts = urlsplit(base_url)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError("Base URL 必须是 HTTP(S) 接口根地址，不包含凭证、查询参数或片段。")
        if parts.path.endswith(("/chat/completions", "/models")):
            raise ValueError("Base URL 不应包含 /chat/completions 或 /models；保留服务要求的 /v1 等前缀。")
        self.api_key = api_key
        self.base_url = base_url
        self.model_list_verified = False
        self.opener = urllib.request.build_opener(NoRedirect)

    def request(self, route, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        # 【读】标准 OpenAI 协议头：Authorization: Bearer <key> + JSON Content-Type
        req = urllib.request.Request(self.base_url + route, data=body, headers={
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json"})
        try:
            # 【Py】with ... as response：上下文管理器，退出块时自动 close（≈ try-with-resources）；json.load 直接解析响应流
            with self.opener.open(req, timeout=120) as response:
                return json.load(response)
        # 【读】按状态码给排查方向（400/401/403/404/422/429）；只提示，不把服务端响应体写入日志（可能含敏感信息）
        except urllib.error.HTTPError as exc:
            # Do not save authentication headers or print server response bodies.
            status = exc.code
            exc.close()
            hints = {
                400: "检查服务与模型是否支持此工具调用协议及请求字段。",
                401: "检查模型服务的 API Key。",
                403: "检查账户权限与所选模型的访问权限。",
                404: "检查 Base URL、接口路径及当前模型 ID。",
                422: "检查工具参数 Schema 与服务支持的请求字段。",
                429: "检查服务额度与请求频率。",
            }
            raise APIError(status, f"API 返回 HTTP {status}；" + hints.get(status, "检查服务状态后再试。")) from None
        except urllib.error.URLError:
            raise RuntimeError("API 连接失败；检查网络后重新运行。") from None
        except (ValueError, UnicodeError):
            raise RuntimeError("接口未返回有效 JSON；检查是否填写了 API 地址而非网页地址。") from None

    # 【读】查询 /models 模型列表；服务不支持（404/405/501）抛 ModelListUnavailable，提示手动指定模型 ID
    def models(self):
        try:
            response = self.request("/models")
        except APIError as exc:
            if exc.status in (404, 405, 501):
                # 【读】raise ... from None：吞掉原始异常链，只保留对用户有用的提示
                raise ModelListUnavailable("服务未提供可用的 /models 列表；请从官方控制台确认模型 ID，并用 --model 指定。") from None
            raise
        items = response.get("data") if isinstance(response, dict) else None
        if not isinstance(items, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"] for item in items):
            raise RuntimeError("模型列表格式与此接口不兼容；检查 Base URL 与服务文档。")
        return [item["id"] for item in items]

    # 【读】拼 /chat/completions 请求体：model + messages（深拷贝防改写）+ tools + tool_choice=auto + stream=False；返回 (payload, response)
    def complete(self, model, messages, tools):
        payload = {
            "model": model,
            # 【Py】deepcopy：后面还可能改写，先复制一份，避免改动调用方的 messages
            "messages": copy.deepcopy(messages),
            "tools": tools,
            "tool_choice": "auto",
            "stream": False,
        }
        return payload, self.request("/chat/completions", payload)
