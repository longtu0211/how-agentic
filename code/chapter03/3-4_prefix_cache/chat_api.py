# 【读】文件地图（3-4 chat_api.py）：聊天服务封装 —— 读 provider profile、校验端点、发现/选择模型、发 HTTP 请求
# 【读】读法：NoRedirect → validate_endpoint → ChatService.__init__（读 profile 并校验）→ request() → discover()/select()
"""Discover and select a model before starting a Chat Completions run."""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PROFILE = Path(__file__).with_name('provider.deepseek.json')


# 【读】拒绝跟随 3xx 重定向：防止 Authorization 头被转发到别的主机
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# 【读】端点安全校验：必须 HTTPS（或本机回环的 HTTP）；不允许内嵌用户名密码、query、fragment
def validate_endpoint(endpoint):
    parsed = urllib.parse.urlsplit(endpoint)
    if not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Endpoint must have a host and no embedded credentials, query or fragment')
    if parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1', '::1')):
        raise ValueError('Use HTTPS, or HTTP on loopback')


# 【读】ChatService：profile 来自 provider.deepseek.json（chat_endpoint / models_endpoint / request_options 等）
class ChatService:
    def __init__(self, profile=DEFAULT_PROFILE):
        # 【读】读 profile 并校验 request_options 不能覆盖受控字段（model / messages / stream 必须由代码传）
        self.profile = json.loads(Path(profile).read_text(encoding='utf-8'))
        for field in ('chat_endpoint', 'models_endpoint'):
            validate_endpoint(self.profile[field])
        options = self.profile['request_options']
        if not isinstance(options, dict) or set(options) & {'model', 'messages', 'stream'}:
            raise ValueError('request_options must not override model, messages or stream')
        self.opener = urllib.request.build_opener(NoRedirect)

    # 【读】统一发请求：JSON 头；有 BOOK_API_KEY 才加 Bearer 头；json.load 解析响应
    def request(self, endpoint, payload=None):
        headers = {'Content-Type': 'application/json'}
        if os.environ.get('BOOK_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['BOOK_API_KEY']
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8') if payload is not None else None
        request = urllib.request.Request(endpoint, data=data, headers=headers)
        with self.opener.open(request, timeout=60) as response:
            return json.load(response)

    # 【读】发现模型：调 models_endpoint，校验返回非空 data 列表且每项有非空 id，保存原始响应作为“当时服务端返回了什么”的证据
    def discover(self):
        raw = self.request(self.profile['models_endpoint'])
        entries = raw.get('data', [])
        if not isinstance(entries, list) or not entries:
            raise ValueError('The models endpoint did not return a nonempty data list')
        if any(not isinstance(m, dict) or not isinstance(m.get('id'), str) or not m['id'] for m in entries):
            raise ValueError('Each model needs a nonempty id')
        self.discovery = {'queried_at': datetime.now(timezone.utc).isoformat(), 'response': raw}
        return entries

    # 【读】打印编号+id；提醒“接口可用不等于本教材验证过”
    @staticmethod
    def print_models(entries):
        for i, entry in enumerate(entries, 1):
            print(f"{i}. {entry['id']}  {entry.get('name', '')}")
        print('接口返回的可用模型不等于本教材已经验证过的模型。')

    # 【读】选模型优先级：命令行参数 > BOOK_MODEL 环境变量 > 交互输入编号或 ID；必须在当前列表里，否则报错（不自动 fallback）
    def select(self, requested=None):
        entries = self.discover()
        self.print_models(entries)
        requested = requested or os.environ.get('BOOK_MODEL')
        if not requested:
            if not sys.stdin.isatty():
                raise ValueError('Choose a listed model explicitly with --model; no automatic fallback')
            choice = input('请输入模型编号或完整模型ID：').strip()
            if choice.isdigit() and 1 <= int(choice) <= len(entries):
                requested = entries[int(choice)-1]['id']
            else:
                requested = choice
        if requested not in {m['id'] for m in entries}:
            raise ValueError('Selected model is absent from the current list; query models and select again')
        self.model = requested
        self.settings = dict(self.profile['request_options'], model=requested, stream=False)
        return self

    # 【读】让实例可当函数调用：拼上 messages 发到 chat_endpoint（同步、非流式）
    def __call__(self, model_input):
        return self.request(self.profile['chat_endpoint'], dict(self.settings, messages=model_input))
