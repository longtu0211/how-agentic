# 【读】文件地图（plugins/maps.py）：接入高德地图 MCP 服务（streamable HTTP），把 4 个只读地图工具挂进 registry
# 【读】难点：MCP 会话异步跑在事件循环里；工具 handler 是同步函数，靠 asyncio.run_coroutine_threadsafe 把协程丢回事件循环
# 【读】安全：AMAP key 拼在 URL 里（不写日志、不打印异常原文）；只接入白名单工具
"""通过官方 MCP 服务查询地点与步行路线；沿用原登记表与循环。"""
import asyncio
import os
from contextlib import asynccontextmanager
from datetime import timedelta
from urllib.parse import quote

# 只接入当前任务需要的只读工具。定义仍从服务端取得。
# 【读】白名单：只接入文本搜索 / 地理编码 / 步行路线 / 详情 4 个只读工具
TOOLS = {"maps_text_search", "maps_geo", "maps_direction_walking", "maps_search_detail"}


# 【读】给每个远端工具包一个同步 handler：把协程提交回事件循环，阻塞等结果（超时 65 秒）
def register_remote(registry, session, definitions):
    # 【Py】asyncio.get_running_loop()：取当前线程正在运行的事件循环对象
    loop = asyncio.get_running_loop()
    def handler(name):
        def invoke(**arguments):
            # 【Py】asyncio.run_coroutine_threadsafe(coro, loop)：从其他线程把协程提交给指定事件循环，返回 concurrent.futures.Future（≈ Java ExecutorService.submit）
            future = asyncio.run_coroutine_threadsafe(session.call_tool(name, arguments), loop)
            try:
                result = future.result(timeout=65)
            except TimeoutError:
                future.cancel()
                return {"ok": False, "error": "地图查询超时，请稍后再试。"}
            # 【读】result.isError 是 MCP 协议层错误，转成 ok:false；协议成功也不代表路线有效，保留数据让模型核对
            if result.isError:
                return {"ok": False, "error": "地图服务未完成查询，请检查地点和服务权限。"}
            # 协议成功不代表路线有效；保留业务状态供模型核对。
            # 【读】优先取 structuredContent；没有就把文本内容拼成列表
            return {"ok": True, "source": "高德地图 MCP",
                    "data": result.structuredContent if result.structuredContent is not None else
                    [item.text for item in result.content if item.type == "text"]}
        return invoke
    # 【读】核对远端工具清单没变，然后逐个 registry.add：名字/描述/inputSchema 全部来自服务端，保证与协议一致
    found = {tool.name for tool in definitions}
    if not TOOLS <= found:
        raise RuntimeError("地图服务工具清单已变化，请核对接入文档。")
    for tool in definitions:
        if tool.name in TOOLS:
            registry.add(tool.name, tool.description or tool.name, tool.inputSchema, handler(tool.name))


# 【读】map_service 是异步上下文管理器：负责建连与关闭；没有 key 直接报错提示看配置文档
@asynccontextmanager
async def map_service(registry):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client
    # 【读】URL 含 key 所以不打印异常原文；quote(key) 做 URL 编码
    key = os.getenv("AMAP_API_KEY", "").strip()
    if not key:
        raise ValueError("请在 .env 中填写 AMAP_API_KEY，申请方式见地图服务配置.md。")
    # URL 含凭据，不能写入运行记录或打印异常原文。
    url = "https://mcp.amap.com/mcp?key=" + quote(key, safe="")
    # 【读】streamablehttp_client 建连接 → ClientSession → initialize → 分页 list_tools 拿全量工具 → register_remote
    async with streamablehttp_client(url) as (reader, writer, _):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=60)) as session:
            await session.initialize()
            definitions = []
            cursor = None
            while True:
                # 【读】分页：page.nextCursor 非空就继续拉下一页
                page = await session.list_tools(cursor=cursor)
                definitions.extend(page.tools)
                cursor = page.nextCursor
                if not cursor:
                    break
            register_remote(registry, session, definitions)
            yield
