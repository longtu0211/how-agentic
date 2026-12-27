# 【读】文件地图（plugins/mcp_bridge.py）：用官方 MCP 客户端启动 documents_server 子进程，把 read_document 桥接成同步工具注册进 registry
# 【读】要点：主线程事件循环跑 MCP 会话；行动循环在 asyncio.to_thread 的工作线程里跑，靠 run_coroutine_threadsafe 跨线程调工具
"""MCP 会话留在异步线程；同步行动循环通过桥接函数调用工具。"""
import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
import sys


# 【读】document_service 异步上下文管理器：进入时起子进程、建会话、注册 read_document；退出时自动关连接
@asynccontextmanager
async def document_service(registry):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # 【读】StdioServerParameters：告诉 MCP 客户端怎么起子进程（当前 Python 解释器跑 documents_server.py），之后走标准输入输出通信
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("documents_server.py"))],
    )
    # 【读】建立 stdio 客户端连接 → ClientSession → initialize → list_tools，找到 read_document 的定义
    async with stdio_client(parameters) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=30)) as session:
            await session.initialize()
            tools = await session.list_tools()
            definition = next(t for t in tools.tools if t.name == "read_document")
            loop = asyncio.get_running_loop()

            # 【读】同步 handler：把 session.call_tool 协程提交到事件循环，future.result(timeout=35) 阻塞拿结果
            def read_remote(**arguments):
                # 主循环在工作线程中执行，不阻塞 MCP 所在的事件循环。
                future = asyncio.run_coroutine_threadsafe(
                    session.call_tool("read_document", arguments), loop,
                )
                # 【读】超时先 cancel 再重新抛出（交给 registry.execute 的兜底异常分支处理）
                try:
                    result = future.result(timeout=35)
                except TimeoutError:
                    future.cancel()
                    raise
                if result.isError:
                    return {"ok": False, "error": "MCP 资料读取失败，请检查文件名。"}
                if result.structuredContent is not None:
                    return result.structuredContent
                return {"ok": True, "content": [
                    item.text for item in result.content if item.type == "text"
                ]}

            # 【读】用远端返回的 name/description/inputSchema 注册，格式和本地函数工具完全一致，上层无感
            registry.add(definition.name, definition.description or "读取旅行资料",
                         definition.inputSchema, read_remote)
            yield
