# 【读】文件地图（plugins/documents_server.py）：独立 MCP 服务进程 —— 把 travel_tools.read_document 暴露成 MCP 工具
# 【读】由 plugins/mcp_bridge.py 用当前 Python 解释器启动，走 stdio 与主进程通信
"""在独立进程中提供第一章的资料读取函数。"""
from pathlib import Path
import sys
from typing import Any

# 【读】把上级目录（travel_assistant/）加进 sys.path，子进程里才能 import travel_tools
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# 【Py】FastMCP 是 MCP 官方 Python SDK 的服务类：像 Flask 一样用装饰器注册工具
from mcp.server.fastmcp import FastMCP
from travel_tools import read_document as read_local_document

# 【读】服务实例，名字“旅行资料”
server = FastMCP("旅行资料")


# 【读】@server.tool() 装饰器把函数名、类型注解、docstring 自动转成 MCP 工具定义
@server.tool()
def read_document(name: str) -> dict[str, Any]:
    """按相对路径读取旅行资料目录中的 UTF-8 文件。"""
    return read_local_document(name)

# 【读】以 stdio 传输启动，供父进程通过标准输入输出调用
if __name__ == "__main__":
    server.run(transport="stdio")
