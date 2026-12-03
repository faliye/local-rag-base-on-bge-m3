"""测试按"局域网监听"的口径跑 MCP 端点。

默认只监听本机时，MCP SDK 会校验 Host 头，测试客户端的虚拟主机名会被拒（421）。
"""
import os

os.environ.setdefault("BGE_MCP_HOST", "0.0.0.0")
