"""工具注册入口：在这里集中注册所有工具，避免 tools/tool.py 与具体工具互相导入。"""

from tools.tool import ToolRegistry
from tools.calculator import CalculatorTool
from tools.get_weather import GetWeatherTool
from tools.read_file import ReadFileTool
from tools.run_shell import RunShellTool
from tools.write_file import WriteFileTool

toolRegistry = ToolRegistry()
toolRegistry.register_tool(CalculatorTool)
toolRegistry.register_tool(GetWeatherTool)
toolRegistry.register_tool(RunShellTool)
toolRegistry.register_tool(WriteFileTool)
toolRegistry.register_tool(ReadFileTool)
