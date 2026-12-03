"""README.md 内容总结（自动生成）。

mini-agent：命令行里的 ReAct 智能体
====================================

一、项目定位
    把用户问题交给大模型，模型可调用「计算器」和「天气」工具，
    把观察结果写回对话，直到给出最终回答。

二、核心功能
    - 交互式 REPL：普通输入进入推理循环，以 "/" 开头当作命令。
    - ReAct 循环：Thought → Action → Observation，直到模型不再调用工具。
    - 流式输出默认开启，--no-stream=true 改为一次性返回。
    - 工具：calculator（安全四则运算）、get_weather（城市天气）。
    - 模型：deepseek、kimi（OpenAI 兼容接口）；anthropic、gemini
      仅列入名称，原生适配未接上。
    - 故障切换：FailoverProvider 在连接失败、超时、限流或
      429/500/502/503/504 时尝试下一个 provider。
    - Token 用量统计，REPL 中用 /usage 查看。

三、REPL 命令
    /exit              退出（Ctrl+C 或输入结束同样退出）
    /reset             清空对话，只保留第一条 system 消息，迭代计数归零
    /provider <name>   切换模型，例如 /provider kimi
    /usage             打印当前 provider 的 usage_tracker.summary()

四、安装与环境变量
    - 需要 Python 3.14 和 uv；执行 `uv sync`。
    - 在项目根目录创建 .env（已被 .gitignore 忽略），只写键名：
        <NAME>_API_KEY / <NAME>_BASE_URL / <NAME>_TIMEOUT / <NAME>_MODEL_NAME
        AMAP_KEY          高德天气接口密钥，get_weather 使用
        DEFAULT_PROVIDER  可选，缺省 deepseek
    - 当前可实际调用的是 DEEPSEEK_* 和 KIMI_*。

五、运行与参数
    uv run main.py --provider=deepseek --verbose=true --no-stream=false

    --provider   默认 deepseek   使用的模型
    --max-iter   默认 3          单次问题最多推理轮数
    --no-stream  默认 false      true 关闭流式输出
    --verbose    默认 false      打印每轮消息、工具调用和用量
    --failover   无默认值        代码中 FailoverProvider 接受 provider 名称列表，
                                 但命令行把整段字符串原样传入，不会按逗号拆开

    布尔参数接受 true/false、1/0、yes/no，不区分大小写。

六、目录结构
    main.py            REPL 与 ReactLoop
    providers.py       模型配置、调用、用量和故障切换
    pyproject.toml / uv.lock / .python-version / .gitignore / .env
    tools/tool.py      工具注册表
    tools/calculator.py
    tools/get_weather.py

七、架构
    一次提问在 ReactLoop 中循环：模型返回工具调用时，注册表执行工具并把
    结果作为 observation 追加到 messages，进入下一轮；模型直接给出文本时
    循环结束。流程：用户输入 → 是否以 / 开头（命令/问题）→ ReactLoop →
    Provider chat 或 chat_stream → 是否有工具调用（有则执行并写回，无则
    输出最终回答）。
"""

if __name__ == "__main__":
    print(__doc__)
