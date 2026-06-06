# Agent 能力评测体系：从数据集到监控的全链路实践

> 2026-06-06 · 基于 BFCL / GAIA / LangFuse / DeepAgents 实战整理

---

## 一、为什么要评测 Agent

与传统的 LLM 评测（MMLU、C-Eval 等单轮问答）不同，Agent 的能力体现在**多步交互**中：

```mermaid
graph LR
    A["👤 用户提问"] --> B["🤖 LLM 理解任务"]
    B --> C{"需要工具?"}
    C -->|是| D["🔧 调用工具"]
    D --> E["📥 解析工具结果"]
    E --> B
    C -->|否| F["💬 输出答案"]
```

一个完整的 Agent 评测体系至少应覆盖三个维度：

```mermaid
graph TD
    subgraph 评测体系
        L1["Layer 1: 答案正确性<br/>Agent 是否给出了正确结果？"]
        L2["Layer 2: 工具使用能力<br/>是否选对了工具？参数对吗？"]
        L3["Layer 3: 过程质量<br/>步骤是否高效？有无冗余调用？"]
    end
```

---

## 二、数据集篇：BFCL、GAIA 与自定义数据集

### 2.1 BFCL（Berkeley Function Calling Leaderboard）

BFCL 是目前最系统的 Function Calling 评测基准。它的核心设计是**注入完整的 Agent 上下文**——每条测试数据包含：

| 字段 | 说明 | 示例 |
|------|------|------|
| `system_prompt` | 系统提示词 | "你是数学助手，使用 calculator 工具..." |
| `user_prompt` | 用户问题 | "计算 127 * 43 + 891 / 3" |
| `tools` | 可用工具定义 | web_search, calculator, web_fetch |
| `expected_tool_calls` | 期望的工具调用序列 | `[{"name": "calculator", "args": {...}}]` |

**BFCL 本质评测的是什么？** — **LLM 的 Tool Calling 能力**，而非完整的 Agent 推理链路。它关心的是"给定上下文，模型能否正确决策调哪个工具"，不关心工具执行后的结果。

### 2.2 GAIA

GAIA 的测试数据更简洁——只有**问题**和**答案**。没有提供期望的工具调用序列，没有预定义的 system prompt。

| 字段 | 说明 |
|------|------|
| `question` | 用户问题 |
| `answer` | 期望答案 |

**GAIA 评测的是什么？** — **Agent 的端到端推理能力**。你需要自己搭建 Agent（选择模型、定义工具、设计策略），跑完整个 chain 后对比最终答案。不关心中间步骤，只看结果。

### 2.3 对比总结

```mermaid
graph TD
    subgraph BFCL
        B1["注入完整 Agent 上下文"]
        B2["评测 LLM Tool Calling 决策"]
        B3["有参考工具序列"]
    end
    subgraph GAIA
        G1["只有问题和答案"]
        G2["评测 Agent 端到端能力"]
        G3["无参考工具序列"]
    end
    subgraph 自定义
        C1["按业务场景构造"]
        C2["可混合：答案 + 轨迹"]
        C3["最灵活但成本高"]
    end
```

### 2.4 数据集使用方式

**无论 BFCL 还是 GAIA，使用方式都很直接——不需要依赖特定评测框架**：

```python
# 伪代码：通用评测流程
for test_case in dataset:
    # 1. 构造 Agent（模型 + 工具集）
    agent = create_agent(model, tools)

    # 2. 运行
    result = agent.invoke({"messages": [{"role": "user", "content": test_case.question}]})

    # 3. 对比
    score = compare(result.answer, test_case.expected_answer)

    # 4. 记录
    log(test_case.id, score, result.trajectory)
```

**关键点**：数据集本身只是静态的 JSON/JSONL 文件。读取 → 跑 Agent → 对比，这三步可以全部手写，不依赖第三方评测框架。

---

## 三、Trace 协议与 OpenAI 兼容 API 的消息结构

### 3.1 消息类型

Agent 与 LLM 的交互遵循 OpenAI Chat Completions API 的消息结构。每条消息都有一个 `role`：

| Role | 含义 | 典型场景 |
|------|------|---------|
| `user` | 用户输入 | "计算 2+3" |
| `assistant` | 模型回复 | 可以是纯文本，也可以包含 `tool_calls` |
| `tool` | 工具执行结果 | 工具返回的数据，通过 `tool_call_id` 关联 |
| `system` | 系统指令（可选） | 定义 Agent 行为边界 |

**assistant 消息的两种形态**：

```json
// 形态 1：纯文本回复
{ "role": "assistant", "content": "2+3=5" }

// 形态 2：工具调用请求
{
  "role": "assistant",
  "content": null,
  "tool_calls": [{
    "id": "call_abc123",
    "type": "function",
    "function": {
      "name": "calculator",
      "arguments": "{\"expression\": \"2+3\"}"
    }
  }]
}
```

### 3.2 Agent 轨迹中的消息流

一个完整的 Agent 交互是一个消息序列：

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent/LLM
    participant T as Tool

    U->>A: user: "计算 2+3"
    A->>T: assistant: tool_calls=[calculator("2+3")]
    T-->>A: tool: {result: 5}
    A->>U: assistant: "2+3=5"
```

对应的 OpenAI 格式消息列表：

```json
[
  {"role": "user", "content": "计算 2+3"},
  {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": "{\"expression\": \"2+3\"}"}}]},
  {"role": "tool", "tool_call_id": "call_1", "content": "5"},
  {"role": "assistant", "content": "2+3=5"}
]
```

### 3.3 Trace 中值得关注的关键字段

做 Tracing 和评测时，以下几个字段直接影响判断结果：

| 字段 | 位置 | 用途 |
|------|------|------|
| `tool_calls[].function.name` | assistant 消息 | 判断工具选择是否正确 |
| `tool_calls[].function.arguments` | assistant 消息 | 判断参数是否正确 |
| `tool_calls[].id` | assistant 消息 | 关联 tool 返回结果 |
| `tool_call_id` | tool 消息 | 关联 assistant 的工具调用 |
| `content` | assistant 消息 | 判断最终答案是否正确 |
| `completion_tokens_details.reasoning_tokens` | response_metadata | 模型思考消耗的 token（不返回内容） |

**注意**：大部分模型（qwen、GPT-4o）的 reasoning tokens 是服务端消费的，不返回思考内容。只有 DeepSeek-R1 等少数模型通过 `reasoning_content` 字段返回。

### 3.4 Thinking 的评测困境

```mermaid
graph LR
    subgraph "GPT-4o / Qwen 系列"
        M1["模型内部思考"] -->|"不返回内容"| R1["只统计 token 数<br/>无法评测思考质量"]
    end
    subgraph "DeepSeek-R1"
        M2["模型内部思考"] -->|"返回 reasoning_content"| R2["可以评测思考过程<br/>但成本高"]
    end
```

---

## 四、评测框架篇

### 4.1 agentevals：定位与局限

agentevals 是 LangChain 生态下的 Agent 轨迹评测框架，提供三个核心能力：

| 能力 | 描述 | 实际价值 |
|------|------|---------|
| **Trajectory Match** | 实际轨迹 vs 参考轨迹比对（strict/unordered/subset/superset，支持参数级别精确/忽略） | ⭐⭐ 轨迹比对逻辑 50 行可自写 |
| **LLM-as-Judge** | 用 LLM 评分轨迹质量（内置 prompt 模板） | ⭐ 实现依赖 structured output，dashscope 等非 OpenAI 网关可能失败 |
| **Graph Trajectory** | LangGraph 节点提取 + 评分 | ⭐ 与 deepagents 的 middleware 节点名耦合 |

**结论：agentevals 的价值在"省掉写比对逻辑的时间"**——但这部分逻辑本身很简单，不值得专门引入一个依赖。真正需要的是你的**测试用例**和**参考轨迹**，这些框架不提供。

### 4.2 DeepEval

DeepEval 的核心差异化在于 **pytest 集成**：

```python
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric

def test_agent_tool_choice():
    metric = ToolCorrectnessMetric(threshold=0.8, evaluation_params=[...])
    assert_test(metric)
    # → pytest 原生输出，CI 管道直接受益
```

**pytest 集成的真正价值**：你不需新建任何基础设施。已有的 GitHub Actions / Jenkins 已经会跑 pytest，加几条 Agent 评测就能形成 CI 门禁：

```bash
pytest tests/  # 单元测试 + Agent 评测一起跑 → 不过不准合并
```

### 4.3 框架选型决策

```mermaid
graph TD
    Q["你在做 Agent 评测"] --> A{"有现成 CI 管道吗？"}
    A -->|有，多人团队| B["DeepEval<br/>pytest 集成 + CI 门禁"]
    A -->|没有，个人开发| C["手写评测脚本<br/>llm_judge.py"]
    Q --> D{"需要 trace 存储 + 趋势追踪？"}
    D -->|是| E["加 LangFuse"]
    D -->|否| F["JSON 文件记录够用"]
```

**核心结论**：
- agentevals 对你几乎没用——API 兼容性问题 + 框架价值不大
- DeepEval 的唯一价值是 pytest 集成，如果不用 CI 就不需要
- 手写评测逻辑（如 `llm_judge.py`）+ LangFuse 存储是最务实的组合

### 4.4 LLM-as-Judge 的最小实现

```python
def trajectory_judge(messages: list[dict]) -> dict:
    """用 LLM 评测 Agent 轨迹。不依赖任何评测框架。"""
    prompt = f"""You are an expert evaluator.
Score this agent trajectory from 0.0 to 1.0.
Respond ONLY with: {{"score": 0.8, "reasoning": "..."}}

Trajectory:
{format_messages(messages)}"""

    resp = llm.invoke(prompt)
    return json.loads(extract_json(resp.content))
    # → {"score": 0.85, "reasoning": "工具选择正确，但多调了一次搜索"}
```

**为什么不用 agentevals 内置的 LLM-as-Judge？** agentevals 内部用 `with_structured_output` 强制 `response_format: json_object`，而 dashscope（阿里云百炼）兼容模式要求 prompt 中显式包含 "json" 关键词，否则 400。手写纯文本调用 + 手动 parse JSON 兼容性最好。

---

## 五、监控平台篇：LangFuse

### 5.1 LangFuse 能做什么

```mermaid
graph TD
    subgraph LangFuse
        T["Trace 存储<br/>每次 Agent 调用的完整轨迹"]
        D["Dataset 管理<br/>评测集创建、版本管理"]
        E["Experiment<br/>对比不同 Prompt/Model 变体"]
        P["Prompt 管理<br/>版本控制 + 回滚"]
        S["Scoring<br/>自动评分 + LLM-as-Judge"]
    end
```

LangFuse 不是评测框架——它是**平台**。评测逻辑你自己写，LangFuse 帮你存储、对比、追溯。

### 5.2 部署架构

官方推荐的 v3 部署需要 6 个容器：

```yaml
# docker-compose.yml (来自 github.com/langfuse/langfuse)
services:
  langfuse-web:      # NextJS 前端 + API (port 3000)
  langfuse-worker:   # 异步事件处理 (处理 trace 写入)
  postgres:          # 元数据存储
  clickhouse:        # 分析引擎
  redis:             # 事件队列
  minio:             # S3 兼容文件存储
```

**资源需求**：~1.6 GB 空闲 / 建议 4 GB 分配。

**关键注意事项**：

1. `ENCRYPTION_KEY` 用于加密 API Key，不能变——变了所有已创建的 Key 全部作废
2. Colima 偶尔 port mapping 抽风，`docker compose down && up` 可恢复
3. SDK 版本需匹配 Server 版本（Server v3 ↔ SDK v3）

### 5.3 Tracing 双模式

```mermaid
graph LR
    subgraph "OTLP 模式 (默认)"
        A1["Agent"] -->|"OTLP HTTP<br/>localhost:4318"| B1["LangFuse"]
    end
    subgraph "SDK 模式"
        A2["Agent"] -->|"langfuse.CallbackHandler<br/>REST API"| B2["LangFuse"]
    end
```

```python
# .env 中切换
TRACE_MODE=otlp   # 默认：OpenTelemetry 自协议上报
TRACE_MODE=sdk    # 备选：LangFuse Python SDK

# 两种模式都在 create_react_agent() 时自动初始化
# 无需修改 Agent 调用代码
```

### 5.4 Callback 控制粒度

LangGraph 的 callback 系统只在 **LangChain Runnable 层**触发：

| 触发 | 不触发 |
|------|--------|
| ✅ ChatOpenAI 调用 | ❌ Graph middleware 节点 |
| ✅ Tool 执行 | ❌ `__start__` 节点 |
| | ❌ `PatchToolCallsMiddleware` |
| | ❌ `TodoListMiddleware` |

**如果需要更细粒度的控制**（如在特定节点前后插入 hook），需要用 LangGraph 的 `astream_events` 或 `interrupt_on` 机制——这是后续需要进一步讨论的话题。

---

## 六、自定义评测集：从监控日志到测试数据

### 6.1 构建自定义评测集是评测体系中最耗时的工作

```mermaid
graph LR
    A["监控 Trace"] -->|"筛选 + 标注"| B["评测数据集"]
    B -->|"跑 Agent"| C["对比 + 评分"]
    C -->|"分析"| D["优化 Agent"]
    D -->|"发布"| A
```

### 6.2 三种数据来源

| 来源 | 适用场景 | 成本 |
|------|---------|------|
| **公开数据集**（BFCL/GAIA） | 通用能力基准测试 | 低 |
| **生产日志提取**（从 LangFuse 拉 trace → 标注 → 形成评测集） | 回归测试、覆盖线上真实分布 | 中 |
| **人工构造** | 边界 case、业务特定场景 | 高 |

### 6.3 生产日志 → 评测集的工作流

```python
# 1. 从 LangFuse 拉昨天的 trace
traces = langfuse_client.get_traces(
    from_timestamp=yesterday,
    limit=1000
)

# 2. 筛选 + 标注
for trace in traces:
    if trace.score < 0.7:  # 低分 trace → 重点关注
        dataset.add({
            "question": trace.input,
            "expected_answer": annotate(trace),  # 人工标注正确答案
            "reference_tool_calls": trace.tool_calls,  # 或修正后的期望工具序列
        })

# 3. 加入 CI 评测集
dataset.save("regression-tests-2026-06-06")
```

---

## 七、架构决策：构建你的 Agent 评测管线

### 7.1 推荐架构

```mermaid
graph TD
    subgraph "开发阶段"
        DEV1["自定义测试集 (JSONL)"]
        DEV2["llm_judge.py"]
        DEV3["shell_eval_runner.py"]
        DEV1 --> DEV3
        DEV3 --> DEV2
    end

    subgraph "CI 管道"
        CI1["pytest tests/"]
        CI2["Agent 评测用例"]
        CI3["门禁: 分数 < 80 → 不合并"]
        CI1 --> CI2 --> CI3
    end

    subgraph "监控"
        MON1["Agent 调用 → OTLP"]
        MON2["LangFuse Trace 存储"]
        MON3["离线批量 LLM-as-Judge"]
        MON1 --> MON2
        MON2 --> MON3
    end
```

### 7.2 组件清单

| 组件 | 作用 | 安装/实现 |
|------|------|----------|
| DeepAgents + LangGraph | Agent 运行时 | `uv add deepagents` |
| `llm_judge.py` | LLM-as-Judge 评分 | 手写 80 行 |
| `shell_eval_runner.py` | 批量评测脚本 | 手写 200 行 |
| LangFuse v3 | Trace 存储 + Dataset + Experiment | Docker 6 容器 |
| `app/agent/tracing.py` | OTLP/SDK 双模式上报 | 手写 90 行 |
| 自定义测试集 | 业务场景评测数据 | 人工构建 |

---

## 八、总结

### 评测的本质

1. **数据集不依赖框架**：BFCL/GAIA 都是静态 JSON，自己读、自己跑、自己对比
2. **评测框架价值有限**：agentevals 提供的是简单的比对函数，不值得专门引入依赖。DeepEval 的唯一差异化是 pytest 集成
3. **真正的投入在数据**：构建自定义评测集是最耗时的部分，不是框架
4. **监控平台 > 评测框架**：LangFuse 的 Trace 存储 + Dataset + Experiment 组合，比任何"评测框架"都更有长期价值

### 一句话总结

> **评测逻辑自己写，评测数据自己建，评测结果存平台。** 框架不是重点，数据和监控才是。

---

*本文基于 2026 年 6 月的实战经验。LangChain 生态中：确定流程用 LangGraph，Agent 用 DeepAgents，Trace 用 LangFuse + OTLP。*
