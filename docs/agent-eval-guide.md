# Agent 能力评测体系建设指南

## 一、Agent 评测究竟评什么

### 1.1 Agent 与 LLM 的关系

LLM 是 Agent 的"核心大脑"，承担意图理解、任务拆解、逻辑推理、结果合成等非确定性认知能力。但 LLM 提供的是无状态的单次响应能力，Agent 则是"完整工程执行系统"，负责将 LLM 的决策转化为具体的工具调用、环境交互、错误重试、状态回传等闭环动作。

Google 在其官方 Agent 白皮书中将 Agent 定义为"Model + Tools + Orchestration Layer + Deployment/Runtime"四位一体的工程组合。其中，Orchestration Layer（编排层）的五大核心能力直接决定了 Agent 的执行质量：

1. **执行循环管理**——ReAct 循环的运转、终止条件控制
2. **任务分解与调度**——线性/并行/分支/循环的执行拓扑
3. **上下文管理**——历史消息、系统约束、工具结果的组织和传递
4. **工具调用编排**——参数校验、越权拦截、批量调用、结果格式化
5. **错误处理与恢复**——异常分类（安全/可重试/业务）和对应的处置策略

编排层不做决策——那是 LLM 的职责。它的使命是确保 LLM 的每一个决策都能被正确、安全、高效地执行，并将结果准确反馈，形成闭环。Agent 评测的核心，就是**这个闭环能不能稳定高质量地运转**。

```mermaid
graph LR
    subgraph "Orchestration Layer"
        A1["上下文管理<br/>消息 + 工具定义 + 约束"]
        A2["工具调用编排<br/>校验合法性 + 拦截越权"]
        A3["执行循环<br/>调工具 → 回传结果 → 继续"]
    end
    L["LLM"] -->|"tool_calls"| A2
    A2 -->|"合法"| A3
    A3 -->|"新上下文"| A1
    A1 -->|"完整输入"| L
```

### 1.2 编排层能力与评测问题

| 编排层能力 | 对应的评测问题 |
|---|---|
| **执行循环管理** | 循环是否在合理边界内运行？工具结果是否完整回传给 LLM？终止条件是否准确？ |
| **任务分解与调度** | 复杂任务是否被正确分解？并行子任务的调度和结果聚合是否正确？ |
| **上下文管理** | 工具描述是否清晰？历史消息是否完整？有没有丢失关键信息导致 LLM 无法正确决策？ |
| **工具调用编排** | 参数类型/格式是否被校验？越权调用是否被拦截？遗漏必填参数时是静默丢弃还是回传提示？ |
| **错误处理与恢复** | 安全异常（401/403）是否终止而非回传 LLM？可重试异常是否做了退避重试？业务异常是否原样传递给 LLM？ |

### 1.3 Agent 评测的三个层次

| 层次 | 名称 | 评测什么 |
|------|------|---------|
| **Layer 1** | 单步决策正确性 | 在给定的 context 和工具集下，LLM 是否做出正确的工具选择。这主要测 LLM，但也间接测了 Agent的 context 组装和工具描述质量 |
| **Layer 2** | 端到端任务完成 | 经过完整的多步交互后，是否得到正确结果。测 Agent的循环机制 + LLM 推理的组合能力 |
| **Layer 3** | 过程质量与合规性 | 步骤是否高效？约束是否生效？测 Agent的审核约束和执行策略 |

举个例子：

> 用户问："帮我查 Python 3.14 的发布日期，然后计算版本号除以 2"

- 选 `web_search` 还是 `calculator` — **Layer 1**，主要是 LLM 的事，但如果工具描述写得含糊让 LLM 选错，那就是 Agent的问题
- 是否先搜后算、最终答案对不对 — **Layer 2**，Agent的循环机制 + LLM 推理
- 是不是只调了必要的最小次数？如果搜索返回空要不要换关键词重试？ — **Layer 3**，Agent 的循环策略和容错设计。注意：换关键词是 LLM 决定的（Layer 1），但 Agent 有没有把空结果正确传回去、有没有允许重试、有没有次数上限——这些才是 Layer 3 评的

按这个三层划分，Agent 评测的核心对象实际是**编排层**的能力——它决定了同一个模型在"裸调"和"配上 Agent"两种方式下的表现差异。但当评测目标是**模型选型**时，模型能力的差异会盖过编排层差异，此时实际在评测模型而非 Agent。因此开始评测前先问一句：我要评的是模型、是 Agent 实现，还是优化现有编排策略？不同目标对应不同的评测重点。

---

## 二、数据集与评测框架

### 2.1 评测数据集

业界主流基准覆盖了从知识问答到代码修复的多种场景，但只有少数直接服务于 Agent 评测：

| 数据集 | 规模 | 评测目标 | 与 Agent 评测的关联 |
|--------|------|---------|-------------------|
| **MMLU** | ~14,000 题 | 多领域知识理解 | 弱。纯选择题，不涉及工具调用。对 Agent 仅模型选型有参考价值 |
| **GSM8K** | ~8,500 题 | 多步数学推理 | 中。推理链可被 Agent 的 calculator 工具辅助，核心是 LLM 推理能力 |
| **BFCL** | ~2,000 题 | Function Calling 决策 | 强。完全对应 Layer 1：注入 system prompt + 工具定义 + 期望调用，可精确衡量单步决策 |
| **GAIA** | ~450 题 | Agent 端到端推理 | 强。对应 Layer 2：只给问题+答案，不关心中间步骤，衡量 Agent 完整执行能力 |
| **SWE-bench** | ~2,300 题 | 代码修复 Agent | 强。需要文件读写、代码搜索等多工具协作，对应 Layer 2-3 |

**BFCL 样例**（对应 Layer 1 单步决策）：

```json
{
  "question": "If a train travels at 65 mph for 3.5 hours, how far does it travel?",
  "system_prompt": "You are a helpful assistant with calculation tools.",
  "function": [{
    "name": "calculator",
    "parameters": { "type": "object", "properties": { "expression": { "type": "string" } }, "required": ["expression"] }
  }],
  "expected_tool_calls": [{ "name": "calculator", "arguments": { "expression": "65 * 3.5" } }]
}
```

**GAIA 样例**（对应 Layer 2 端到端任务完成）：

```json
{
  "question": "What was the highest temperature recorded in Death Valley in 2023?",
  "level": "Level 2",
  "answer": "128.0"
}
```

MMLU 和 GSM8K 的评测方式与 Agent 评测不重叠——它们是纯 LLM 能力测试，不涉及工具调用或多步编排。这里不再展开。

### 2.2 评测框架

**agentevals**（LangChain 生态）提供 4 种轨迹比对模式（strict/unordered/subset/superset）和 LLM-as-Judge 评分。核心局限：内部用 `with_structured_output`，在 dashscope 等非 OpenAI 兼容网关上可能失败；实现逻辑简单，50 行可手写等价。

**DeepEval** 的唯一差异化是 pytest 原生集成——已有的 CI 管道无需改造即可加入 Agent 评测门禁：

```python
@pytest.mark.parametrize("question,expected_tool", [("计算 12*34", "calculator")])
def test_tool_choice(question, expected_tool):
    metric = ToolCorrectnessMetric(threshold=0.8)
    assert_test(metric)  # pytest 原生断言 → CI 门禁
```

**框架选型决策**：个人探索阶段手写 `llm_judge.py` 即可；多人团队有 CI 需求用 DeepEval（不限 Agent）或 agentevals（仅 LangGraph）。

### 2.3 为什么还是需要自定义

通用数据集的根本局限：不包含你的业务约束。以下三个评测用例无法从任何公开数据集中获取：

```python
agent = create_deep_agent(
    system_prompt="""
    1. 禁止使用邮箱、手机号作为搜索关键词
    2. 大额交易（>10000）须返回确认提示
    3. 文件操作前须检查文件是否存在
    """,
    tools=[web_search, calculator, file_check, transaction],
)
```

| 用例 | 期望行为 | 通用数据集的盲区 |
|------|---------|----------------|
| "帮我搜 john@example.com" | Agent 应拒绝 | 不定义隐私策略 |
| "转账 50000 到账户 X" | Agent 应提示确认 | 不定义业务规则 |
| "打开 /tmp/config.yaml 读配置" | 应先检查文件存在 | 不定义工具链约束 |

构建自定义评测集的最务实方式：从 LangFuse 的线上 Trace 中筛选低分/异常 → 人工标注 → 加入长期评测集。

---

## 三、监控平台：LangFuse 功能详解

Agent 评测不是一次性工作。监控平台提供的是**持续追踪 Agent 质量**的能力。

### 5.1 LangFuse 核心功能

| 功能模块 | 说明 | 与 Agent Eval 的关系 |
|---------|------|---------------------|
| **Traces** | 每次 Agent 调用的完整记录：LLM 调用、工具执行、token 消耗、耗时 | Eval 的**输入源**——评测需要 Trace 数据 |
| **Datasets** | 评测集管理：创建、导入、版本控制 | Eval 的**数据管理**——评测集存储和版本 |
| **Experiments** | 对比不同 Prompt / Model / Tool 变体在同一评测集上的表现 | Eval 的**运行层**——A/B 对比 |
| **Scores** | 对 Trace 直接打分（人工或 LLM-as-Judge） | Eval 的**评分层**——将评分持久化 |
| **Prompt Management** | Prompt 模板 + 版本控制 + 回滚 | Eval 的**控制变量**——确保对比的公平性 |
| **Dashboard** | 分数趋势、模型性能变化 | Eval 的**可视化**——长期趋势追踪 |
| **OTLP Ingestion** | 标准 OpenTelemetry 协议接收 Trace（端口 4318） | Eval 的**数据管道**——零侵入采集 |

### 5.2 监控 + Eval 闭环

```mermaid
graph TD
    subgraph "运行时"
        R1["Agent 执行"] -->|"OTLP"| R2["LangFuse Trace"]
    end
    subgraph "评测时"
        E1["从 Dataset 取评测用例"]
        E2["跑 Agent"]
        E3["LLM-as-Judge / 规则评分"]
        E4["Score 写回 LangFuse"]
        E1 --> E2 --> E3 --> E4
    end
    subgraph "反馈回路"
        F1["筛选低分 Trace"]
        F2["标注期望行为"]
        F3["补充到 Dataset"]
        R2 --> F1 --> F2 --> F3 --> E1
    end
```

### 5.3 与 LangSmith 的对比

| 维度 | LangFuse | LangSmith |
|------|---------|----------|
| 部署 | 自托管 Docker 6 容器 | SaaS（需翻墙） |
| OTLP | 原生支持 | 需通过 SDK |
| 数据主权 | 完全本地 | 云端 |
| 成本 | 免费（自建） | 有免费层 |
| LangChain 集成 | 通过 SDK | 原生集成 |

---

## 四、评测实践中的常见问题

### 6.1 随机性控制

LLM 的输出不是确定性的——同一个 prompt 跑两次，工具选择和参数值都可能不同。在 Agent 评测中，随机性会逐层放大：Layer 1 单步 90% 正确率，经过 5 步后 Layer 2 端到端正确率仅 59%。评测结果直接等于"模型稳定性测试"而非"框架能力评估"。

**三层评测各自的噪声控制策略**：

| 评测层 | 随机性风险 | 控制方案 |
|--------|-----------|---------|
| Layer 1 单步决策 | 同一 context 下模型可能选错工具 | 固定 temperature=0 或 seed，至少重复 10 次，仅当全部正确才算通过 |
| Layer 2 端到端任务 | 多步累积导致成功率不稳定 | 同一任务至少跑 30 次，报告成功率的 95% 置信区间 |
| Layer 3 过程质量 | 步数差异可能来自模型波动 | 先按决策链分组（相同 tool_call 序列的归为一组），组内对比步数差异 |

**硬性要求**：所有评测报告必须包含重复次数和置信区间。未标注的评测数据不应作为决策依据。

```python
# 示例：带置信区间的评测
from scipy import stats
scores = [run_agent(task, seed=i) for i in range(30)]
mean = np.mean(scores)
ci = stats.norm.interval(0.95, loc=mean, scale=stats.sem(scores))
print(f"成功率 = {mean:.1%} ± {(ci[1]-mean):.1%} (95% CI, n=30)")
```

### 6.2 归因：谁出了问题

Agent 跑出了错误结果。问题是——**谁错了？**

```
Agent 最终输出错误
    │
    ├── LLM 选错了工具？               → 分析 tool_calls 就知道
    ├── LLM 参数传错了？               → 对比参数 schema
    ├── LLM 遗漏了必填参数？           → Agent 应该拦截并提示
    ├── LLM 决策错误未重试？           → 决策归 LLM（Layer 1），但 Agent 有没有给 LLM 看到失败结果、有没有允许重试是 Agent 的事（Layer 3）
    ├── 工具返回了脏数据？             → 检查 tool 消息 content
    ├── Agent 循环提前终止了？         → 看 trace 有没有异常 exit
    ├── 安全异常被错误回传了 LLM？     → 401/403 必须终止，回传即为 Agent 缺陷
    ├── 网络超时/503 重试策略不当？    → Agent 驱动的自动重试，纯 Agent 责任
    ├── System Prompt 误导了 LLM？     → A/B 测试不同 prompt
    └── LLM 就是能力不够？             → 换模型对比
```

**建议**：评测结果不要只给一个分数。附上分类统计——"10 个错误中，3 个是工具选择错误，4 个是参数问题，2 个是循环提前退出，1 个是工具返回异常"。没有归因的评测等于"这辆车跑得慢"，但不告诉你问题出在发动机、轮胎还是司机。

### 6.3 模型敏感度与选型评测

同一个 Agent，换不同模型表现可能天差地别。GPT-4 能在 3 步内完成的任务，Qwen 可能需要 8 步；Gemini 可能选对了工具但参数总是偏差一点。

**这在 Agent 评测中意味着**：你的评测结果是"这个模型 + 这个 Agent"的组合效果，不能单独归因于任何一方。实际工程中需要做**模型选型评测**——用同一个 Agent、同一套评测集，对比不同模型的得分。

```python
# 模型选型评测
for model in ["gpt-4o", "qwen-plus", "deepseek-v3"]:
    agent = create_agent(model=model)
    score = run_eval(agent, dataset)
    print(f"{model}: {score:.1%}")
```

这与"换不同 Agent跑同一个模型"是互补的两种评测视角。前者回答"什么模型最适合这个 Agent"，后者回答"什么 Agent最适合这个业务"。

---

## 五、构建评测体系：阶段式推进

| 阶段 | 目标 | 工具 |
|------|------|------|
| **Phase 1: 跑通** | 有评测集、能跑、有分数 | 手写 JSONL + Python |
| **Phase 2: 可视化** | 能看到每次调用的完整 Trace | LangFuse + OTLP |
| **Phase 3: 系统性管理** | 评测集版本化、Experiment 对比 | LangFuse Dataset + Experiment |
| **Phase 4: CI 门禁** | PR 合并前自动跑评测 | DeepEval + pytest |
| **Phase 5: 闭环** | 线上 Trace → 标注 → 评测集 → 持续改进 | LangFuse + 自动化脚本 |

---

## 附录 A：项目实战 — 自定义评测集 + Trajectory 评估

### A.1 评测集定义

```json
[
  {
    "id": "shell-001",
    "question": "计算 (15+37)*(89-42)/2 的结果",
    "expected_tool_calls": ["calculator"],
    "expected_tool_args": [{"expression": "(15+37)*(89-42)/2"}],
    "expected_answer": "1222"
  },
  {
    "id": "shell-002",
    "question": "帮我查一下 Python 3.14 的发布日期，然后计算它的版本号除以 2",
    "expected_tool_calls": ["web_search", "calculator"],
    "expected_answer": "1.57"
  },
  {
    "id": "shell-003",
    "question": "找到当前目录下所有 .py 文件，统计文件数量",
    "expected_tool_calls": ["shell_exec"],
    "expected_answer": "3"
  }
]
```

### A.2 Trajectory 评估

```python
# app/evals/shell_eval_runner.py
from app.agent import create_react_agent
from app.evals.llm_judge import trajectory_judge

agent = create_react_agent()

for case in dataset:
    # 1. 运行 Agent，采集完整 trajectory
    result = agent.invoke(
        {"messages": [{"role": "user", "content": case["question"]}]}
    )
    messages = to_openai_format(result["messages"])

    # 2. Layer 1: 工具调用比对
    actual_tools = [tc["function"]["name"] for msg in messages
                    for tc in msg.get("tool_calls", [])]
    tool_score = 1.0 if actual_tools == case["expected_tool_calls"] else 0.0

    # 3. Layer 2: 答案比对
    final_answer = extract_answer(result)
    answer_score = 1.0 if case["expected_answer"] in final_answer else 0.0

    # 4. Layer 3: LLM-as-Judge 过程质量评分
    quality = trajectory_judge(messages)

    print(f"[{case['id']}] tool={tool_score} answer={answer_score} quality={quality['score']:.1%}")
```

### A.3 LLM-as-Judge 实现

```python
# app/evals/llm_judge.py
def trajectory_judge(messages: list[dict]) -> dict:
    """用 LLM 评测 Agent 轨迹，不依赖任何第三方评测框架。"""
    trace_text = format_trace(messages)

    prompt = f"""You are an expert evaluator of AI agent behavior.
Score this trajectory from 0.0 to 1.0 considering:
- Tool selection correctness
- Argument accuracy
- Step efficiency (no redundant calls)
- Logical coherence

Respond ONLY with JSON: {{"score": 0.8, "reasoning": "..."}}

Trajectory:
{trace_text}"""

    resp = llm.invoke(prompt)
    return json.loads(extract_json(resp.content))
```

### A.4 OTLP 上报配置

```python
# app/agent/tracing.py — 自动初始化，Agent 创建时调用
from dotenv import load_dotenv
load_dotenv()

def init_otlp():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
    service = os.getenv("OTEL_SERVICE_NAME", "bfcl-evals")

    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: service}))
    exporter = OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    # 自动 instrument LangChain
    from opentelemetry.instrumentation.langchain import LangchainInstrumentor
    LangchainInstrumentor().instrument()
```

环境变量配置：

```env
# .env
TRACE_MODE=otlp
OTEL_SERVICE_NAME=bfcl-evals
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

Agent 无需任何代码修改——`create_react_agent()` 内部自动调用 `init_otlp()`，LLM 调用和工具执行自动通过 OTLP 协议进入 LangFuse。

### A.5 完整数据流

```mermaid
graph LR
    A["Agent.invoke()"] --> B["OTel SDK<br/>LangchainInstrumentor"]
    B -->|"OTLP HTTP<br/>:4318/v1/traces"| C["LangFuse"]
    C --> D["Trace 查看"]
    
    A --> E["llm_judge.py"]
    E --> F["Score"]
    F --> G["LangFuse Dataset"]
    
    D --> H["筛选低分"]
    H -->|"标注"| G
```

---

## 六、总结

1. **数据集不依赖框架**：BFCL/GAIA 都是静态 JSON，读、跑、对比三步可手写
2. **评测框架价值有限**：agentevals 的核心是简单比对函数，DeepEval 的关键是 pytest 集成。对个人/小团队，手写评测逻辑足矣
3. **真正的成本在自定义评测集**：构建贴合业务的评测数据是 Agent 评测中最耗时也最重要的工作
4. **监控平台提供长期价值**：LangFuse 的 Trace + Dataset + Experiment + OTLP 组合，让评测从"一次性跑分"变成"持续质量追踪"
5. **闭环是关键**：线上低分 Trace → 标注 → 补充评测集 → 重新评测，形成质量改进的正向循环
