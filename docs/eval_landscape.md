# Agent 评测全集：数据集、框架的适用场景

> 整理时间: 2026-06-05
> 核心问题: "我要评测 XX 类型的 Agent 的 YY 能力，应该用什么？"

---

## 一、评测数据集：你能用它测什么，不能测什么

### 评判标准

| 维度 | 含义 |
|------|------|
| **测 LLM 还是 Agent？** | LLM=裸模型能力；Agent=模型+scaffold 系统能力 |
| **评分机制** | 结果导向(只看最终对不对) vs 过程导向(看工具调用序列) |
| **自有Agent可用？** | 能否拿你自己的 Agent（自有 prompt+自有 tools）直接跑 |
| **工具耦合** | 是否绑定特定工具集（绑定了你的 Agent 就跑不了） |
| **核心能力维度** | 这个benchmark 真正测的是什么 |

---

### 1.1 数据集全景对比

| Benchmark | 测 LLM or Agent | 评分机制 | 自有 Agent 可用? | 工具耦合 | 核心能力维度 | 人类基线 |
|-----------|:---:|:---:|:---:|:---:|---|:---:|
| **BFCL v4** | LLM | 过程 (工具名+参数精确匹配) | ❌ | **强耦合**—Agent 必须用 BFCL 的函数 | Function calling 准确性 | — |
| **GAIA** | Agent | 结果 (最终答案字符串匹配) | ✅ 可用 | **无耦合**—不限制工具 | 多步推理+多工具组合使用 | 92% |
| **SWE-bench Verified** | Agent | 结果 (test suite pass/fail) | ⚠️ 需适配 Docker 环境 | **无耦合**—只看 patch | 代码定位+修复+测试 bug | 90%+ |
| **SWE-Lancer** | Agent | 结果 (功能验证+代码审查) | ⚠️ 需适配环境 | **无耦合**—Upwork 真实任务 | 自由职业级别的软件工程 | — |
| **WebArena** | Agent | 结果 (页面状态+后端状态) | ⚠️ 需适配 Docker | **无耦合**—不限制操作方式 | 网页浏览+表单填写+导航 | 78% |
| **VisualWebArena** | Agent | 结果 (页面状态) | ⚠️ 需适配 Docker | **无耦合**—需视觉理解 | 多模态网页操作 | — |
| **OSWorld** | Agent | 结果 (桌面应用状态) | ⚠️ 需适配 Ubuntu VM | **无耦合**—不限制操作路径 | 桌面应用操作(GIMP/LibreOffice) | 70%+ |
| **AndroidWorld** | Agent | 结果 (App状态) | ⚠️ 需 Android Emulator | **无耦合**—不限制操作路径 | 手机 App 操作 | — |
| **TAU-bench** | Agent | 结果 (预订记录状态) | ⚠️ 需适配 Tool | **半耦合**—需对话决策框架 | 多轮对话中的工具选择决策 | — |
| **AgentBench** | Agent | 多环境综合 | ⚠️ 需适配 Docker | **半耦合**—8种环境 | OS/DB/Web/Game/Code综合 | — |
| **PaperBench** | Agent | 结果 (论文实验复现) | ❌ 极难适配 | **无耦合**—完整科研链路 | 从论文复现实验的端到端能力 | 人类需数周 |
| **Terminal-Bench** | Agent | 结果 (文件系统状态) | ⚠️ 需适配 Docker | **无耦合**—Shell DevOps | Shell/CLI 工作流 | — |
| **Mind2Web 2** | Agent | 结果 (页面状态) | ⚠️ 需实时浏览器 | **无耦合**—不限制操作 | 长程网页搜索+信息整合 | — |

---

### 1.2 按你的需求：选什么数据集？

| 你要测什么 | 首选数据集 | 次选 | 为什么 |
|-----------|-----------|------|--------|
| **LLM 的 function calling 基础能力** | BFCL | — | 唯一的标准 function calling benchmark |
| **Agent 多步推理+多工具配合** | GAIA | AgentBench | 结果导向，不限制工具，Agent 用自己的工具 |
| **Agent 代码能力** | SWE-bench Verified | SWE-Lancer | 只看 test 过不过，不限制你用啥工具 |
| **Agent 网页操作** | WebArena | Mind2Web 2 | 结果导向，不限制操作方式 |
| **Agent 桌面操作** | OSWorld | — | 唯一的标准桌面操作 benchmark |
| **Agent 对话决策(工具选择)** | TAU-bench | — | 对话+工具调用组合评测 |
| **Agent 是否调用了你的定制工具** | **自己建** | BFCL 改写 | 没有公开数据集知道你的工具叫什么 |

---

## 二、评测框架/平台：它们给你什么能力，不给你什么

### 能力层级定义

```
Layer 0 — 监控/追踪      记录 Agent 做了什么（trace/log）
Layer 1 — LLM 输出评测    "Agent 的回复质量如何？"
Layer 2 — Agent 过程评测   "Agent 走了什么路径？工具选对了吗？"
Layer 3 — Agent 上下文评测 "在 Agent 自己的配置约束下，选择是否合理？"
```

---

### 2.1 框架全景对比

| 框架 | 类型 | 提供的能力层级 | 需要你自己写什么 | 最佳场景 |
|------|------|:---:|---|---|
| **LangSmith** | 托管平台 (LangChain 官方) | 0-2 | ✅ 评测逻辑你得自己写；框架给你 trace + 评分框架 + dashboard | LangChain 生态的 Agent，需要完整 trace + CI |
| **DeepEval** | 开源 Python | 0-2 | ⚠️ 内置 30+ 指标模板，但 ground truth 得你定义 | pytest 用户，想快速上 Agent 评测 |
| **Ragas** | 开源 Python | 0-2 | ⚠️ 内置 RAG + Agent 指标，支持实验管理 | RAG Agent，需要实验追踪 |
| **Arize Phoenix** | 开源 + 托管可选 | 0-2 | ⚠️ 内置评估模板(含工具选择)，自动 trace 注入 | 需要自托管+可观测性+评估一体化 |
| **Promptfoo** | 开源 CLI | 0-1 | ⚠️ 安全规则内置，评测规则你写 YAML | CI 中的安全/红队评测 |
| **Comet Opik** | 开源平台 | 0-2 | ⚠️ 内置评分器 + pytest 集成 | 工程化团队，需要生产告警 |
| **OpenAI Evals** | 开源框架 | 0-1 | ⚠️ YAML 配置式，偏 LLM 输出质量 | LLM 版本对比，低代码评测 |
| **Anthropic 方法论** | 方法论指南 | — | ✅ 给你设计原则，不给你代码 | 评建设计哲学 |

---

### 2.2 按你的需求：选什么框架？

| 你要做什么 | 首选框架 | 为什么 |
|-----------|---------|--------|
| **只测 LLM 输出质量** | OpenAI Evals / Promptfoo | 低代码，YAML 配置 |
| **测 Agent 工具调用+路径** | LangSmith / DeepEval | trace + 自定义指标 |
| **测 Agent + 生产监控** | Arize Phoenix / Comet Opik | 在线+离线一体化 |
| **测 Agent 在自有上下文下的工具选择** | **你现在搭的这个** | 无现成方案 |
| **CI 中的安全/红队** | Promptfoo | 内置安全规则 |
| **RAG + Agent 实验管理** | Ragas | 实验 workflow 最清晰 |

---

## 三、你现在搭的这个框架的定位

```
┌─────────────────────────────────────────────────────┐
│  公开可用的评测基础设施                               │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐          │
│  │  BFCL    │  │  GAIA    │  │ SWE-bench│  ...     │
│  │ LLM准入   │  │ 结果导向   │  │ 结果导向  │          │
│  └──────────┘  └──────────┘  └──────────┘          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐          │
│  │LangSmith │  │ DeepEval │  │Promptfoo │  ...     │
│  │trace+评分 │  │ 指标库    │  │ 红队      │          │
│  └──────────┘  └──────────┘  └──────────┘          │
├─────────────────────────────────────────────────────┤
│  你现在搭的 (Agent Context Eval)                      │
│  - Agent 自有 prompt + memory + toolset 注入         │
│  - 三层判定: 工具名→参数→上下文合理性                 │
│  - mock 模式验证框架逻辑                              │
│  - 关键能力: Layer3 识别"合理的不调用"                │
├─────────────────────────────────────────────────────┤
│  你还需要补的 (后续迭代)                              │
│  - GAIA 适配: 自家 Agent 跑 GAIA 任务，结果导向评分    │
│  - 自有任务集: task YAML + expected_tools + rubric    │
│  - LLM-as-Judge: 语义层面判断任务完成度               │
│  - CI 集成: pass@k 门禁 + 回归套件                   │
└─────────────────────────────────────────────────────┘
```

---

## 四、决策树：我要评测什么，应该怎么选？

```
你需要评什么？
│
├─ 评 LLM 基础 function calling
│   └─ BFCL 直接跑。这是你 main.py 原始模式在做的事。
│
├─ 评 Agent 端到端任务完成能力
│   ├─ 代码类 → SWE-bench Verified (Docker)
│   ├─ 网页操作类 → WebArena (Docker)
│   ├─ 通用推理类 → GAIA (无需特殊环境)
│   └─ 桌面操作类 → OSWorld (Ubuntu VM)
│   → 评分器看结果不看工具序列，Agent 可以用自己的工具
│
├─ 评 Agent 的工具选择是否正确
│   ├─ 裸 LLM 的 → BFCL（但只准入，不覆盖 Agent 上下文差异）
│   └─ Agent 自有上下文的 → 你现在搭的框架 + 自定义任务集
│       → 必须你自己标注 expected_tools
│
├─ 评 Agent 输出质量（对话/报告）
│   └─ LLM-as-Judge + 人工校准
│       → OpenAI Evals / DeepEval / LangSmith 都支持
│
└─ 评 Agent 安全/合规
    └─ Promptfoo（红队）+ 自定义规则引擎
```

---

## 五、关键提醒

1. **BFCL 是 LLM 的能力测试，不是 Agent 的能力测试。** 你 Agent 可能 LLM 底子在 BFCL 上 90 分，但加了你的 system prompt 后工具选择准确率跌到 60 分——这才是你要测的。

2. **结果导向 benchmark (GAIA/SWE-bench/WebArena) 适合验证你的 Agent"能不能干活"，但不适合验证"干活的姿势对不对"。** 前者是能力评测，后者是质量评测，需要不同的数据和评分器。

3. **没有一个公开框架能替代你自己的 eval suite。** 最佳实践是：公开数据集做准入 + 能力基线，自有任务集做领域验收 + 回归监控。两套并行。
