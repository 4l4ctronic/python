# 智能客服 Agent

面向电商咨询场景的智能客服系统，支持政策问答、订单与物流查询、售后流程及人工转接。系统采用 LangGraph 编排 Workflow 与 Agent，结合混合检索、证据门控和工具执行治理，控制回答与业务操作的可靠性。

## 技术栈

FastAPI + LangGraph / LangChain + SQLAlchemy / MySQL + Milvus。

聊天、嵌入、重排三组上游各自直连，没有网关那一层。模型名和地址都在 `.env` 里配
(`CHAT_*` / `EMBED_*` / `RERANK_*` 三组)，换供应商、换模型不用改代码。

## 运行

需要 Python 3.12+、uv、Docker Compose v2（支持 --wait）、Bash、Make 和 curl。
Windows 用户请在 WSL 中执行，并确保能够访问 Docker。以下命令在仓库根目录执行。

```bash
uv sync
cp .env.example .env
```

编辑 `.env`，填写 CHAT_* / EMBED_* / RERANK_* 三组模型配置，核对数据库与 Milvus 地址。
随后启动依赖并等待健康检查通过：

```bash
docker compose up -d --wait --wait-timeout 300
```

MySQL 使用全新数据卷首次启动时，自动执行 sql/ 中的建表、迁移和测试数据脚本。
已有数据库如需重新导入业务测试数据，可在 MySQL 就绪后执行 `make seed`。
首次运行需构建知识库，建库依赖 MySQL，向量化还依赖 Milvus 与可用的嵌入服务。

```bash
make kb-build
make kb-vectorize
make dev                 # MCP :8101/:8102 + 应用 :8000
```

浏览器打开 <http://localhost:8000> 就是聊天页。
`make dev` 在前台运行，执行评测时请另开终端。

## 架构设计

系统使用 LangGraph 编排客服处理流程，将 9 类用户意图映射到 5 条处理路径。
Workflow 固定执行必要的业务步骤，Agent 基于查询结果和知识证据完成判断、
工具调用及回复生成。

### 核心处理流程

```mermaid
flowchart TD
    Input[用户消息] --> Resolve[指代消解]
    Resolve --> Intent[意图识别与路由]

    Intent -->|商品咨询| Retrieve[知识检索]
    Retrieve --> Gate{证据充分性检查}
    Gate -->|通过| Agent[主力 Agent]
    Gate -->|未通过| Fallback[人工兜底回复]

    Intent -->|退款退货 / 售后| Order[查询订单]
    Order --> Policy[检索售后政策]
    Policy --> Agent

    Intent -->|订单 / 物流 / 人工| Agent
    Intent -->|投诉| Complaint[投诉升级回复]
    Intent -->|闲聊 / 其他| Script[预设话术回复]

    Agent -->|请求工具调用| Tools[统一工具执行引擎]
    Tools --> Builtin[内置工具]
    Tools --> MCP[MCP 业务工具]
    Builtin --> Result[工具结果回传]
    MCP --> Result
    Result --> Agent

    Agent -->|完成回复或达到步数上限| Log[统一记录]
    Fallback --> Log
    Complaint --> Log
    Script --> Log
    Log --> End[结束本轮处理]
```

### Workflow 与 Agent 协作

退款退货、售后咨询采用固定的“查询订单 → 检索政策 → Agent 判断”流程，
确保 Agent 获得必要的业务上下文。商品咨询先完成知识检索与证据检查，
证据通过后进入 Agent，证据不足时进入人工兜底分支。

订单、物流及人工请求由 Agent 按需调用工具。Agent 通过工具调用与结果反馈
形成执行循环，并设置最大执行步数，控制循环次数。

对应实现：[图编排](app/graph/build.py)、
[意图路由](app/graph/routing.py)、
[业务节点](app/graph/nodes.py)。

### 混合检索与证据门控

知识检索采用 BGE-M3 向量召回与 BM25 关键词召回，通过 RRF 融合候选结果，
再由 BGE-Reranker 重排。

对于包含多个独立信息需求的问题，分别检索并计算各子问题的最高精排分，
取其中最低值作为整轮证据分数，检查每个子问题是否获得有效证据。
通过分数门槛后，继续进行语义层面的证据充分性校验，
判断检索内容能否支持对原问题的回答。

阈值通过评测集扫描分析，结合可回答问题通过率与知识库外问题放行率选择配置。

运行 `make calibrate-confidence` 扫描阈值。本轮 300 题中，按 Youden J 指标推荐
**0.25**，对应可答通过率 **92.5%**、应拒放行率 **3.3%**。
当前代码默认阈值 **0.55** 对应可答通过率 **83.3%**、应拒放行率 **0%**。
运行时配置可能被环境变量覆盖。
完整结果见 [阈值报告](data/ch09/reports/confidence_calibration.txt)。

对应实现：[核心检索与校验模块](app/core/)、
[证据评分](app/core/confidence.py)。

### 工具执行治理

内置工具与 MCP 工具通过统一注册表提供给 Agent，所有 Agent 工具调用
进入统一执行引擎，依次完成参数校验、写操作确认检查、
系统身份参数注入、超时控制和审计记录。

读工具可针对网络或超时等暂时性故障按配置重试。
写工具关闭自动重试，避免在执行结果不明确时重复提交。
当前创建工单操作通过用户确认后执行。

对应实现：[工具注册表](app/tools/registry.py)、
[执行引擎](app/tools/engine.py)。

### 上下文管理与知识迭代

系统采用分层上下文管理，结合异步摘要和工具结果裁剪，
保留多轮对话关键信息并控制上下文开销。

测试及用户交互中的未解决问题进入知识迭代流程，
经人工审核后回填知识库。RoBERTa 多标签主题分类器用于分析
问题池的主题分布，帮助定位知识缺口。

对应实现：[上下文与知识迭代模块](app/core/)、
[知识库处理](app/kb/)、
[主题分类流水线](scripts/ch10/)。

## 评测结果

自建评测集共 300 题，政策、型号、口语、跨文档及知识库外问题各 60 题。检索指标在前四类共 240 道可回答问题上统计。

| 检索策略 | Recall@5 | MRR |
| --- | ---: | ---: |
| 纯向量检索 | 98.1% | 84.7% |
| BM25 | 92.2% | 79.9% |
| 混合检索 | 96.0% | 83.5% |
| 混合检索 + 重排 | **98.8%** | **90.6%** |

混合检索加重排的答案覆盖度为 **96.5%**，完整 RAG 管线对 60 道知识库外问题
正确拒答 **60/60**。生成指标由模型判分，结果对应本轮自建评测集。

参见 [评测集](tests/data/eval_ch04.jsonl)、
[可读报告](data/ch04/reports/rag_eval.txt)、
[结构化结果](data/ch04/reports/rag_eval.json)。

完成知识库构建，并确保 MySQL、Milvus 和三组模型服务可用后运行：

```bash
make eval-check
make eval-rag
make calibrate-confidence
```

上述命令分别检查评测集、运行四策略评测、扫描证据阈值。
评测会调用模型服务并更新本地报告，结果可能随模型、知识库及配置变化。
阈值扫描使用同一评测集，其结果用于配置选择。

主题分类器在 161 条留出测试样本上取得 **96.4% micro-F1**，分类阈值 0.45
由验证集选出，见 [分类评测报告](data/ch10/reports/eval_report.md)。
