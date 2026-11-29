# 智能客服 Agent

面向电商咨询场景的智能客服系统，支持政策问答、订单与物流查询、售后流程及人工转接。系统采用 LangGraph 编排 Workflow 与 Agent，结合混合检索、证据门控和工具执行治理，控制回答与业务操作的可靠性。

## 技术栈

FastAPI + LangGraph / LangChain + SQLAlchemy / MySQL + Milvus。

聊天、嵌入、重排三组上游各自直连，没有网关那一层。模型名和地址都在 `.env` 里配
(`CHAT_*` / `EMBED_*` / `RERANK_*` 三组)，换供应商、换模型不用改代码。

## 运行

```bash
cp .env.example .env      # 填 CHAT_* / EMBED_* / RERANK_* 三组
docker compose up -d      # MySQL
make seed                 # 灌业务测试数据
make dev                  # 依赖容器 + MCP :8101/:8102 + 应用 :8000
```

浏览器打开 <http://localhost:8000> 就是聊天页。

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


### 知识检索的精排门槛

查询改写后，由大模型按独立信息需求拆分问题并补齐共同上下文，
最多三项；拆分失败或结果不合法时使用完整原问题。
各问题分别混合检索、精排，每项取最高精排分，再取最低值作为整轮证据分数。
某项没有证据时其分数为零。分数低于阈值进入现有人工兜底分支，
通过后由原有语义闸核验证据是否足以回答原始问题。

运行 `make calibrate-confidence` 使用现有评估集扫描 0.05～0.95（步长 0.01），
选择 Youden J 最大的阈值。本轮 300 题选出 0.55，可答通过率 83.3%，
应拒放行率 0%；这些是选阈值所用评估集上的门槛指标，语义闸在其后执行。
报告见 `data/ch09/reports/confidence_calibration.json`。
