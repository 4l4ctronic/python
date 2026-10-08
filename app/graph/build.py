# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.routing import confidence_gate, route_by_intent, should_continue
from app.graph.state import ConversationState


def _builder() -> StateGraph:
    b = StateGraph(ConversationState)
    # 节点
    b.add_node("resolve_reference", nodes.resolve_reference)#指代消解(参数名，执行函数名)
    b.add_node("classify_intent", nodes.classify_intent)#意图识别
    b.add_node("retrieve_knowledge", nodes.retrieve_knowledge)#知识检索
    b.add_node("confidence_check", nodes.confidence_check)  # 实体节点(trace 门控);判断在其后条件边
    b.add_node("main_agent", nodes.main_agent)#主力agent
    b.add_node("agent_tools", nodes.agent_tools)#执行模型请求的工具
    b.add_node("complaint_reply", nodes.complaint_reply)#投诉、升级处理相关回复
    b.add_node("script_reply", nodes.script_reply)#预设话术回复
    b.add_node("fallback_reply", nodes.fallback_reply)#兜底回复
    b.add_node("fetch_order", nodes.fetch_order)#查询订单
    b.add_node("retrieve_policy", nodes.retrieve_policy)#检索相关政策
    b.add_node("log", nodes.log_node)#统一记录日志

    # 骨架:消解 → 意图 → 分流
    b.add_edge(START, "resolve_reference")#普通边：执行完 A，就执行 B
    b.add_edge("resolve_reference", "classify_intent")
    b.add_conditional_edges("classify_intent", route_by_intent, {
        "escalate": "complaint_reply",
        "fallback_script": "script_reply",
        "knowledge": "retrieve_knowledge",
        "refund_flow": "fetch_order",
        "business": "main_agent",
    })
    # 退款子流程确定性链:取单 → 检索政策 → 交主力 Agent 判能不能退
    b.add_edge("fetch_order", "retrieve_policy")
    b.add_edge("retrieve_policy", "main_agent")
    # 知识路:检索 → 生成前证据闸
    b.add_edge("retrieve_knowledge", "confidence_check")
    b.add_conditional_edges("confidence_check",confidence_gate, {
        "strong": "main_agent",
        "weak": "fallback_reply",
    })
    # 主力 Agent ReAct 环
    b.add_conditional_edges("main_agent", should_continue, {
        "continue": "agent_tools",
        "stop": "log",
    })
    b.add_edge("agent_tools", "main_agent")
    # 确定性出口 → 日志 → END
    b.add_edge("complaint_reply", "log")
    b.add_edge("script_reply", "log")
    b.add_edge("fallback_reply", "log")
    b.add_edge("log", END)
    return b


def build_graph(checkpointer=None):
    return _builder().compile(checkpointer=checkpointer)
