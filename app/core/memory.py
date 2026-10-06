# 来源：公众号@小林coding
# 后端八股网站：xiaolincoding.com
# Agent网站：xiaolinnote.com
# 简历模版：jianli.xiaolinnote.com
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages


class SessionStore:
    """内存会话存储,session_id -> 消息列表。本章不做持久化。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}

    def get(self, session_id: str) -> list[BaseMessage]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, *messages: BaseMessage) -> None:
        self._sessions.setdefault(session_id, []).extend(messages)


def trim_history(messages: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:#trim_history 从尾部往前保留，直到不超过 max_tokens。start_on="human" 保证裁完后仍以用户消息开头，allow_partial=False 表示不把单条消息截断一半。
    return trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        allow_partial=False,
    )


# ---- ch07 锚点切窗 + 摘要注入(双层上下文的滑窗层)----

_DB_ID_PREFIX = "db-"


def _db_msg_id(m: BaseMessage) -> int | None:
    """从消息 id 解出 MySQL 消息 id(入口约定 HumanMessage.id=f"db-{msg_id}");非锚点返回 None。"""
    mid = getattr(m, "id", None)
    if isinstance(mid, str) and mid.startswith(_DB_ID_PREFIX):
        try:
            return int(mid[len(_DB_ID_PREFIX):])
        except ValueError:
            return None
    return None


def build_window(messages: list[BaseMessage], summary_upto_msg_id: int,
                 max_tokens: int) -> list[BaseMessage]:
    """滑动窗口:摘要边界锚点切窗(第一条 db-id > 边界的用户消息起)+ trim_messages token 兜底。
    锚点缺失(旧会话)/边界为 0 → 整段进 trim,退化纯 token 裁剪;裁到空宁可超预算回退原窗。
    只在调模型前现拼,不改 State。"""
    """
    messages:  H(db-1) A  H(db-3) A T A  H(db-7) A  H(db-9)
    summary_upto_msg_id = 5              窗口起点      本轮最新提问
    summary 已覆盖 db-1 ~ db-5
    按摘要边界切：从前往后找第一条 DB id 大于边界的 HumanMessage，从它开始截取。上面的例子会从 H(db-7) 开始，得到 [H7, A, H9]。这样做是为了避免摘要和原文重复。
    为什么只认 Human 当起点：一来只有它带 id；二来从用户消息开始才是一个完整的轮次，不会把 AI(tool_calls) 和对应的 ToolMessage 拆开。孤立的 ToolMessage 喂给模型会报错。
    如果边界为 0，或者是没有锚点的旧会话，start 保持 0，整段消息都交给下一步处理，相当于退化成纯 token 裁剪。
    """
    start = 0
    if summary_upto_msg_id:
        for i, m in enumerate(messages):
            if isinstance(m, HumanMessage):
                did = _db_msg_id(m)
                if did is not None and did > summary_upto_msg_id:
                    start = i
                    break
    window = messages[start:]
    trimmed = trim_history(window, max_tokens=max_tokens)
    return trimmed or window


def summary_line(summary: str | None) -> str:
    """coref/意图的历史文本前缀:单行摘要;无摘要空串。"""
    return f"(早前对话摘要:{summary})" if summary else ""


def summary_system(summary: str | None) -> SystemMessage | None:
    """main_agent 拼装用:摘要 system 消息(紧跟人设 system);无摘要 None。"""
    if not summary:
        return None
    return SystemMessage(f"## 早前对话摘要(更早轮次已压缩,其中事实可信)\n{summary}")
