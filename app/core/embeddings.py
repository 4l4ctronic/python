import asyncio
import logging

from openai import AsyncOpenAI, BadRequestError

from app.config import settings

logger = logging.getLogger(__name__)

_CLIENT: AsyncOpenAI | None = None


def _client() -> AsyncOpenAI:
    """直连嵌入上游(硅基流动的 bge-m3,OpenAI 兼容)。
    进程内单例:复用同一 httpx 连接池,避免每次 embed 新建客户端累积连接/fd。"""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = AsyncOpenAI(base_url=settings.embed_base_url, api_key=settings.embed_api_key)
    return _CLIENT


async def embed_texts(texts: list[str]) -> list[list[float]]:
    for attempt in range(3):
        try:
            resp = await _client().embeddings.create(model=settings.embed_model, input=texts)
            break
        except BadRequestError as exc:
            body = exc.body if isinstance(exc.body, dict) else {}
            retryable = body.get("code") == 20015
            logger.warning(
                "embedding 请求被拒绝 model=%s lengths=%s input=%r "
                "request_id=%s trace_id=%s attempt=%s retry=%s",
                settings.embed_model, [len(text) for text in texts], texts,
                exc.request_id, exc.response.headers.get("x-siliconcloud-trace-id"),
                attempt + 1, retryable and attempt < 2,
            )
            if not retryable or attempt == 2:
                raise
            # 相同有效文本曾返回 20015 后原样成功，仅对此错误有限退避重试。
            await asyncio.sleep(2 ** attempt)
    return [d.embedding for d in resp.data]


async def embed_query(text: str) -> list[float]:
    return (await embed_texts([text]))[0]
