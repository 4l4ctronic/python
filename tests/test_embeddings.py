from app.core import embeddings


class _FakeEmb:
    def __init__(self, vec):
        self.embedding = vec


class _FakeResp:
    def __init__(self, vecs):
        self.data = [_FakeEmb(v) for v in vecs]


class _FakeEmbeddings:
    def __init__(self):
        self.calls = []

    async def create(self, model, input):
        self.calls.append((model, list(input)))
        return _FakeResp([[float(i), 0.0, 1.0] for i, _ in enumerate(input)])


class _FakeClient:
    def __init__(self):
        self.embeddings = _FakeEmbeddings()


async def test_embed_texts_passes_model_and_input(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(embeddings, "_client", lambda: fake)
    out = await embeddings.embed_texts(["a", "b"])
    assert out == [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    assert fake.embeddings.calls == [("BAAI/bge-m3", ["a", "b"])]


async def test_embed_query_returns_single_vector(monkeypatch):
    monkeypatch.setattr(embeddings, "_client", lambda: _FakeClient())
    v = await embeddings.embed_query("邮费")
    assert v == [0.0, 0.0, 1.0]


async def test_bad_request_logs_input_without_credentials(monkeypatch, caplog):
    import logging
    import httpx
    import pytest
    from openai import BadRequestError
    from unittest.mock import AsyncMock
    request = httpx.Request("POST", "https://example.invalid/v1/embeddings",
                           headers={"Authorization": "Bearer secret-test"})
    response = httpx.Response(400, request=request,
                              headers={"x-siliconcloud-trace-id": "trace-test"})
    error = BadRequestError("invalid parameter", response=response, body={"code": 20015})
    fake = _FakeClient()
    fake.embeddings.create = AsyncMock(side_effect=error)
    monkeypatch.setattr(embeddings, "_client", lambda: fake)
    monkeypatch.setattr(embeddings.asyncio, "sleep", AsyncMock())
    with caplog.at_level(logging.WARNING), pytest.raises(BadRequestError):
        await embeddings.embed_query("失败子问题")
    assert "失败子问题" in caplog.text
    assert "trace-test" in caplog.text
    assert "secret-test" not in caplog.text


async def test_transient_20015_recovers(monkeypatch):
    import httpx
    from openai import BadRequestError
    from unittest.mock import AsyncMock
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid"))
    error = BadRequestError("invalid", response=response, body={"code": 20015})
    fake = _FakeClient()
    fake.embeddings.create = AsyncMock(side_effect=[error, _FakeResp([[1.0]])])
    monkeypatch.setattr(embeddings, "_client", lambda: fake)
    monkeypatch.setattr(embeddings.asyncio, "sleep", AsyncMock())
    assert await embeddings.embed_query("原文") == [1.0]
    assert fake.embeddings.create.await_count == 2


async def test_other_bad_request_is_not_retried(monkeypatch):
    import httpx
    import pytest
    from openai import BadRequestError
    from unittest.mock import AsyncMock
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid"))
    error = BadRequestError("invalid", response=response, body={"code": 123})
    fake = _FakeClient()
    fake.embeddings.create = AsyncMock(side_effect=error)
    monkeypatch.setattr(embeddings, "_client", lambda: fake)
    with pytest.raises(BadRequestError):
        await embeddings.embed_query("原文")
    assert fake.embeddings.create.await_count == 1
