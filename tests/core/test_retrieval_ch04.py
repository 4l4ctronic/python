import pytest

from app.core import retrieval


def test_arrange_head_tail():
    # 输入按相关度降序 [a,b,c,d,e] → a 首、b 尾、剩 c,d,e 居中
    out = retrieval.arrange_head_tail(["a", "b", "c", "d", "e"])
    assert out[0] == "a" and out[-1] == "b"
    assert set(out[1:-1]) == {"c", "d", "e"}


@pytest.mark.asyncio
async def test_strategy_vector(monkeypatch):
    async def fake_embed(q): return [0.1] * 1024
    monkeypatch.setattr("app.core.embeddings.embed_query", fake_embed)
    called = {}
    def fake_dense(client, vec, top_k, category=None, collection="knowledge"):
        called["dense"] = True
        return [{"id": 1, "score": 0.9, "question": "q", "answer": "a",
                 "section_path": "p", "content_type": "faq", "category": "运费"}]
    monkeypatch.setattr("app.kb.milvus_client.dense_search", fake_dense)
    monkeypatch.setattr("app.kb.milvus_client.ensure_collection", lambda *a, **k: None)
    out = await retrieval.search_knowledge("运费", strategy="vector", client=object(), split=False)
    assert called.get("dense") and out[0]["id"] == 1


@pytest.mark.asyncio
async def test_strategy_hybrid_rerank(monkeypatch):
    async def fake_embed(q): return [0.1] * 1024
    monkeypatch.setattr("app.core.embeddings.embed_query", fake_embed)
    monkeypatch.setattr("app.kb.milvus_client.ensure_collection", lambda *a, **k: None)
    def fake_hybrid(client, vec, text, top_k, recall=50, category=None, collection="knowledge"):
        return [
            {"id": 1, "score": 0.5, "question": "运费", "answer": "满99包邮",
             "section_path": "p1", "content_type": "faq", "category": "运费"},
            {"id": 2, "score": 0.4, "question": "型号", "answer": "Pro自动清理",
             "section_path": "p2", "content_type": "manual", "category": "商品"},
        ]
    monkeypatch.setattr("app.kb.milvus_client.hybrid_search", fake_hybrid)
    async def fake_rerank(q, docs, top_n=None):
        return [(1, 0.95), (0, 0.2)]  # 第 2 条(index1)最相关
    monkeypatch.setattr("app.core.rerank.rerank", fake_rerank)
    out = await retrieval.search_knowledge("Pro 型号", strategy="hybrid_rerank", client=object(), split=False)
    assert out[0]["id"] == 2 and out[0]["rerank_score"] == 0.95


@pytest.mark.asyncio
async def test_split_preserves_missing_question_score(monkeypatch):
    from app.core.confidence import compute_evidence_confidence

    async def split(q):
        return ["运费规则", "会员权益"]
    monkeypatch.setattr(retrieval.query_understanding, "split_questions", split)
    monkeypatch.setattr(retrieval.settings, "subquery_split", True)
    async def embed(q):
        return [0.1]
    monkeypatch.setattr(retrieval.embeddings, "embed_query", embed)
    monkeypatch.setattr(retrieval.milvus_client, "ensure_collection", lambda *a, **k: None)
    def search(client, vec, text, *a):
        return [{"id": 1, "question": "运费", "answer": "规则", "section_path": "运费"}] if text == "运费规则" else []
    monkeypatch.setattr(retrieval.milvus_client, "hybrid_search", search)
    async def rank(q, docs, top_n=None):
        return [(0, 0.95)] if docs else []
    monkeypatch.setattr(retrieval.rerank, "rerank", rank)
    hits = await retrieval.search_knowledge("运费和会员", client=object())
    assert hits[0]["subqueries"] == ["运费规则", "会员权益"]
    assert compute_evidence_confidence(hits).score == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("questions, expected", [
    ([" 运费 ", "会员权益"], ["运费", "会员权益"]),
    ([], ["原问题"]),
    (["一", "二", "三", "四"], ["原问题"]),
])
async def test_llm_split_validation(monkeypatch, questions, expected):
    from langchain_core.runnables import RunnableLambda
    from app.core import query_understanding as qu
    monkeypatch.setattr(qu.llm, "structured",
                        lambda schema, **kwargs: RunnableLambda(lambda _: schema(questions=questions)))
    assert await qu.split_questions("原问题") == expected


@pytest.mark.asyncio
async def test_llm_split_failure_falls_back(monkeypatch):
    from app.core import query_understanding as qu
    def fail(schema, **kwargs):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(qu.llm, "structured", fail)
    assert await qu.split_questions("原问题") == ["原问题"]
