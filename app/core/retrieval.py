from app.config import settings
from app.core import embeddings, rerank, query_understanding
from app.kb import milvus_client

def _merge_round_robin(lists: list[list[dict]]) -> list[dict]:
    """各子问题轮流出证据，按文档块去重，优先保留各自首条。"""
    out, seen = [], set()
    for i in range(max((len(group) for group in lists), default=0)):
        for group in lists:
            if i >= len(group):
                continue
            hit = group[i]
            key = hit.get("id") or (hit.get("section_path", ""), hit.get("question", ""))
            if key not in seen:
                seen.add(key)
                out.append(hit)
    return out


def arrange_head_tail(items: list) -> list:
    """最相关放首、次相关放尾,其余按序居中(缓解 lost-in-the-middle)。"""
    if len(items) <= 2:
        return items
    return [items[0], *items[2:], items[1]]


async def search_knowledge(
    query: str, strategy: str = "hybrid_rerank", top_k: int | None = None,
    category: str | None = None, client=None, collection: str = "knowledge",
    bm25_text: str | None = None, split: bool = True,
) -> list[dict]:
    """strategy: vector | bm25 | hybrid | hybrid_rerank。
    返回最终排序的 hit(hybrid_rerank 含 rerank_score);不做首尾组装(调用侧按需)。

    query:dense 向量化与重排用的标准问法。bm25_text:BM25/sparse 检索文本(默认同 query);
    调用侧传入「标准问法 + 同义词扩展」只作用于 BM25 一侧,不污染 dense query(spec §2)。

    所有 Milvus 同步调用(建集合/检索)经 milvus_client.acall 固定到专用单线程执行,
    客户端也在该线程惰性创建 —— 规避 gRPC 客户端跨线程共享在 async server 下的间歇空返回。
    """
    top_k = top_k or settings.rerank_top_k
    bt = bm25_text or query  # BM25 检索文本;dense 始终用干净的 query

    # LLM 按独立问题拆分，各自检索，保留每项的最高精排分。
    if split and settings.subquery_split:
        clauses = await query_understanding.split_questions(query)
        if len(clauses) >= 2:
            per = [await search_knowledge(c, strategy=strategy, top_k=top_k,
                                          category=category, client=client,
                                          collection=collection, split=False)
                   for c in clauses]
            merged = _merge_round_robin(per)[:max(top_k, len(clauses))]
            if strategy == "hybrid_rerank":
                scores = [max((h["rerank_score"] for h in group), default=0.0)
                          for group in per]
                for hit in merged:
                    hit["subquery_top_scores"] = scores
                    hit["subqueries"] = clauses
            return merged

    if strategy == "bm25":
        def work():
            c = client or milvus_client.get_client()
            milvus_client.ensure_collection(c, collection=collection)
            return milvus_client.bm25_search(c, bt, top_k, category, collection)
        return await milvus_client.acall(work)

    if strategy == "vector":
        vec = await embeddings.embed_query(query)

        def work():
            c = client or milvus_client.get_client()
            milvus_client.ensure_collection(c, collection=collection)
            return milvus_client.dense_search(c, vec, top_k, category, collection)
        return await milvus_client.acall(work)

    # hybrid / hybrid_rerank:dense 用 query 向量、BM25 用 bt,先混合召回 recall_top_k
    vec = await embeddings.embed_query(query)

    def work():
        c = client or milvus_client.get_client()
        milvus_client.ensure_collection(c, collection=collection)
        return milvus_client.hybrid_search( 
            c, vec, bt, settings.recall_top_k, settings.recall_top_k, category, collection)
    hits = await milvus_client.acall(work)#具体返回内容见 milvus_client.py 的 hybrid_search 函数

    if strategy == "hybrid":
        return hits[:top_k]

    # hybrid_rerank:对召回结果精排(rerank 走上游 async,不进 Milvus 线程)
    docs = [f"{h['question']} {h['answer']}" for h in hits]
    ranked = await rerank.rerank(query, docs, top_n=top_k)
    out = []
    for idx, score in ranked:
        h = dict(hits[idx]); h["rerank_score"] = score
        out.append(h)
    return out
