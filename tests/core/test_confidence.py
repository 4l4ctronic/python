"""ch09 置信度闸:逐问题最高精排分取最低值,纯函数可复现。"""
import pytest

from app.core.confidence import EvidenceConfidence, compute_evidence_confidence, snapshot_from_hits


def _hit(score, q="退货运费谁出", a="满99包邮,退货运费买家承担"):
    return {"question": q, "answer": a, "rerank_score": score,
            "section_path": "售后 / 退货", "id": 1, "content_type": "faq"}


def test_empty_hits_zero_confidence():
    assert compute_evidence_confidence([]).score == 0.0


def test_single_query_uses_max_even_when_unsorted():
    assert compute_evidence_confidence([_hit(0.2), _hit(0.9)]).score == 0.9


def test_multi_query_uses_weakest_top_score():
    hit = _hit(0.9)
    hit["subquery_top_scores"] = [0.9, 0.25]
    assert compute_evidence_confidence([hit]).score == 0.25


def test_missing_subquery_blocks():
    hit = _hit(0.95)
    hit["subquery_top_scores"] = [0.95, 0.0]
    assert compute_evidence_confidence([hit]).score == 0.0


def test_snapshot_from_hits_top3_shape():
    hits = [_hit(0.9), _hit(0.8), _hit(0.7), _hit(0.6)]
    snap = snapshot_from_hits(hits)
    assert len(snap) == 3
    assert snap[0] == {"question": "退货运费谁出", "answer": "满99包邮,退货运费买家承担",
                       "rerank_score": 0.9, "section_path": "售后 / 退货"}


def test_snapshot_empty_hits():
    assert snapshot_from_hits([]) == []
