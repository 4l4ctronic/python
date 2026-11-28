"""精排证据门槛：单问题取最高分，多问题取各自最高分的最低值。"""
from dataclasses import dataclass


@dataclass
class EvidenceConfidence:
    score: float
    signals: dict


def compute_evidence_confidence(hits: list[dict]) -> EvidenceConfidence:
    top1 = max((float(h.get("rerank_score", 0.0)) for h in hits), default=0.0)
    scores = hits[0].get("subquery_top_scores", [top1]) if hits else [0.0]
    return EvidenceConfidence(
        min(scores),
        {"top1_score": top1, "subquery_top_scores": scores,
         "subqueries": hits[0].get("subqueries", []) if hits else []},
    )


def snapshot_from_hits(hits: list[dict], top_n: int = 3) -> list[dict]:
    """落池召回快照的统一出口:Top N 的原文与得分(审核页给人看的那份)。"""
    return [{"question": h.get("question", ""), "answer": h.get("answer", ""),
             "rerank_score": float(h.get("rerank_score", 0.0)),
             "section_path": h.get("section_path", "")}
            for h in hits[:top_n]]
