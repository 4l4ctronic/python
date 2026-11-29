"""固定当前阈值，复用线上检索与语义闸；逐题落盘并汇总决策指标。"""
import asyncio
import json
import pathlib
import time
from datetime import datetime

from app.config import settings
from app.core import selfcheck
from app.core.confidence import compute_evidence_confidence
from scripts.calibrate_confidence import ANSWERABLE, _OUT_DIR, _ROOT, _retrieve


async def evaluate_sample(sample, threshold, progress=None):
    hits = await _retrieve(sample, progress) if progress is not None else await _retrieve(sample)
    confidence = compute_evidence_confidence(hits)
    first_pass = bool(hits) and confidence.score >= threshold
    check = None
    if first_pass:
        if progress is not None:
            progress["stage"] = "self_check"
        check = await selfcheck.check_sufficient(
            sample["query"], [f"{h['question']} {h['answer']}" for h in hits])
    return {
        "query": sample["query"], "bucket": sample["bucket"],
        "answerable": sample["bucket"] in ANSWERABLE,
        "score": confidence.score, "signals": confidence.signals,
        "first_pass": first_pass,
        "final_pass": first_pass and bool(check["useful"]),
        "self_check": check, "evidence": hits,
    }


def metrics(rows, decision):
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    tp = sum(r[decision] for r in positive)
    fp = sum(r[decision] for r in negative)
    return {
        "answerable_count": len(positive), "absent_count": len(negative),
        "true_positive": tp, "false_negative": len(positive) - tp,
        "false_positive": fp, "true_negative": len(negative) - fp,
        "pass_rate": tp / len(positive) if positive else None,
        "false_reject_rate": 1 - tp / len(positive) if positive else None,
        "leak_rate": fp / len(negative) if negative else None,
    }


async def evaluate(resume=None, concurrency=3, sample_timeout=300):
    samples = [json.loads(line) for line in
               (_ROOT / "tests/data/eval_ch04.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    for sample in samples:
        if sample["bucket"] not in ANSWERABLE | {"D_absent"}:
            raise ValueError(f"未知评估类别: {sample['bucket']}")
    threshold = settings.evidence_confidence_threshold
    run_dir = pathlib.Path(resume).resolve() if resume else _OUT_DIR / (
        "gates_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=bool(resume))
    print(f"阈值={threshold}，题数={len(samples)}，并发={concurrency}，单题超时={sample_timeout}s，报告目录={run_dir}", flush=True)
    semaphore = asyncio.Semaphore(concurrency)
    rows, errors = [], []
    if resume:
        saved = {}
        for line in (run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            index = row["index"]
            if not 0 <= index < len(samples) or row["query"] != samples[index]["query"] or row["bucket"] != samples[index]["bucket"]:
                raise ValueError("续跑数据与当前评估集不一致")
            if "error" not in row:
                if row["first_pass"] != (bool(row["evidence"]) and row["score"] >= threshold):
                    raise ValueError("当前阈值与已有结果不一致")
                saved[index] = row
        rows = list(saved.values())
    done = {row["index"] for row in rows}
    with (run_dir / "samples.jsonl").open("a" if resume else "w", encoding="utf-8") as output:
        async def one(index, sample):
            async with semaphore:
                progress = {"stage": "starting"}
                started = time.monotonic()
                try:
                    async with asyncio.timeout(sample_timeout):
                        row = await evaluate_sample(sample, threshold, progress)
                    rows.append(row)
                except Exception as exc:
                    row = {"query": sample["query"], "bucket": sample["bucket"],
                           "error": type(exc).__name__, "stage": progress["stage"]}
                    errors.append(row)
                row["elapsed_seconds"] = round(time.monotonic() - started, 2)
                row["index"] = index
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(f"完成 {len(rows) + len(errors)}/{len(samples)}，异常 {len(errors)}",
                      flush=True)
        await asyncio.gather(*(one(i, sample) for i, sample in enumerate(samples) if i not in done))
    report = {
        "threshold": threshold, "concurrency": concurrency, "sample_timeout": sample_timeout, "dataset": "tests/data/eval_ch04.jsonl",
        "total": len(samples), "completed": len(rows), "errors": errors,
        "complete": not errors, "first_gate": metrics(rows, "first_pass"),
        "double_gate": metrics(rows, "final_pass"),
        "semantic_corrected_leaks": sum(
            not r["answerable"] and r["first_pass"] and not r["final_pass"] for r in rows),
        "semantic_added_false_rejects": sum(
            r["answerable"] and r["first_pass"] and not r["final_pass"] for r in rows),
        "semantic_failures": sum(
            bool(r["self_check"]) and r["self_check"]["reason"] == "证据自评失败"
            for r in rows),
        "note": "现有阈值选择集上的决策指标；检索异常排除并单列，语义闸异常按线上逻辑拒绝。",
    }
    (run_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"逐题证据及判断见 {run_dir / 'samples.jsonl'}", flush=True)
    return 1 if errors else 0
