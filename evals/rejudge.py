"""Re-score EXISTING eval traces with the (fixed) LLM judge - answers are NOT generated again,
so this only uses the judge model's quota.

    python -m evals.rejudge --runs evals/results/20261121_110006_v6.jsonl evals/results/<stamp>_v0.jsonl

Writes <run>.rejudged.jsonl next to each file and prints a comparison table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import settings  # noqa: E402
from evals.judge import judge_correctness, judge_faithfulness  # noqa: E402
from evals.run_evals import mean, to_markdown  # noqa: E402
from pipeline import VERSION_NAMES  # noqa: E402
from retrieval.store import read_jsonl  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="trace files from evals/results/")
    ap.add_argument("--testset", default=str(Path(__file__).parent / "testset.jsonl"))
    ap.add_argument("--sleep", type=float, default=2.0)
    args = ap.parse_args()

    from generation.llm import LLM, judge_providers

    chunks = {c["chunk_id"]: c for c in read_jsonl(settings.processed_dir / "chunks.jsonl")}
    expected = {t["id"]: t for t in read_jsonl(Path(args.testset))}
    jp = judge_providers()
    judge = LLM(providers=jp, timeout=settings.judge_timeout)
    judge_name = f"{jp[0].name}/{jp[0].fast_model if settings.judge_use_fast_model else jp[0].model}"
    print(f"Judge: {judge_name}  (timeout {settings.judge_timeout:.0f}s)")
    rows = []
    for run in args.runs:
        run = Path(run)
        traces = read_jsonl(run)
        # RESUME: if this run was partly re-judged before by the SAME judge, keep those results
        done_path = run.with_suffix(".rejudged.jsonl")
        if done_path.exists():
            done = {t["id"]: t for t in read_jsonl(done_path) if t.get("judge_model") == judge_name}
            if done:
                print(f"  resuming: {len(done)} questions already judged by {judge_name}")
                traces = [done.get(t["id"], t) for t in traces]
        version = traces[0]["version"] if traces else "?"
        print(f"\n=== re-judging {run.name} ({version}) ===")
        out, stopped, failed = [], False, 0
        for i, t in enumerate(traces, 1):
            if stopped or t.get("type") == "not_in_corpus" or "error" in t or t.get("not_found") or not t.get("answer"):
                out.append(t)
                continue
            if t.get("judge_model") == judge_name:  # already judged (resume)
                out.append(t)
                continue
            sources = [chunks[r["chunk_id"]] for r in t.get("retrieved", []) if r["chunk_id"] in chunks]
            if len(sources) != len(t.get("retrieved", [])):
                print(f"  [{i}] warning: some chunks not found - was the index rebuilt after this run?")
            try:
                f = judge_faithfulness(judge, t["answer"], sources)
                c = judge_correctness(judge, t["question"], t["answer"], expected.get(t["id"], {}).get("expected_answer", ""))
            except Exception as e:
                if "DAILY_LIMIT" in str(e):
                    print(f"  STOPPED at {i}: judge daily quota used up - re-run later.")
                    stopped = True
                    out.append(t)
                    continue
                print(f"  [{i}] judge failed: {str(e)[:120]}")
                failed += 1
                # drop any OLD scores so an unjudged answer is never counted in the table
                out.append({k: v for k, v in t.items() if k not in ("judge_model", "correct", "faithful")})
                continue
            changed = (t.get("faithful"), t.get("correct")) != (float(f["pass"]), float(c["pass"]))
            t = {**t, "faithful": float(f["pass"]), "faithful_reason": f["reason"],
                 "correct": float(c["pass"]), "correct_reason": c["reason"], "judge_model": judge_name}
            out.append(t)
            print(f"  [{i}/{len(traces)}] correct={t['correct']:.0f} faithful={t['faithful']:.0f}"
                  f"{'  (changed)' if changed else ''}  {t['question'][:60]}")
            time.sleep(args.sleep)
        new_path = run.with_suffix(".rejudged.jsonl")
        with open(new_path, "w", encoding="utf-8") as fh:
            for t in out:
                fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        fact = [t for t in out if t.get("type") != "not_in_corpus" and "error" not in t]
        neg = [t for t in out if t.get("type") == "not_in_corpus" and "error" not in t]
        rows.append({
            "version": version, "name": VERSION_NAMES.get(version, version), "n": len(out), "errors": 0,
            "hit@1": mean([t.get("hit@1") for t in fact]), "hit@k": mean([t.get("hit@k") for t in fact]),
            "mrr": mean([t.get("mrr") for t in fact]), "candidate_recall": mean([t.get("candidate_recall") for t in fact]),
            "citation_hit": mean([t.get("citation_hit") for t in fact]), "correct": mean([t.get("correct") for t in fact]),
            "faithful": mean([t.get("faithful") for t in fact]),
            "wrongly_abstained": mean([t.get("wrongly_abstained") for t in fact]),
            "abstain_when_unanswerable": mean([t.get("abstained") for t in neg]),
            "avg_latency_s": mean([t.get("latency") for t in out]), "avg_llm_calls": None, "complete": not stopped and not failed,
        })
        print(f"  saved {new_path.name}" + (f"  ({failed} judge failures - run the same command again to retry only those)" if failed else ""))
    md = to_markdown(rows)
    print("\n" + md)
    (Path(args.runs[0]).parent / "rejudged_summary.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
