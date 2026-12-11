"""Minimal eval: ingest eval/sample_doc.md, run the 5 gold questions, report
retrieval hit-rate (right section in the top-5 reranked sources), top-1 hit-rate,
and answer success-rate (answer contains an expected keyword and cites [n]).

Usage:  python eval/run_eval.py [BASE_URL]      (default http://localhost:8000)
Writes: eval/results.md
"""
import json
import re
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")


def post(path, body):
    r = httpx.post(BASE + path, json=body, timeout=120)
    r.raise_for_status()
    return r.json()


def main():
    doc = (HERE / "sample_doc.md").read_text(encoding="utf-8")
    gold = json.loads((HERE / "gold.json").read_text(encoding="utf-8"))

    # Small chunks so each section is retrievable on its own in this tiny doc.
    ing = post("/api/ingest", {"text": doc, "title": "RAG Primer", "chunk_tokens": 150, "overlap_pct": 0.12})
    print(f"Ingested {ing['chunks']} chunks")

    rows, hit5, hit1, ok = [], 0, 0, 0
    for g in gold:
        r = post("/api/query", {"query": g["q"]})
        sections = [s["section"] for s in r["sources"]]
        in5 = g["expected_section"] in sections
        in1 = bool(sections) and sections[0] == g["expected_section"]
        text = r["answer"].lower()
        kw = any(k.lower() in text for k in g["expected_keywords"])
        cited = bool(re.search(r"\[\d+\]", r["answer"]))
        success = kw and cited and not r["no_answer"]
        hit5 += in5; hit1 += in1; ok += success
        rows.append((g["q"], in1, in5, success, r["timings"]["total_ms"]))
        print(f"{'PASS' if success else 'FAIL'} | top1={in1} top5={in5} | {g['q']}")

    n = len(gold)
    lines = [
        "# Eval results", "",
        f"- Top-1 section hit-rate (precision@1): {hit1}/{n} = {hit1 / n:.0%}",
        f"- Top-5 section hit-rate (recall@5): {hit5}/{n} = {hit5 / n:.0%}",
        f"- Answer success-rate (keyword + citation): {ok}/{n} = {ok / n:.0%}", "",
        "| Question | Top-1 | Top-5 | Answer OK | ms |", "|---|---|---|---|---|",
    ]
    for q, a, b, c, ms in rows:
        lines.append(f"| {q} | {'Y' if a else 'N'} | {'Y' if b else 'N'} | {'Y' if c else 'N'} | {ms} |")
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nprecision@1 {hit1}/{n}, recall@5 {hit5}/{n}, answer success {ok}/{n}  -> eval/results.md")


if __name__ == "__main__":
    main()
