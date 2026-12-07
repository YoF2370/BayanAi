#!/usr/bin/env python3
"""
BayanAi LLM Benchmark
=====================

Compares the available LLM backends (Ollama vs llama.cpp GGUF) on:
  * Time To First Token (TTFT)        — perceived snappiness
  * Total response time               — end-to-end latency
  * Tokens per second (throughput)    — generation speed
  * Accuracy                          — correctness on a fixed EN/AR QA set

Usage:
    # Benchmark only what is configured (default: Ollama)
    .venv/bin/python benchmark_models.py

    # Force a specific backend
    .venv/bin/python benchmark_models.py --backend ollama
    .venv/bin/python benchmark_models.py --backend llamacpp

    # Quick smoke test (fewer questions)
    .venv/bin/python benchmark_models.py --quick

Examples:
    export HF_TOKEN="hf_..."
    .venv/bin/python setup_env.py --hf-token "$HF_TOKEN"   # downloads LFM-3B GGUF
    .venv/bin/python benchmark_models.py --backend llamacpp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent  # Project root
sys.path.insert(0, str(ROOT))

from main import CONFIG, llm_engine  # noqa: E402


# --------------------------------------------------------------------------- #
# QA dataset (English + Arabic) — used for accuracy scoring
# --------------------------------------------------------------------------- #
QA_PAIRS: List[Dict] = [
    {
        "id": "en_math",
        "lang": "en",
        "question": "What is 17 multiplied by 24?",
        "expected_contains": ["408"],
        "expected_not_contains": [],
    },
    {
        "id": "en_capital",
        "lang": "en",
        "question": "What is the capital of Japan?",
        "expected_contains": ["Tokyo"],
        "expected_not_contains": [],
    },
    {
        "id": "en_simple",
        "lang": "en",
        "question": "Say exactly the word: PING",
        "expected_contains": ["PING"],
        "expected_not_contains": [],
    },
    {
        "id": "ar_math",
        "lang": "ar",
        "question": "كم يساوي 15 مضروبة في 8؟",
        "expected_contains": ["120"],
        "expected_not_contains": [],
    },
    {
        "id": "ar_capital",
        "lang": "ar",
        "question": "ما هي عاصمة مصر؟",
        "expected_contains": ["القاهرة"],
        "expected_not_contains": [],
    },
    {
        "id": "ar_greeting",
        "lang": "ar",
        "question": "قل فقط كلمة: مرحباً",
        "expected_contains": ["مرحباً"],
        "expected_not_contains": [],
    },
]


# --------------------------------------------------------------------------- #
# Backend runners
# --------------------------------------------------------------------------- #
def run_ollama(question: str) -> Tuple[str, float, float, int]:
    """Return (text, ttft, total_seconds, token_count)."""
    import ollama

    start = time.perf_counter()
    first_token_time = None
    chunks = []
    stream = ollama.chat(
        model=CONFIG["llm_model"],
        messages=[{"role": "user", "content": question}],
        stream=True,
        options={
            "num_thread": int(CONFIG.get("num_thread", 2)),
            "num_ctx": int(CONFIG.get("num_ctx", 2048)),
            "num_predict": int(CONFIG.get("num_predict", 120)),
            "temperature": 0.4,
        },
    )
    for chunk in stream:
        if first_token_time is None:
            first_token_time = time.perf_counter()
        content = chunk.get("message", {}).get("content", "")
        if content:
            chunks.append(content)
    total = time.perf_counter() - start
    text = "".join(chunks)
    # rough token count (whitespace split) — good enough for relative comparison
    token_count = len(text.split())
    ttft = (first_token_time - start) if first_token_time is not None else total
    return text, ttft, total, token_count


def run_llamacpp(question: str) -> Tuple[str, float, float, int]:
    """Return (text, ttft, total_seconds, token_count)."""
    from llm_engine import LLMEngine

    engine = LLMEngine(CONFIG)
    start = time.perf_counter()
    first_token_time = None
    chunks = []
    for token in engine.chat_stream(
        [{"role": "user", "content": question}],
        options={
            "num_thread": int(CONFIG.get("llamacpp_n_threads", 2)),
            "num_ctx": int(CONFIG.get("llamacpp_n_ctx", 2048)),
            "num_predict": int(CONFIG.get("num_predict", 120)),
            "temperature": 0.4,
        },
    ):
        if first_token_time is None:
            first_token_time = time.perf_counter()
        if token:
            chunks.append(token)
    total = time.perf_counter() - start
    text = "".join(chunks)
    token_count = len(text.split())
    ttft = (first_token_time - start) if first_token_time is not None else total
    return text, ttft, total, token_count


def score_answer(text: str, expected_contains: List[str], expected_not_contains: List[str]) -> float:
    """Simple accuracy: fraction of expected substrings found, minus penalties."""
    if not text:
        return 0.0
    text_l = text.lower()
    hits = sum(1 for s in expected_contains if s.lower() in text_l)
    base = hits / max(1, len(expected_contains))
    penalties = sum(0.25 for s in expected_not_contains if s.lower() in text_l)
    return max(0.0, min(1.0, base - penalties))


# --------------------------------------------------------------------------- #
# Benchmark driver
# --------------------------------------------------------------------------- #
def bench_one(runner: Callable[[str], Tuple[str, float, float, int]],
              question: str) -> Dict:
    text, ttft, total, toks = runner(question)
    return {
        "response": text,
        "ttft": round(ttft, 4),
        "total": round(total, 4),
        "tokens": toks,
        "tps": round(toks / total, 2) if total > 0 else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BayanAi LLM backend benchmark")
    ap.add_argument("--backend", choices=["ollama", "llamacpp"], default=None,
                    help="Backend to test. Default: whatever is in config.json")
    ap.add_argument("--quick", action="store_true",
                    help="Run only 3 questions for a smoke test")
    ap.add_argument("--repeat", type=int, default=1,
                    help="Repeat each question N times and average (default 1)")
    args = ap.parse_args()

    # --- pick backend ----------------------------------------------------- #
    backend = args.backend or str(CONFIG.get("llm_backend", "ollama")).lower()
    if backend == "ollama":
        runner = run_ollama
        label = f"Ollama ({CONFIG.get('llm_model')})"
    elif backend == "llamacpp":
        model_path = CONFIG.get("llamacpp_model_path", "")
        if not Path(model_path).is_file():
            print(f"[ERROR] llama.cpp model not found: {model_path}")
            print("        Run: .venv/bin/python setup_env.py --hf-token <TOKEN>")
            return 1
        runner = run_llamacpp
        label = f"llama.cpp ({Path(model_path).name})"
    else:
        print(f"[ERROR] unknown backend '{backend}'")
        return 1

    questions = QA_PAIRS if not args.quick else QA_PAIRS[:3]

    print("=" * 70)
    print(f" BAYANAi LLM BENCHMARK — {label}")
    print(f" Questions: {len(questions)}  Repeat: {args.repeat}")
    print("=" * 70)

    results: List[Dict] = []

    for q in questions:
        print(f"\n[{q['id']}] {q['question']}")
        run_results = []
        for r in range(args.repeat):
            try:
                res = bench_one(runner, q["question"])
            except Exception as e:
                print(f"  run {r+1}: ERROR — {e}")
                res = {"response": "", "ttft": 0, "total": 0, "tokens": 0, "tps": 0}
            run_results.append(res)
            print(f"  run {r+1}: TTFT={res['ttft']}s  total={res['total']}s  "
                  f"tokens={res['tokens']}  tps={res['tps']}  "
                  f"resp={res['response'][:60]!r}")

        # aggregate
        agg = {k: sum(r[k] for r in run_results) / len(run_results)
               for k in ("ttft", "total", "tokens", "tps")}
        # accuracy from the last (best) response
        best_text = max((r["response"] for r in run_results), key=len)
        acc = score_answer(best_text, q["expected_contains"], q["expected_not_contains"])

        results.append({
            "id": q["id"],
            "lang": q["lang"],
            "question": q["question"],
            "ttft": round(agg["ttft"], 4),
            "total": round(agg["total"], 4),
            "tokens": round(agg["tokens"], 1),
            "tps": round(agg["tps"], 2),
            "accuracy": round(acc, 2),
            "best_response": best_text,
        })

    # --- summary ---------------------------------------------------------- #
    print("\n" + "=" * 70)
    print(" SUMMARY")
    print("=" * 70)
    print(f"{'ID':<10} {'Lang':<5} {'TTFT(s)':<9} {'Total(s)':<10} {'Tok':<6} {'TPS':<7} {'Acc':<5}")
    print("-" * 70)
    for r in results:
        print(f"{r['id']:<10} {r['lang']:<5} {r['ttft']:<9} {r['total']:<10} "
              f"{r['tokens']:<6} {r['tps']:<7} {r['accuracy']:<5}")

    avg_ttft = sum(r["ttft"] for r in results) / len(results)
    avg_total = sum(r["total"] for r in results) / len(results)
    avg_tps = sum(r["tps"] for r in results) / len(results)
    avg_acc = sum(r["accuracy"] for r in results) / len(results)
    print("-" * 70)
    print(f"{'AVERAGE':<10} {'':<5} {avg_ttft:<9.4f} {avg_total:<10.4f} "
          f"{'':<6} {avg_tps:<7.2f} {avg_acc:<5.2f}")
    print("=" * 70)

    # save JSON report
    report = {
        "backend": label,
        "results": results,
        "average": {
            "ttft": round(avg_ttft, 4),
            "total": round(avg_total, 4),
            "tps": round(avg_tps, 2),
            "accuracy": round(avg_acc, 2),
        },
    }
    out = ROOT / "results" / "benchmark_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
