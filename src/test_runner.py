"""
Benchmark runner for RAG pipeline optimization testing.
Runs pipeline with different flag combinations and outputs metrics table.
"""

import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import torch
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from . import config, utils
    from .embedder import Embedder
    from .generator import Generator, format_rag_prompt
    from .pipeline import Pipeline, RAGResult
    from .retriever import Retriever
except ImportError:
    import config
    import utils
    from embedder import Embedder
    from generator import Generator, format_rag_prompt
    from pipeline import Pipeline, RAGResult
    from retriever import Retriever


logger = logging.getLogger("rag_benchmark")
logger.setLevel(logging.INFO)


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""

    flags: str
    embed_time_ms: float
    retrieve_time_ms: float
    generate_time_ms: float
    total_time_ms: float
    gpu_memory_gb: float
    speedup_pct: float = 0.0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    status: str = "neutral"
    notes: List[str] = None
    fallback_applied: bool = False


def get_test_queries() -> List[str]:
    """Get benchmark queries based on corpus topics."""
    return [
        "How do neural networks learn from data?",
        "What distinguishes deep learning from machine learning?",
        "Explain the transformer architecture role in modern NLP.",
        "How does retrieval-augmented generation improve answers?",
        "What is the purpose of attention mechanisms?",
    ]


def get_quality_queries() -> List[Dict[str, str]]:
    """Diversified quality set for more stable paired evaluation."""
    return [
        {"category": "definition", "query": "Define retrieval-augmented generation in one paragraph."},
        {"category": "comparison", "query": "Compare machine learning and deep learning with two key differences."},
        {"category": "mechanism", "query": "How does self-attention help transformers handle long context?"},
        {"category": "application", "query": "Give two practical NLP applications that use transformers."},
        {"category": "risk", "query": "What are two limitations of large language models?"},
        {"category": "engineering", "query": "Why are vector databases important for production RAG systems?"},
        {"category": "evaluation", "query": "How should latency and answer quality be evaluated together?"},
        {"category": "grounding", "query": "Why does retrieval grounding reduce hallucinations?"},
        {"category": "optimization", "query": "What tradeoffs can quantization introduce in LLM inference?"},
        {"category": "pipeline", "query": "Explain the roles of embedding, retrieval, and generation in a RAG pipeline."},
    ]


def _token_f1(pred: str, ref: str) -> float:
    p = set(pred.lower().split())
    r = set(ref.lower().split())
    if not p or not r:
        return 0.0
    overlap = len(p & r)
    prec = overlap / len(p)
    rec = overlap / len(r)
    return 0.0 if prec + rec == 0 else (2 * prec * rec) / (prec + rec)


def write_quality_json(seed: int = 42):
    import json
    quality_queries = get_quality_queries()
    baseline = Pipeline(enable_kv_reuse=False, enable_tiered_kv=False)
    candidate = Pipeline(enable_kv_reuse=True, enable_tiered_kv=True, quantization="fp8")
    per_query = []
    deltas = []
    for item in quality_queries:
        b = baseline.query(item["query"])
        c = candidate.query(item["query"])
        reference = " ".join(b.retrieved_passages[:2])
        b_score = _token_f1(b.answer, reference)
        c_score = _token_f1(c.answer, reference)
        delta = c_score - b_score
        deltas.append(delta)
        per_query.append(
            {
                "query": item["query"],
                "category": item["category"],
                "baseline_score": b_score,
                "candidate_score": c_score,
                "delta": delta,
            }
        )
    mean_delta = sum(deltas) / len(deltas)
    std_delta = (sum((x - mean_delta) ** 2 for x in deltas) / max(len(deltas) - 1, 1)) ** 0.5
    ci95_halfwidth = 1.96 * (std_delta / (len(deltas) ** 0.5))
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "sample_size": len(quality_queries),
        "baseline_config": "baseline",
        "candidate_config": "kv+tiered+q=fp8",
        "summary": {
            "mean_delta": mean_delta,
            "std_delta": std_delta,
            "ci95_low": mean_delta - ci95_halfwidth,
            "ci95_high": mean_delta + ci95_halfwidth,
        },
        "per_query": per_query,
    }
    with open("quality_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_benchmark(
    queries: List[str],
    enable_kv_reuse: bool = False,
    enable_tiered_kv: bool = False,
    quantization: Optional[str] = None,
    enable_overlap: bool = False,
    warmup: int = 2,
) -> BenchmarkResult:
    """Run benchmark with specified configuration."""
    flags = []
    if enable_kv_reuse:
        flags.append("kv")
    if enable_tiered_kv:
        flags.append("tiered")
    if quantization:
        flags.append(f"q={quantization}")
    if enable_overlap:
        flags.append("overlap")
    flags_str = "+".join(flags) if flags else "baseline"

    logger.info(f"\n{'=' * 60}")
    logger.info(f"Benchmarking: {flags_str}")
    logger.info(f"{'=' * 60}")

    # Initialize pipeline
    pipeline = Pipeline(
        enable_kv_reuse=enable_kv_reuse,
        batch_size=1,
        quantization=quantization,
        enable_overlap=enable_overlap,
        enable_tiered_kv=enable_tiered_kv,
    )

    # Warmup runs
    logger.info(f"Warming up ({warmup} runs)...")
    for i in range(warmup):
        _ = pipeline.query(queries[i % len(queries)])

    # Synchronize CUDA
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Benchmark runs
    logger.info(f"Running benchmark ({len(queries)} queries)...")
    run_start = time.perf_counter()
    if enable_overlap:
        results = pipeline.query_batch(queries)
    else:
        results = [pipeline.query(query) for query in queries]
    wall_time_ms = (time.perf_counter() - run_start) * 1000

    embed_times = [result.timings.get("embedding", 0) * 1000 for result in results]
    retrieve_times = [result.timings.get("retrieval", 0) * 1000 for result in results]
    generate_times = [result.timings.get("generation", 0) * 1000 for result in results]
    total_times = [result.timings.get("total", 0) * 1000 for result in results]
    ttft_times = [result.timings.get("ttft_ms", 0.0) for result in results]
    tpot_times = [result.timings.get("tpot_ms", 0.0) for result in results]

    # Get GPU memory
    gpu_mem = 0.0
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated() / (1024**3)

    # Calculate averages
    avg_embed = sum(embed_times) / len(embed_times)
    avg_retrieve = sum(retrieve_times) / len(retrieve_times)
    avg_generate = sum(generate_times) / len(generate_times)
    avg_total = wall_time_ms / len(results)

    logger.info(
        f"Results: embed={avg_embed:.2f}ms, retrieve={avg_retrieve:.2f}ms, gen={avg_generate:.2f}ms, total={avg_total:.2f}ms"
    )
    logger.info(f"GPU memory: {gpu_mem:.2f}GB")

    fallback_applied = any(
        bool(r.metadata.get("quantization_fallback_reason")) for r in results
    )
    notes: List[str] = []
    if fallback_applied:
        notes.append("quantization_fallback_applied")

    return BenchmarkResult(
        flags=flags_str,
        embed_time_ms=avg_embed,
        retrieve_time_ms=avg_retrieve,
        generate_time_ms=avg_generate,
        total_time_ms=avg_total,
        gpu_memory_gb=gpu_mem,
        ttft_ms=sum(ttft_times) / len(ttft_times),
        tpot_ms=sum(tpot_times) / len(tpot_times),
        notes=notes,
        fallback_applied=fallback_applied,
    )


def apply_regression_labels(results: List[BenchmarkResult], regression_threshold_pct: float = 10.0):
    if not results:
        return
    baseline = results[0].total_time_ms
    for result in results:
        if baseline > 0:
            result.speedup_pct = ((baseline - result.total_time_ms) / baseline) * 100
        if result.fallback_applied:
            result.status = "fallback_applied"
        elif result.speedup_pct <= -regression_threshold_pct:
            result.status = "regression"
            result.notes.append(f"latency_regression>{regression_threshold_pct}%")
        elif result.speedup_pct >= 3.0:
            result.status = "optimized"
        else:
            result.status = "neutral"


def print_table(results: List[BenchmarkResult]):
    """Print results in table format."""
    apply_regression_labels(results)

    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS")
    print("=" * 100)
    print(
        f"{'Flags':<20} | {'Embed (ms)':<12} | {'Retrieve (ms)':<14} | {'Generate (ms)':<14} | {'TTFT':<8} | {'TPOT':<8} | {'Total (ms)':<12} | {'Speedup %':<10} | {'Status':<16}"
    )
    print("-" * 100)

    for r in results:
        print(
            f"{r.flags:<20} | "
            f"{r.embed_time_ms:<12.2f} | "
            f"{r.retrieve_time_ms:<14.4f} | "
            f"{r.generate_time_ms:<14.2f} | "
            f"{r.ttft_ms:<8.2f} | "
            f"{r.tpot_ms:<8.2f} | "
            f"{r.total_time_ms:<12.2f} | "
            f"{r.speedup_pct:<10.2f} | "
            f"{r.status:<16}"
        )

    print("=" * 100)


def main():
    """Run all benchmarks."""
    # Setup
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    utils.setup_logging(logging.INFO)
    logger.info("Starting RAG Pipeline Benchmark")
    logger.info(
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}"
    )
    logger.info(f"Model: {config.config.model.llm_model_name}")

    queries = get_test_queries()

    results = []

    # Baseline
    results.append(run_benchmark(queries, enable_kv_reuse=False))

    # KV only
    results.append(run_benchmark(queries, enable_kv_reuse=True))

    # Tiered only
    results.append(run_benchmark(queries, enable_tiered_kv=True))

    # KV + tiered
    results.append(run_benchmark(queries, enable_kv_reuse=True, enable_tiered_kv=True))

    # Overlap only (retrieval-inference overlap)
    results.append(run_benchmark(queries, enable_kv_reuse=False, enable_overlap=True))

    # Quantization
    results.append(run_benchmark(queries, enable_kv_reuse=False, quantization="fp8"))

    # KV + quantization
    results.append(run_benchmark(queries, enable_kv_reuse=True, quantization="fp8"))

    # Print table
    print_table(results)
    write_benchmark_json(results)
    write_quality_json()

    logger.info("\nBenchmark complete!")


if __name__ == "__main__":
    main()
def write_benchmark_json(results: List[BenchmarkResult]):
    import json
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "results": [
            {
                "flags": r.flags,
                "embed_time_ms": r.embed_time_ms,
                "retrieve_time_ms": r.retrieve_time_ms,
                "generate_time_ms": r.generate_time_ms,
                "ttft_ms": r.ttft_ms,
                "tpot_ms": r.tpot_ms,
                "total_time_ms": r.total_time_ms,
                "speedup_pct": r.speedup_pct,
                "status": r.status,
                "notes": r.notes,
                "fallback_applied": r.fallback_applied,
                "gpu_memory_gb": r.gpu_memory_gb,
            }
            for r in results
        ],
    }
    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
