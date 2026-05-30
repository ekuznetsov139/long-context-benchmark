#!/usr/bin/env python3
"""
vLLM long-context benchmark.

Measures throughput and (optionally) sanity-checks correctness at a chosen
context length. Loads two reference texts, replicates them across the batch,
truncates each to `ctx_len` tokens, appends a summarization prompt, and times
several generation trials. After timing, optionally appends a short multiple-
choice quiz that targets the first reference text and prints the model's
answers verbatim so the operator can eyeball correctness.

Defaults are tuned for tests at ~100k token context on multi-GPU setups.
"""

import argparse
import os
import time
from pathlib import Path
from typing import List, Tuple

import torch
import vllm


# All data fixtures live alongside this script unless overridden.
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REFERENCE = SCRIPT_DIR / "test1_no_qs.txt"
DEFAULT_REFERENCE2 = SCRIPT_DIR / "moby_dick.txt"
DEFAULT_QS = SCRIPT_DIR / "qs.txt"
RESULTS_FILE = SCRIPT_DIR / "long_context_results.txt"


def load_text(path: Path) -> str:
    with open(path, "r") as f:
        return f.read()


def measure_continuation(
    model: vllm.LLM,
    contexts: List[List[int]],
    max_new_tokens: int,
    temperature: float = 0.3,
    top_p: float = 0.9,
) -> Tuple[List[str], float, int, int]:
    """Generate `max_new_tokens` from each pre-tokenized context; return texts,
    wall time, total input tokens, and total output tokens."""
    t0 = time.time()
    outputs = model.generate(
        contexts,
        sampling_params=vllm.SamplingParams(
            temperature=temperature,
            top_p=top_p,
            min_tokens=max_new_tokens,
            max_tokens=max_new_tokens,
            include_stop_str_in_output=False,
        ),
        use_tqdm=False,
    )
    latency = time.time() - t0
    texts = [out.outputs[0].text for out in outputs]
    in_tokens = sum(len(c) for c in contexts)
    out_tokens = sum(len(model.get_tokenizer().encode(t)) for t in texts)
    return texts, latency, in_tokens, out_tokens


def append_results_line(model: str, backend: str, ctx_len: int,
                        batch_size: int, median_tps: float) -> None:
    hip = os.environ.get("HIP_VISIBLE_DEVICES", "all")
    line = (
        f"model={model}\t"
        f"HIP_VISIBLE_DEVICES={hip}\t"
        f"backend={backend}\t"
        f"ctx={ctx_len}\t"
        f"batch={batch_size}\t"
        f"median_tps={median_tps:.2f}\n"
    )
    with open(RESULTS_FILE, "a") as f:
        f.write(line)


def build_batch_texts(reference_text: str, reference_text2: str,
                      batch_size: int) -> List[str]:
    """Create `batch_size` distinct text streams by slicing the two references
    at staggered offsets so no two batch entries share a prefix."""
    # Make the primary reference long enough to slice from.
    reference_text = reference_text * 3
    if reference_text2 is not None:
        reference_text2 = reference_text2 * 3
    out = [reference_text[4089 * i:] for i in range(batch_size)]
    if batch_size > 1 and reference_text2 is not None:
        # Use the secondary reference for the back half of the batch.
        half = batch_size // 2
        for i in range(half, batch_size):
            out[i] = reference_text2[4089 * (i - half):]
    return out


def benchmark_one(
    model: vllm.LLM,
    tokenizer,
    ctx_len: int,
    batch_size: int,
    reference_text: str,
    reference_text2: str,
    qs_encoded: List[int] | None,
    num_trials: int,
    summary_prompt: str,
) -> dict:
    print(f"\n=== ctx={ctx_len} | batch={batch_size} ===")

    batch_texts = build_batch_texts(reference_text, reference_text2, batch_size)
    ref_tokens = [tokenizer.encode(t)[:ctx_len] for t in batch_texts]
    context_tail = tokenizer.decode(ref_tokens[0][-30:])

    encoded_prompt = tokenizer.encode("\n\n" + summary_prompt)
    req = [r + encoded_prompt for r in ref_tokens]

    # Trial loop. We discard the first trial (warmup) and aim for `num_trials`
    # recorded samples, bailing after at most `num_trials + 5` attempts.
    tps_samples: List[float] = []
    slow = False
    for trial in range(num_trials + 5):
        max_new = 512 if (batch_size == 1 and not slow) else 128
        _, latency, in_tok, out_tok = measure_continuation(
            model, req, max_new_tokens=max_new
        )
        throughput = out_tok / latency if latency > 0 else 0.0
        print(f"  trial {trial + 1}: in={in_tok} out={out_tok} "
              f"{throughput:.2f} tok/s  ({latency:.2f}s)")

        # Heuristic: if the second trial returned a real amount of output but
        # tok/s is very low, the config is "slow" — record once and stop
        # generating long completions.
        if trial == 1 and out_tok > 100 and throughput < 10.0:
            slow = True
            tps_samples = [throughput]
            break
        if trial > 0 and out_tok > 100:
            tps_samples.append(throughput)
        if len(tps_samples) >= num_trials:
            break

    tps_samples.sort()
    median_tps = tps_samples[len(tps_samples) // 2] if tps_samples else 0.0
    max_tps = max(tps_samples) if tps_samples else 0.0
    print(f"  median={median_tps:.2f} tok/s  best={max_tps:.2f} tok/s "
          f"(context tail: '...{context_tail}')")

    # Optional untimed correctness check.
    if qs_encoded is not None:
        print("  qs (untimed):")
        qs_req = [r + qs_encoded for r in ref_tokens]
        qs_outputs = model.generate(
            qs_req,
            sampling_params=vllm.SamplingParams(
                temperature=0.3, top_p=0.9, max_tokens=2048
            ),
            use_tqdm=False,
        )
        for i, out in enumerate(qs_outputs):
            print(f"    --- response {i} (in={len(qs_req[i])} tokens) ---")
            for line in out.outputs[0].text.splitlines():
                print(f"    {line}")

    return {
        "context_length": ctx_len,
        "batch_size": batch_size,
        "median_tps": median_tps,
        "max_tps": max_tps,
    }


def run(
    model_path: str,
    reference_text: str,
    reference_text2: str,
    context_lengths: List[int],
    batch_sizes: List[int],
    qs_text: str | None,
    num_trials: int,
    attention_backend: str | None,
    block_size: int,
    summary_prompt: str,
) -> List[dict]:
    print(f"Loading model: {model_path}")
    llm_kwargs = dict(
        model=model_path,
        tensor_parallel_size=torch.cuda.device_count(),
        max_model_len=max(context_lengths) + 10000,
        max_cudagraph_capture_size=max(batch_sizes),
    )
    if attention_backend is not None:
        llm_kwargs["attention_backend"] = attention_backend
    if block_size != 0:
        llm_kwargs["block_size"] = block_size

    model = vllm.LLM(**llm_kwargs)
    tokenizer = model.get_tokenizer()
    qs_encoded = tokenizer.encode("\n\n" + qs_text) if qs_text else None

    results = []
    for ctx_len in context_lengths:
        for batch_size in batch_sizes:
            results.append(benchmark_one(
                model, tokenizer, ctx_len, batch_size,
                reference_text, reference_text2,
                qs_encoded, num_trials, summary_prompt,
            ))
            append_results_line(model_path, attention_backend or "auto",
                                ctx_len, batch_size, results[-1]["median_tps"])
    return results


def print_results_table(model_path: str, results: List[dict]) -> None:
    print("\n" + "=" * 80)
    print(f"Model: {model_path}")
    print("=" * 80)
    for r in results:
        print(f"\nctx={r['context_length']} | batch={r['batch_size']}")
        print(f"Median: {r['median_tps']:.2f} tok/s | "
              f"Best: {r['max_tps']:.2f} tok/s")


def default_context_lengths(model_path: str) -> List[int]:
    # Models we have benchmarked at multiple steps for trend lines.
    if "gpt-oss" in model_path or "Llama-3.3" in model_path:
        return [32768, 65536, 100000]
    return [100000]


def main() -> None:
    p = argparse.ArgumentParser(description="vLLM long-context benchmark")
    p.add_argument("model_path", help="Path to model directory or HF id")
    p.add_argument("--reference-file", type=Path, default=DEFAULT_REFERENCE,
                   help=f"Primary reference text (default: {DEFAULT_REFERENCE.name})")
    p.add_argument("--reference-file2", type=Path, default=DEFAULT_REFERENCE2,
                   help=f"Secondary reference text (default: {DEFAULT_REFERENCE2.name})")
    p.add_argument("--qs-file", type=Path, default=DEFAULT_QS,
                   help=f"Untimed quiz file (default: {DEFAULT_QS.name}; "
                        "pass --no-qs to skip)")
    p.add_argument("--no-qs", action="store_true",
                   help="Skip the untimed quiz task")
    p.add_argument("--context-lengths", type=int, nargs="+", default=None,
                   help="Context lengths to benchmark (default: model-specific)")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1],
                   help="Batch sizes to benchmark (default: [1])")
    p.add_argument("--num-trials", type=int, default=3,
                   help="Recorded trials per (ctx, batch) (default: 3)")
    p.add_argument("--attention-backend", default=None,
                   help="vLLM attention backend (e.g. ROCM_AITER_FA); "
                        "default: auto-select")
    p.add_argument("--block-size", type=int, default=0,
                   help="KV cache block size (0 = vLLM default)")
    p.add_argument("--summary-prompt",
                   default="Summarize the key points in the above text:",
                   help="Prompt appended after the reference text for timing")
    args = p.parse_args()

    print(f"Loading reference text from {args.reference_file}")
    reference_text = load_text(args.reference_file)
    print(f"  loaded {len(reference_text)} chars")

    print(f"Loading reference text from {args.reference_file2}")
    reference_text2 = load_text(args.reference_file2)
    print(f"  loaded {len(reference_text2)} chars")

    qs_text = None
    if not args.no_qs:
        try:
            qs_text = load_text(args.qs_file)
            print(f"Loaded quiz from {args.qs_file} ({len(qs_text)} chars)")
        except FileNotFoundError:
            print(f"Quiz file {args.qs_file} not found; skipping untimed qs")

    context_lengths = args.context_lengths or default_context_lengths(args.model_path)

    results = run(
        model_path=args.model_path,
        reference_text=reference_text,
        reference_text2=reference_text2,
        context_lengths=context_lengths,
        batch_sizes=args.batch_sizes,
        qs_text=qs_text,
        num_trials=args.num_trials,
        attention_backend=args.attention_backend,
        block_size=args.block_size,
        summary_prompt=args.summary_prompt,
    )

    print_results_table(args.model_path, results)


if __name__ == "__main__":
    main()
