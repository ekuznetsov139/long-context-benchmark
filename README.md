# long-context-benchmark

A small, opinionated long-context benchmark for vLLM that combines throughput
measurement with a lightweight comprehension sanity check.

## What it does

For each (context length, batch size) cell:

1. Loads two reference texts (default: a short story and Moby Dick), slices
   them at staggered offsets so each batch entry has a distinct prefix, and
   truncates each to the requested context length.
2. Appends a summarization prompt and times `--num-trials` generation runs to
   compute a median throughput (tok/s). The first trial is treated as warmup.
3. Optionally appends an untimed multiple-choice quiz that targets the primary
   reference (`qs.txt`, 5 questions about `test1_no_qs.txt`) and prints the
   model's answers verbatim. Eyeball these to catch silent correctness
   regressions in attention kernels — they show up as nonsense answers or
   off-topic generations long before they hit a unit test.

The qs check is the load-bearing part: throughput alone won't tell you that
your kernel produced garbage logits.

## Usage

```bash
python3 long_context_benchmark.py /path/to/model

# Custom block size, batch, and context grid:
python3 long_context_benchmark.py /path/to/model \
    --block-size 64 --batch-sizes 1 16 64 --context-lengths 32768 100000

# Skip the qs comprehension check:
python3 long_context_benchmark.py /path/to/model --no-qs
```

Tensor parallelism comes from `torch.cuda.device_count()`, so control which
GPUs are visible with `HIP_VISIBLE_DEVICES=` / `CUDA_VISIBLE_DEVICES=`.

Results are appended (one line per cell) to `long_context_results.txt` next to
the script.

## Files

- `long_context_benchmark.py` — the benchmark
- `test1_no_qs.txt` — primary reference (a short story)
- `qs.txt` — 5-question multiple-choice quiz keyed to `test1_no_qs.txt`
- `moby_dick.txt` — secondary reference, used for the back half of the batch
  so heterogeneous batches stress the scheduler. Project Gutenberg text.
