# GPT From Scratch

Building a GPT-style transformer from scratch in PyTorch.

- `transformer/components.py` — embedding + learned positional encoding, `KVCache`, multi-head attention (plus earlier single-head and per-head-weight versions kept for reference)
- `transformer/encoder.py` — encoder block (self-attention, FFN, residuals + layer norm) and the stack of N blocks
- `transformer/decoder.py` — decoder block (masked self-attention, cross-attention, FFN), the stack plus the output projection to vocab logits, and `DecoderCache`
- `transformer/transformer_model.py` — full encoder–decoder model tying the two stacks together, plus greedy `generate`
- `transformer/run_model.py` — scratch script for running the pieces (toy overfit loop with Adam + cross-entropy)
- `data-processor/custom_dataset.py` — corpus preprocessing, memory-mapped dataset, length-bucketed loader, and the training loop

## KV caching

The cache is passed in and out rather than stored on the modules, so two decodes can
run against one model and nothing leaks into the next training step.

```python
cache = model.new_cache()
logits = model(src, tgt[:, :1], cache=cache)        # encoder runs once
logits = model(src, next_token, cache=cache)        # only the new token is projected

model.generate(src, bos_id=2, eos_id=3, max_new_tokens=50)
```

Passing `cache=None` is a plain full forward pass, which is what training uses. The
two agree to ~4e-7, and a cached decode is ~2.9x faster over 96 tokens.

## Training

```bash
# smoke test
python data-processor/custom_dataset.py --csv data-processor/en-fr-short.csv --max-steps 200

# mid-size subset (1M rows preprocesses in ~12s at 1.4 GB RSS)
python data-processor/custom_dataset.py --csv data-processor/en-fr.csv --limit-rows 1000000

# full corpus
python data-processor/custom_dataset.py --csv data-processor/en-fr.csv --resume
```

The first run streams the CSV twice — once to count tokens and build the vocabularies,
once to encode every row — and writes `en-fr.cache/` beside it. Later runs memory-map
that cache, so start-up is instant and `__getitem__` is an array slice. Delete the
directory or pass `--rebuild-cache` to redo it; `--min-freq` and `--max-vocab` control
the vocabulary cutoff. Note that `--limit-rows` is part of the cache fingerprint, so
changing it triggers a rebuild.

Each log line ends with accelerator memory against the working-set limit. At 32k vocab
the model is 93M params and a 4096-token batch peaks around 7.8 GB; a hard MPS OOM
starts near 32k tokens per batch. Because length bucketing changes the tensor shape
almost every step, the caching allocator will creep well past the limit if left alone —
`--empty-cache-every` (default 50) keeps it flat and is measurably faster on MPS.

## Inference

```bash
python data-processor/translate.py
```

Edit `CHECKPOINT` and `VOCAB` at the top of the file to point at the run you want, and
`sentences` in `main()` for what to translate. It needs a checkpoint written by the
current training script — the model shape is read from the checkpoint's `props`, so an
older bare `state_dict` will not load.

`--seed` (default 0) fixes weight init and batch order, so the loss curve is
reproducible. The generated text is not, until the model is actually trained: MPS
kernels drift about 1e-4 between runs, and while perplexity is still in the hundreds
that is more than enough to flip greedy argmax and change every sentence.
