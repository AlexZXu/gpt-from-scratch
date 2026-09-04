"""Translation dataset + training loop, sized for the full en-fr corpus (~7.8 GB, 22.5M rows).

Nothing here ever holds the CSV in memory. Preprocessing streams the file twice --
once to count tokens and build the vocabularies, once to encode every row -- and
writes a compact binary cache next to the CSV:

    en-fr.cache/
        meta.json        row count, max lengths, and the fingerprint that invalidates it
        vocab.json       token -> id, for both languages
        src.bin / tgt.bin    every token id of every row, back to back
        src_offsets.npy      where row i starts in src.bin  (n_rows + 1 entries)
        tgt_offsets.npy

Later runs memory-map the .bin files, so __getitem__ is an array slice with no
string work, the OS page cache is shared across worker processes, and start-up is
instant instead of a full re-parse.

Run from the repo root:
    python data-processor/custom_dataset.py --csv data-processor/en-fr.csv
    python data-processor/custom_dataset.py --limit-rows 200000   # quick trial
"""

import argparse
import json
import math
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Sampler

from transformer.components import TransformerProps
from transformer.transformer_model import Transformer

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = range(4)

# Bumped when tokenization or the on-disk layout changes, so stale caches rebuild.
CACHE_VERSION = 1


# --------------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------------

def _iter_chunks(csv_file, chunk_size, limit_rows=None):
    """Stream (src, tgt) column pairs without materializing the file."""
    reader = pd.read_csv(
        csv_file,
        usecols=[0, 1],
        dtype=str,
        na_filter=False,       # keep everything as str; no NaN round-trip
        chunksize=chunk_size,
        on_bad_lines="skip",
    )

    seen = 0
    for chunk in reader:
        if (limit_rows is not None and seen + len(chunk) > limit_rows):
            chunk = chunk.iloc[: limit_rows - seen]

        yield chunk.iloc[:, 0].to_numpy(), chunk.iloc[:, 1].to_numpy()

        seen += len(chunk)
        if (limit_rows is not None and seen >= limit_rows):
            return


def _count_tokens(csv_file, chunk_size, limit_rows, prune_above):
    """Pass 1: token frequencies for both languages."""
    src_counts, tgt_counts = Counter(), Counter()
    rows = 0
    start = time.time()

    for src_col, tgt_col in _iter_chunks(csv_file, chunk_size, limit_rows):
        for counts, column in ((src_counts, src_col), (tgt_counts, tgt_col)):
            counts.update(token for text in column for token in text.lower().split())

            # A corpus this size has millions of one-off tokens (typos, URLs, ids) that
            # a min_freq cutoff would discard anyway. Dropping them as we go keeps the
            # counters bounded. It is approximate: a token can be dropped and later
            # reappear with its earlier occurrences lost.
            if (prune_above and len(counts) > prune_above):
                for token, count in list(counts.items()):
                    if (count == 1):
                        del counts[token]

        rows += len(src_col)
        print(f"  counted {rows:,} rows  ({time.time() - start:.0f}s)", end="\r", flush=True)

    print(f"  counted {rows:,} rows  ({time.time() - start:.0f}s)          ")
    return src_counts, tgt_counts, rows


def _build_vocab(counts, min_freq, max_vocab_size):
    budget = max_vocab_size - len(SPECIAL_TOKENS)

    # Frequency first so the cutoff keeps the useful tokens, then alphabetical so the
    # vocabulary is reproducible across runs.
    kept = sorted(
        (token for token, count in counts.items() if count >= min_freq),
        key=lambda token: (-counts[token], token),
    )[:budget]

    return {token: idx for idx, token in enumerate(SPECIAL_TOKENS + sorted(kept))}


def _encode_column(column, vocab, dtype, body_limit):
    """Tokenize a chunk of text into one flat id array plus per-row lengths."""
    flat = []
    lengths = np.empty(len(column), dtype=np.int64)
    lookup = vocab.get

    for i, text in enumerate(column):
        tokens = text.lower().split()[:body_limit]

        flat.append(BOS_ID)
        flat.extend([lookup(token, UNK_ID) for token in tokens])
        flat.append(EOS_ID)

        lengths[i] = len(tokens) + 2

    return np.asarray(flat, dtype=dtype), lengths


def _encode_corpus(csv_file, paths, src_vocab, tgt_vocab, dtype, max_len, chunk_size, limit_rows):
    """Pass 2: write every row's ids to disk and return the offset arrays."""
    body_limit = max_len - 2  # room for <bos> and <eos>
    src_lengths, tgt_lengths = [], []
    rows = 0
    start = time.time()

    with open(paths["src_bin"], "wb") as src_out, open(paths["tgt_bin"], "wb") as tgt_out:
        for src_col, tgt_col in _iter_chunks(csv_file, chunk_size, limit_rows):
            src_ids, src_len = _encode_column(src_col, src_vocab, dtype, body_limit)
            tgt_ids, tgt_len = _encode_column(tgt_col, tgt_vocab, dtype, body_limit)

            src_ids.tofile(src_out)
            tgt_ids.tofile(tgt_out)
            src_lengths.append(src_len)
            tgt_lengths.append(tgt_len)

            rows += len(src_col)
            print(f"  encoded {rows:,} rows  ({time.time() - start:.0f}s)", end="\r", flush=True)

    print(f"  encoded {rows:,} rows  ({time.time() - start:.0f}s)          ")

    def to_offsets(chunks):
        lengths = np.concatenate(chunks)
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        return offsets, int(lengths.max())

    src_offsets, src_max = to_offsets(src_lengths)
    tgt_offsets, tgt_max = to_offsets(tgt_lengths)

    np.save(paths["src_offsets"], src_offsets)
    np.save(paths["tgt_offsets"], tgt_offsets)

    return rows, src_max, tgt_max


def _cache_paths(cache_dir):
    return {
        "meta": os.path.join(cache_dir, "meta.json"),
        "vocab": os.path.join(cache_dir, "vocab.json"),
        "src_bin": os.path.join(cache_dir, "src.bin"),
        "tgt_bin": os.path.join(cache_dir, "tgt.bin"),
        "src_offsets": os.path.join(cache_dir, "src_offsets.npy"),
        "tgt_offsets": os.path.join(cache_dir, "tgt_offsets.npy"),
    }


def _fingerprint(csv_file, min_freq, max_vocab_size, max_len, limit_rows):
    """Cheap identity for the cache: rebuild when any of this changes."""
    stat = os.stat(csv_file)
    return {
        "version": CACHE_VERSION,
        "csv_size": stat.st_size,
        "csv_mtime": int(stat.st_mtime),
        "min_freq": min_freq,
        "max_vocab_size": max_vocab_size,
        "max_len": max_len,
        "limit_rows": limit_rows,
    }


def build_cache(csv_file, cache_dir, min_freq, max_vocab_size, max_len,
                chunk_size=200_000, limit_rows=None, prune_above=4_000_000, rebuild=False):
    """Return cache metadata, running the two preprocessing passes only if needed."""
    paths = _cache_paths(cache_dir)
    fingerprint = _fingerprint(csv_file, min_freq, max_vocab_size, max_len, limit_rows)

    if (not rebuild and os.path.exists(paths["meta"])):
        with open(paths["meta"]) as f:
            meta = json.load(f)

        if (meta.get("fingerprint") == fingerprint):
            print(f"Reusing cache at {cache_dir} ({meta['rows']:,} rows)")
            return meta, paths

        print(f"Cache at {cache_dir} is stale; rebuilding")

    os.makedirs(cache_dir, exist_ok=True)

    print(f"Pass 1/2: counting tokens in {csv_file}")
    src_counts, tgt_counts, _ = _count_tokens(csv_file, chunk_size, limit_rows, prune_above)

    src_vocab = _build_vocab(src_counts, min_freq, max_vocab_size)
    tgt_vocab = _build_vocab(tgt_counts, min_freq, max_vocab_size)
    print(f"  vocab: {len(src_vocab):,} source / {len(tgt_vocab):,} target"
          f" (from {len(src_counts):,} / {len(tgt_counts):,} distinct tokens)")

    # uint16 halves the bytes read per batch whenever the vocab fits.
    dtype = "uint16" if max(len(src_vocab), len(tgt_vocab)) <= np.iinfo(np.uint16).max else "int32"

    with open(paths["vocab"], "w") as f:
        json.dump({"src": src_vocab, "tgt": tgt_vocab}, f)

    print("Pass 2/2: encoding rows")
    rows, src_max, tgt_max = _encode_corpus(
        csv_file, paths, src_vocab, tgt_vocab, np.dtype(dtype), max_len, chunk_size, limit_rows
    )

    meta = {
        "fingerprint": fingerprint,
        "rows": rows,
        "dtype": dtype,
        "src_vocab_size": len(src_vocab),
        "tgt_vocab_size": len(tgt_vocab),
        "src_max_len": src_max,
        "tgt_max_len": tgt_max,
    }
    with open(paths["meta"], "w") as f:
        json.dump(meta, f, indent=2)

    return meta, paths


# --------------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------------

class CustomTextDataset(Dataset):
    """Memory-mapped view over the preprocessed corpus.

    __getitem__ slices two arrays. No pandas indexing, no re-tokenizing every epoch,
    and no per-row Python objects, so the dataset pickles cheaply to DataLoader
    workers and every worker shares the same page cache.
    """

    def __init__(self, csv_file, cache_dir=None, min_freq=2, max_vocab_size=32000,
                 max_len=128, limit_rows=None, rebuild=False):
        if (cache_dir is None):
            cache_dir = os.path.splitext(csv_file)[0] + ".cache"

        self.meta, self.paths = build_cache(
            csv_file, cache_dir, min_freq, max_vocab_size, max_len,
            limit_rows=limit_rows, rebuild=rebuild,
        )

        self.dtype = np.dtype(self.meta["dtype"])
        self._arrays = None

    def _open(self):
        """Map the four arrays, once per process.

        Lazy on purpose. A DataLoader worker is started with spawn on macOS, so the
        dataset is pickled to it -- and a memmap pickles as a materialized array,
        which would copy hundreds of MB of offsets into every worker. Dropping the
        handles in __getstate__ and remapping here keeps workers sharing one page
        cache instead.
        """
        if (self._arrays is None):
            self._arrays = (
                np.memmap(self.paths["src_bin"], dtype=self.dtype, mode="r"),
                np.memmap(self.paths["tgt_bin"], dtype=self.dtype, mode="r"),
                np.load(self.paths["src_offsets"], mmap_mode="r"),
                np.load(self.paths["tgt_offsets"], mmap_mode="r"),
            )

        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def export_vocab(self):
        with open(self.paths["vocab"]) as f:
            vocab = json.load(f)
        return vocab["src"], vocab["tgt"]

    def export_vocab_dims(self):
        return self.meta["src_vocab_size"], self.meta["tgt_vocab_size"]

    def max_seq_len(self):
        return self.meta["src_max_len"], self.meta["tgt_max_len"]

    def lengths(self):
        """Per-row cost proxy for the bucketing sampler.

        Source and target are padded independently, so batch cost tracks both;
        their sum keeps rows that are long on either side out of short batches.
        """
        _, _, src_offsets, tgt_offsets = self._open()
        return np.diff(src_offsets) + np.diff(tgt_offsets)

    def __len__(self):
        return self.meta["rows"]

    def __getitem__(self, idx):
        src, tgt, src_offsets, tgt_offsets = self._open()

        return (
            src[src_offsets[idx]:src_offsets[idx + 1]],
            tgt[tgt_offsets[idx]:tgt_offsets[idx + 1]],
        )


class LengthBucketBatchSampler(Sampler):
    """Batches of similarly-long rows, still shuffled.

    Sorting the whole corpus by length would give minimal padding but a fixed,
    length-ordered epoch. Instead: shuffle, cut the stream into pools of
    batch_size * pool_factor, sort each pool, slice it into batches, then shuffle the
    batch order. Padding drops sharply while each epoch still sees fresh batches.
    """

    def __init__(self, lengths, batch_size, pool_factor=64, shuffle=True, drop_last=False, seed=0):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.pool_size = batch_size * pool_factor
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)

        order = rng.permutation(len(self.lengths)) if self.shuffle else np.arange(len(self.lengths))

        batches = []
        for pool_start in range(0, len(order), self.pool_size):
            pool = order[pool_start:pool_start + self.pool_size]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")]

            for batch_start in range(0, len(pool), self.batch_size):
                batch = pool[batch_start:batch_start + self.batch_size]
                if (self.drop_last and len(batch) < self.batch_size):
                    continue
                batches.append(batch)

        if (self.shuffle):
            rng.shuffle(batches)

        for batch in batches:
            yield batch.tolist()


def _pad(sequences):
    """Pad to the longest row in the batch, in numpy, as one allocation."""
    longest = max(len(seq) for seq in sequences)
    out = np.full((len(sequences), longest), PAD_ID, dtype=np.int64)

    for i, seq in enumerate(sequences):
        out[i, :len(seq)] = seq

    return torch.from_numpy(out)


def collate_fn(batch):
    inputs, outputs = zip(*batch)
    return _pad(inputs), _pad(outputs)


def build_dataloader(dataset, batch_size, num_workers, device, shuffle=True, seed=0):
    sampler = LengthBucketBatchSampler(
        dataset.lengths(), batch_size=batch_size, shuffle=shuffle, drop_last=True, seed=seed
    )

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_fn,
        num_workers=num_workers,
        # Only CUDA benefits from pinned staging buffers.
        pin_memory=(device.type == "cuda"),
        # Workers re-open the memmaps on every epoch otherwise.
        persistent_workers=(num_workers > 0),
        prefetch_factor=(4 if num_workers > 0 else None),
    )

    return loader, sampler


# --------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------

def pick_device():
    if (torch.backends.mps.is_available()):
        return torch.device("mps")
    if (torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def device_memory(device):
    """Current accelerator allocation, for spotting a batch that is about to OOM."""
    if (device.type == "mps"):
        return f"{torch.mps.driver_allocated_memory() / 1e9:.1f}/{torch.mps.recommended_max_memory() / 1e9:.1f} GB"
    if (device.type == "cuda"):
        return f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB peak"
    return "cpu"


def noam_lr(step, d_model, warmup):
    """Attention-Is-All-You-Need schedule; the (0.9, 0.98) betas assume it."""
    step = max(step, 1)
    return (d_model ** -0.5) * min(step ** -0.5, step * warmup ** -1.5)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load a checkpoint, skipping tensors whose shape no longer matches."""
    blob = torch.load(path, weights_only=True, map_location="cpu")
    state = blob.get("model", blob)  # older checkpoints were a bare state_dict

    current = model.state_dict()
    usable = {k: v for k, v in state.items() if k in current and current[k].shape == v.shape}

    missing, unexpected = model.load_state_dict(usable, strict=False)
    print(f"Loaded {len(usable)}/{len(current)} tensors from {path}"
          f" ({len(state) - len(usable)} skipped, {len(missing)} left at init)")

    # A partial load means a different model, so its optimizer moments and its place
    # in the warmup schedule no longer describe this run.
    if (len(usable) != len(current)):
        return 0

    if (optimizer is not None and "optimizer" in blob):
        optimizer.load_state_dict(blob["optimizer"])

    if (scheduler is not None and "scheduler" in blob):
        # Without this the Noam warmup restarts from step 1 on every resume.
        scheduler.load_state_dict(blob["scheduler"])

    return blob.get("step", 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data-processor/en-fr.csv")
    parser.add_argument("--checkpoint", default="transformer_weights.pth")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--limit-rows", type=int, default=None,
                        help="preprocess only the first N rows (quick trials)")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab", type=int, default=32000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after this many steps; for smoke tests")
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0,
                        help="seeds weight init and batch order; two runs with the "
                             "same seed and step count give the same weights")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--empty-cache-every", type=int, default=50,
                        help="steps between allocator cache drops; 0 disables")
    parser.add_argument("--save-every", type=int, default=2000,
                        help="steps between checkpoints; one epoch here is very long")
    args = parser.parse_args()

    start_time = time.time()

    # Without this every run starts from different random weights, so two runs stopped
    # at the same step produce different translations.
    torch.manual_seed(args.seed)

    device = pick_device()
    print(f"Device: {device}")

    ds = CustomTextDataset(
        csv_file=args.csv,
        min_freq=args.min_freq,
        max_vocab_size=args.max_vocab,
        max_len=args.max_len,
        limit_rows=args.limit_rows,
        rebuild=args.rebuild_cache,
    )
    enc_vocab_dim, dec_vocab_dim = ds.export_vocab_dims()
    enc_max_seq_len, dec_max_seq_len = ds.max_seq_len()
    print(f"Rows: {len(ds):,} | vocab {enc_vocab_dim:,}/{dec_vocab_dim:,}"
          f" | max len {enc_max_seq_len}/{dec_max_seq_len}")

    dl, sampler = build_dataloader(ds, args.batch_size, args.num_workers, device, seed=args.seed)

    props = TransformerProps({
        "enc_max_seq_len": enc_max_seq_len,
        "dec_max_seq_len": dec_max_seq_len,
        "enc_vocab_dim": enc_vocab_dim,
        "dec_vocab_dim": dec_vocab_dim,
    })

    transformer = Transformer(transformer_props=props).to(device)
    print(f"Parameters: {sum(p.numel() for p in transformer.parameters()):,}")

    optimizer = optim.Adam(transformer.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: noam_lr(step, props.d_model, args.warmup)
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    step = 0
    if (args.resume and os.path.exists(args.checkpoint)):
        step = load_checkpoint(args.checkpoint, transformer, optimizer, scheduler)

    def save():
        torch.save({
            "model": transformer.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "props": vars(props),
        }, args.checkpoint)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        transformer.train()

        running_loss, running_steps, window_tokens, window_start = 0.0, 0, 0, time.time()

        for src, tgt in dl:
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            # Teacher forcing by slicing rather than rolling: the decoder reads
            # tgt[:-1] and predicts tgt[1:], so no position is asked to predict past
            # the end of its own sequence.
            decoder_input = tgt[:, :-1]
            labels = tgt[:, 1:]

            logits = transformer(src, decoder_input)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), args.clip)
            optimizer.step()
            scheduler.step()

            step += 1
            # .item() detaches: accumulating the tensor would keep every graph alive.
            running_loss += loss.item()
            running_steps += 1
            window_tokens += int(labels.numel())

            if (step % args.log_every == 0):
                rate = window_tokens / max(time.time() - window_start, 1e-9)
                print(f"epoch {epoch} step {step} | loss {running_loss / running_steps:.4f}"
                      f" | lr {scheduler.get_last_lr()[0]:.2e} | {rate:,.0f} tok/s"
                      f" | {device_memory(device)}")
                window_tokens, window_start = 0, time.time()

            # Length bucketing feeds the model a different tensor shape almost every
            # step, so the caching allocator hoards a block per shape and creeps past
            # the working-set limit. Dropping the cache periodically keeps it flat and,
            # on MPS, measurably faster than letting it spill.
            if (args.empty_cache_every and step % args.empty_cache_every == 0):
                if (device.type == "mps"):
                    torch.mps.empty_cache()
                elif (device.type == "cuda"):
                    torch.cuda.empty_cache()

            if (step % args.save_every == 0):
                save()

            if (args.max_steps is not None and step >= args.max_steps):
                break

        save()
        elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
        print(f"EPOCH {epoch}: {running_loss / max(running_steps, 1):.4f} | TRAINING TIME: {elapsed}")

        if (args.max_steps is not None and step >= args.max_steps):
            print(f"stopping at --max-steps {args.max_steps}")
            break


if (__name__ == "__main__"):
    main()
