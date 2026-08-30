# GPT From Scratch

Building a GPT-style transformer from scratch in PyTorch.

- `transformer/components.py` — embedding + positional encoding, multi-head attention (plus earlier single-head and per-head-weight versions kept for reference)
- `transformer/encoder.py` — encoder block (self-attention, FFN, residuals + layer norm) and the stack of N blocks
- `transformer/decoder.py` — decoder block (masked self-attention, cross-attention, FFN) and the stack plus the output projection to vocab logits
- `transformer/transformer_model.py` — full encoder–decoder model tying the two stacks together
- `transformer/run_model.py` — scratch script for running the pieces (toy overfit loop with Adam + cross-entropy)
