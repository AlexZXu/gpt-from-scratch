from transformer.transformer_model import Transformer
from transformer.components import TransformerProps, Embedder
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim
import torch.nn as nn
import time
import datetime
import json

CSV = "data-processor/en-fr-short.csv"
CHECKPOINT = "transformer_weights.pth"
VOCAB = "data-processor/en-fr-short.vocab.json"

class CustomTextDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.csv = pd.read_csv(csv_file, dtype="str")

        # Build vocabularies
        eng_tokens = []
        fra_tokens = []

        self.eng_max_len = 0
        self.fra_max_len = 0

        for eng, fra in zip(self.csv.iloc[:, 0], self.csv.iloc[:, 1]):
            eg = str(eng)
            fr = str(fra)

            eng_split = eg.lower().split()
            fra_split = fr.lower().split()
            eng_tokens.extend(eng_split)
            fra_tokens.extend(fra_split)

            if ((len(eng_split) + 2) > self.eng_max_len):
                self.eng_max_len = (len(eng_split) + 2)
            if ((len(fra_split) + 2) > self.fra_max_len):
                self.fra_max_len = (len(fra_split) + 2)
        
        # Special tokens
        special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]

        self.eng_vocab = {
            token: idx
            for idx, token in enumerate(special_tokens + sorted(set(eng_tokens)))
        }

        self.fra_vocab = {
            token: idx
            for idx, token in enumerate(special_tokens + sorted(set(fra_tokens)))
        }

    def export_vocab(self):
        return self.eng_vocab, self.fra_vocab

    def export_vocab_dims(self):
        return len(self.eng_vocab), len(self.fra_vocab)

    def max_seq_len(self):
        return self.eng_max_len, self.fra_max_len
        
    def __len__(self):
        return len(self.csv)

    def __getitem__(self, idx):
        eng = self.csv.iloc[idx, 0]
        fra = self.csv.iloc[idx, 1]

        eng = "<bos> " + str(eng) + " <eos>"
        fra = "<bos> " + str(fra) + " <eos>"

        eng = eng.lower().split()
        fra = fra.lower().split()

        eng_ids = [
            self.eng_vocab.get(token, self.eng_vocab["<unk>"])
            for token in eng
        ]

        fra_ids = [
            self.fra_vocab.get(token, self.fra_vocab["<unk>"])
            for token in fra
        ]

        return (
            torch.tensor(eng_ids),
            torch.tensor(fra_ids)
        )

def collate_fn(batch):
    inputs = [item[0] for item in batch]
    outputs = [item[1] for item in batch]

    padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=0)
    padded_outputs = pad_sequence(outputs, batch_first=True, padding_value=0)

    return padded_inputs, padded_outputs


def main():
    start_time = time.time()

    device = torch.device("mps")
    torch.set_default_device("mps")
    torch.set_default_dtype(torch.float32)

    ds = CustomTextDataset(csv_file=CSV)
    enc_vocab_dim, dec_vocab_dim = ds.export_vocab_dims()
    enc_max_seq_len, dec_max_seq_len = ds.max_seq_len()

    # The vocab is rebuilt from the CSV on every run, so inference has no way to
    # recover this exact token -> id mapping unless training writes it down.
    eng_vocab, fra_vocab = ds.export_vocab()
    with open(VOCAB, "w") as f:
        json.dump({"src": eng_vocab, "tgt": fra_vocab}, f)

    dl = DataLoader(dataset=ds, batch_size=32, collate_fn=collate_fn)

    props = TransformerProps({
        "enc_max_seq_len": enc_max_seq_len,
        "dec_max_seq_len": dec_max_seq_len,
        "enc_vocab_dim": enc_vocab_dim,
        "dec_vocab_dim": dec_vocab_dim
    })

    transformer = Transformer(transformer_props=props)
    transformer = transformer.to(device=device)
    # Adam's default 1e-3 is too hot for a post-LN transformer with no warmup: the
    # model collapses to predicting the single most common token and the loss sticks
    # at the unigram entropy, which is where the <eos>-less "de de de" output came from.
    adam = optim.Adam(params=transformer.parameters(), lr=1e-4, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(20):
        running_loss = 0
        for batch in dl:
            transformer.zero_grad()

            results = transformer(batch[0], batch[1])
            results = results.reshape(-1, results.shape[-1])

            # generate true tensor
            true_tensor = batch[1]
            true_tensor = torch.roll(true_tensor, shifts=-1, dims=1)
            true_tensor[:, -1] = 0
            true_tensor = true_tensor.flatten()

            loss = criterion(results, true_tensor)
            running_loss += loss.item()

            loss.backward()

            adam.step()

        running_loss /= len(dl)

        # Saving the props alongside the weights so inference rebuilds the same
        # shapes instead of guessing at the TransformerProps defaults.
        torch.save({
            "model": transformer.state_dict(),
            "props": vars(props),
            "vocab": VOCAB,
        }, CHECKPOINT)

        elapsed_time = time.strftime("%H:%M:%S", time.gmtime(time.time() - start_time))
        print(f"EPOCH {epoch}: {running_loss}")
        print(f"TRAINING TIME: {elapsed_time}")


if (__name__ == "__main__"):
    main()