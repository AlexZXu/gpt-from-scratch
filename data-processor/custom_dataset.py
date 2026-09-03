import torch
import pandas as pd
from torch.utils.data import Dataset

class CustomTextDataset(Dataset):
    def __init__(self, csv_file, seq_len, transform=None):
        self.csv = pd.read_csv(csv_file)
        self.seq_len = seq_len

        # Build vocabularies
        eng_tokens = []
        fra_tokens = []

        for eng, fra in zip(self.csv.iloc[:, 0], self.csv.iloc[:, 1]):
            eg = str(eng)
            fr = str(fra)
            eng_tokens.extend(eg.lower().split())
            fra_tokens.extend(fr.lower().split())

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
        
    def __len__(self):
        return len(self.csv)

    def __getitem__(self, idx):
        eng = self.csv.iloc[idx, 0]
        fra = self.csv.iloc[idx, 1]

        eng = "<bos> " + eng + " <eos>"
        fra = "<bos> " + fra + " <eos>"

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


ds = CustomTextDataset(csv_file="en-fr-short.csv", seq_len=50)

eng, fra = ds.export_vocab()
print(len(eng), len(fra))