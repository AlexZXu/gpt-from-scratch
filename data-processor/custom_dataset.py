from transformer.transformer_model import Transformer
from transformer.components import TransformerProps
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim
import torch.nn as nn

class CustomTextDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.csv = pd.read_csv(csv_file)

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

def collate_fn(batch):
    inputs = [item[0] for item in batch]
    outputs = [item[1] for item in batch]

    padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=0)
    padded_outputs = pad_sequence(outputs, batch_first=True, padding_value=0)

    return padded_inputs, padded_outputs


def main():
    ds = CustomTextDataset(csv_file="data-processor\\en-fr-short.csv")
    enc_vocab_dim, dec_vocab_dim = ds.export_vocab_dims()
    enc_max_seq_len, dec_max_seq_len = ds.max_seq_len()

    print(enc_vocab_dim, dec_vocab_dim)
    print(enc_max_seq_len, dec_max_seq_len)

    dl = DataLoader(dataset=ds, batch_size=16, collate_fn=collate_fn)

    props = TransformerProps({})
    transformer = Transformer(transformer_props=)
    adam = optim.Adam(params=transformer.parameters(), betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss()

    # for batch in dl:
    #     transformer.zero_grad()

    #     results = transformer(batch[0], batch[1])

    #     print(results) 

    #     # loss = criterion(outputs, true_tensor)
    #     # print(loss)

    #     # loss.backward()

    #     # adam.step()


if (__name__ == "__main__"):
    main()