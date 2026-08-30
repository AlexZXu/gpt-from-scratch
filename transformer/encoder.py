import torch
import torch.nn as nn
from components import MultiHeadAttention, Embedder

VOCAB_DIM = 6
EMBEDDING_DIM = 4
MAX_SEQ_LEN = 3
HEADS = 2
KQ_DIM = 3
V_DIM = 3
FF_DIM = 6
MASKING = False
N = 8

class EncoderBlock(nn.Module):
    def __init__(self):
        super(EncoderBlock, self).__init__()
        self.attention = MultiHeadAttention(num_heads=HEADS, embedding_dim=EMBEDDING_DIM, kq_dim=KQ_DIM, v_dim=V_DIM)
        self.norm1 = nn.LayerNorm(normalized_shape=(EMBEDDING_DIM))
        self.norm2 = nn.LayerNorm(normalized_shape=(EMBEDDING_DIM))
        self.ffn = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, FF_DIM),
            nn.ReLU(),
            nn.Linear(FF_DIM, EMBEDDING_DIM)
        )

    def forward(self, X, source_matrix = torch.Tensor([1])):
        # X shape: (batch, seq_len, embedding_dim)
        
        results, attention_scores = self.attention(X, X, X, source_matrix)
        X = X + results
        X = self.norm1(X)

        ffn_res = self.ffn(X)
        X = X + ffn_res
        X = self.norm2(X)

        return X
        

class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()

        self.embedder = Embedder(vocab_dim=VOCAB_DIM, embedding_dim=EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN)
        self.encoder_blocks = []

        for _ in range(N):
            encoder_block = EncoderBlock()
            self.encoder_blocks.append(encoder_block)

    def forward(self, X):
        # X shape: (batch, seq_len)

        embedded, non_padding_matrix = self.embedder(X)

        curr_X = embedded
        block_outputs = []
        for i in range(N):
            enc_block = self.encoder_blocks[i]
            curr_X = enc_block(curr_X, non_padding_matrix)

            block_outputs.append(curr_X)

        return curr_X, block_outputs



