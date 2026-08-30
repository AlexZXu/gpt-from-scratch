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
BATCH_DIM = 3

class DecoderBlock(nn.Module):
    def __init__(self):
        super(DecoderBlock, self).__init__()

        self.masked_self_attention = MultiHeadAttention(num_heads=HEADS, embedding_dim=EMBEDDING_DIM, kq_dim=KQ_DIM, v_dim=V_DIM, masked=True)
        self.cross_attention = MultiHeadAttention(num_heads=HEADS, embedding_dim=EMBEDDING_DIM, kq_dim=KQ_DIM, v_dim=V_DIM)
        self.norm1 = nn.LayerNorm(normalized_shape=(EMBEDDING_DIM))
        self.norm2 = nn.LayerNorm(normalized_shape=(EMBEDDING_DIM))
        self.norm3 = nn.LayerNorm(normalized_shape=(EMBEDDING_DIM))
        self.ffn = nn.Sequential(
            nn.Linear(in_features=EMBEDDING_DIM, out_features=FF_DIM),
            nn.ReLU(),
            nn.Linear(in_features=FF_DIM, out_features=EMBEDDING_DIM),
        )

    def forward(self, X, source_matrix, encoder_input):
        # X shape: (batch, seq_len, embedding_dim)

        res1, attention_scores_1 = self.masked_self_attention(X, X, X, source_matrix)
        X = X + res1
        X = self.norm1(X)

        res2, attention_scores_2 = self.masked_self_attention(encoder_input, encoder_input, X, source_matrix)
        X = X + res2
        X = self.norm2(X)

        ffn_res = self.ffn(X)
        X = X + ffn_res
        X = self.norm3(X)
                
        return X


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.embedder = Embedder(vocab_dim=VOCAB_DIM, embedding_dim=EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN)
        self.decoder_blocks = []

        for _ in range(N):
            decoder_block = DecoderBlock()
            self.decoder_blocks.append(decoder_block)

        self.linear = nn.Linear(in_features=EMBEDDING_DIM, out_features=VOCAB_DIM)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, X, enc_input):
        embedded, non_padding_matrix = self.embedder(X)
        curr_X = embedded

        for i in range(N):
            dec_block = self.decoder_blocks[i]

            curr_X = dec_block(curr_X, non_padding_matrix, enc_input)

        X = self.linear(curr_X)

        assert X.shape == (BATCH_DIM, MAX_SEQ_LEN, EMBEDDING_DIM)

        return X