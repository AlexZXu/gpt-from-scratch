import torch
import torch.nn as nn
from transformer.components import MultiHeadAttention, Embedder, TransformerProps

class EncoderBlock(nn.Module):
    def __init__(self, props: TransformerProps):
        super(EncoderBlock, self).__init__()
        self.attention = MultiHeadAttention(num_heads=props.num_heads, d_model=props.d_model, d_head=props.d_head)
        self.norm1 = nn.LayerNorm(normalized_shape=(props.d_model))
        self.norm2 = nn.LayerNorm(normalized_shape=(props.d_model))
        self.ffn = nn.Sequential(
            nn.Linear(props.d_model, props.d_ff),
            nn.ReLU(),
            nn.Linear(props.d_ff, props.d_model)
        )

    def forward(self, X, source_matrix = torch.Tensor([1])):
        # X shape: (batch, seq_len, embedding_dim)
        
        results, attention_scores, kv_cache = self.attention(X, X, X, source_matrix)
        X = X + results
        X = self.norm1(X)

        ffn_res = self.ffn(X)
        X = X + ffn_res
        X = self.norm2(X)

        return X
        
class Encoder(nn.Module):
    def __init__(self, props: TransformerProps):
        super(Encoder, self).__init__()

        self.props = props

        self.embedder = Embedder(vocab_dim=props.enc_vocab_dim, embedding_dim=props.d_model, max_seq_len=props.enc_max_seq_len)
        self.encoder_blocks = []

        for _ in range(props.n):
            encoder_block = EncoderBlock(props)
            self.encoder_blocks.append(encoder_block)

    def forward(self, X):
        # X shape: (batch, seq_len)

        embedded, non_padding_matrix = self.embedder(X)

        curr_X = embedded
        block_outputs = []
        for i in range(self.props.n):
            enc_block = self.encoder_blocks[i]
            curr_X = enc_block(curr_X, non_padding_matrix)

            block_outputs.append(curr_X)

        return curr_X, block_outputs, non_padding_matrix



