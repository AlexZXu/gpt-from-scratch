import torch
import torch.nn as nn
from transformer.components import MultiHeadAttention, Embedder, TransformerProps

class DecoderBlock(nn.Module):
    def __init__(self, props: TransformerProps):
        super(DecoderBlock, self).__init__()

        self.enc_kv_cache = None
        self.self_kv_cache = None

        self.masked_self_attention = MultiHeadAttention(num_heads=props.num_heads, d_model=props.d_model, d_head=props.d_head, masked=True)
        self.cross_attention = MultiHeadAttention(num_heads=props.num_heads, d_model=props.d_model, d_head=props.d_head)
        self.norm1 = nn.LayerNorm(normalized_shape=(props.d_model))
        self.norm2 = nn.LayerNorm(normalized_shape=(props.d_model))
        self.norm3 = nn.LayerNorm(normalized_shape=(props.d_model))
        self.ffn = nn.Sequential(
            nn.Linear(in_features=props.d_model, out_features=props.d_ff),
            nn.ReLU(),
            nn.Linear(in_features=props.d_ff, out_features=props.d_model),
        )

    def forward(self, X, source_matrix, encoder_input, enc_padding_mask, training=True):
        # X shape: (batch, seq_len, embedding_dim)

        res1, attention_scores_1, self_kv_cache = self.masked_self_attention(X, X, X, source_matrix, kv_cache=self.self_kv_cache, training=training)
        X = X + res1
        X = self.norm1(X)
        self.self_kv_cache = self_kv_cache

        res2, attention_scores_2, enc_kv_cache = self.cross_attention(encoder_input, encoder_input, X, enc_padding_mask, kv_cache=self.enc_kv_cache, mode="cross", training=training)
        X = X + res2
        X = self.norm2(X)
        if (self.enc_kv_cache == None):
            self.enc_kv_cache = enc_kv_cache

        ffn_res = self.ffn(X)
        X = X + ffn_res
        X = self.norm3(X)
                
        return X


class Decoder(nn.Module):
    def __init__(self, props: TransformerProps):
        super(Decoder, self).__init__()
        self.props = props

        self.embedder = Embedder(vocab_dim=props.dec_vocab_dim, embedding_dim=props.d_model, max_seq_len=props.dec_max_seq_len)
        self.decoder_blocks = []

        for _ in range(props.n):
            decoder_block = DecoderBlock(props=self.props)
            self.decoder_blocks.append(decoder_block)

        self.linear = nn.Linear(in_features=props.d_model, out_features=props.dec_vocab_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, X, enc_input, enc_padding_mask, training=True):
        embedded, non_padding_matrix = self.embedder(X)
        curr_X = embedded

        for i in range(self.props.n):
            dec_block = self.decoder_blocks[i]

            curr_X = dec_block(curr_X, non_padding_matrix, enc_input, enc_padding_mask, training=training)

        X = self.linear(curr_X)

        return X