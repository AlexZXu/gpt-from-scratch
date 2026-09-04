import torch
import torch.nn as nn
from transformer.components import MultiHeadAttention, Embedder, TransformerProps, KVCache


class DecoderCache:
    def __init__(self, num_layers: int):
        self.self_attn = [KVCache() for _ in range(num_layers)]
        self.cross_attn = [KVCache() for _ in range(num_layers)]

        self.encoder_output = None
        self.encoder_padding_mask = None
        self.self_padding_mask = None

    def __len__(self) -> int:
        """Decoder positions cached so far; also the next position index."""
        return len(self.self_attn[0])

    def extend_self_padding_mask(self, new_mask: torch.Tensor) -> torch.Tensor:
        if (self.self_padding_mask is None):
            self.self_padding_mask = new_mask
        else:
            self.self_padding_mask = torch.cat((self.self_padding_mask, new_mask), dim=1)

        return self.self_padding_mask

    def reset(self):
        for cache in self.self_attn:
            cache.reset()
        for cache in self.cross_attn:
            cache.reset()

        self.encoder_output = None
        self.encoder_padding_mask = None
        self.self_padding_mask = None


class DecoderBlock(nn.Module):
    def __init__(self, props: TransformerProps):
        super(DecoderBlock, self).__init__()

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

    def forward(self,
                X,
                self_padding_mask,
                encoder_output,
                encoder_padding_mask,
                self_cache: KVCache = None,
                cross_cache: KVCache = None):
        # X shape: (batch, new_seq_len, d_model) -- only the positions not yet cached.

        res1, _ = self.masked_self_attention(X, X, X, key_padding_mask=self_padding_mask, cache=self_cache)
        X = X + res1
        X = self.norm1(X)

        res2, _ = self.cross_attention(encoder_output, encoder_output, X, key_padding_mask=encoder_padding_mask, cache=cross_cache, is_cross_attention=True)
        X = X + res2
        X = self.norm2(X)

        ffn_res = self.ffn(X)
        X = X + ffn_res
        X = self.norm3(X)

        return X


class Decoder(nn.Module):
    def __init__(self, props: TransformerProps):
        super(Decoder, self).__init__()
        self.props = props

        self.embedder = Embedder(vocab_dim=props.dec_vocab_dim, embedding_dim=props.d_model, max_seq_len=props.dec_max_seq_len)

        self.decoder_blocks = nn.ModuleList(
            DecoderBlock(props=props) for _ in range(props.n)
        )

        self.linear = nn.Linear(in_features=props.d_model, out_features=props.dec_vocab_dim)

    def forward(self, X, encoder_output, encoder_padding_mask, cache: DecoderCache = None):
        # With a cache, X holds only the tokens appended since the last call, and the
        # returned logits cover only those positions.

        position_offset = len(cache) if cache is not None else 0

        embedded, non_padding_matrix = self.embedder(X, position_offset=position_offset)

        if (cache is not None):
            # Self-attention keys span the whole history, so its padding mask has to too.
            self_padding_mask = cache.extend_self_padding_mask(non_padding_matrix)
        else:
            self_padding_mask = non_padding_matrix

        curr_X = embedded
        for i, dec_block in enumerate(self.decoder_blocks):
            curr_X = dec_block(
                curr_X,
                self_padding_mask,
                encoder_output,
                encoder_padding_mask,
                self_cache=cache.self_attn[i] if cache is not None else None,
                cross_cache=cache.cross_attn[i] if cache is not None else None,
            )

        return self.linear(curr_X)
