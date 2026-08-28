from encoder import Embedder, MultiHeadAttention
import torch

VOCAB_DIM = 6
EMBEDDING_DIM = 512
MAX_SEQ_LEN = 3
HEADS = 8

def main():
    encoder = Embedder(vocab_dim=VOCAB_DIM, embedding_dim=EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN)
    attention = MultiHeadAttention(num_heads=HEADS, embedding_dim=EMBEDDING_DIM, kq_dim=64, v_dim=64)

    test_tensor = torch.tensor( # (batch, seq_len)
        [
            [1, 2, 5],
            [2, 3, 1],
            [4, 5, 0]
        ]
    )

    encoded, non_padding_matrix = encoder(test_tensor)

    encoded = encoded.unsqueeze(1).repeat(1, HEADS, 1, 1)
    non_padding_matrix = non_padding_matrix.unsqueeze(1).repeat(1, HEADS, 1)

    self_attention = attention(encoded, encoded, encoded, non_padding_matrix)

    print(self_attention)
    print(self_attention.shape)
        

if (__name__ == "__main__"):
    main()