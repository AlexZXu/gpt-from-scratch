from encoder import Embedder, MultiHeadAttention
import torch

VOCAB_DIM = 6
EMBEDDING_DIM = 4
MAX_SEQ_LEN = 3
HEADS = 2

def main():
    encoder = Embedder(vocab_dim=VOCAB_DIM, embedding_dim=EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN)
    attention = MultiHeadAttention(num_heads=HEADS, embedding_dim=EMBEDDING_DIM, kq_dim=3, v_dim=3)

    test_tensor = torch.tensor( # (batch, seq_len)
        [
            [1, 2, 5],
            [2, 3, 1],
            [4, 5, 0]
        ]
    )

    test_tensor_2 = torch.tensor(
        [
            [4],
            [2],
            [5]
        ]
    )


    encoded, non_padding_matrix = encoder(test_tensor)
    encoded2, non_padding_matrix_2 = encoder(test_tensor_2)

    self_attention, attention_scores = attention(encoded, encoded, encoded2, non_padding_matrix) # V, K, Q

    print(attention_scores)
    print(self_attention)
    print(self_attention.shape)
        

if (__name__ == "__main__"):
    main()