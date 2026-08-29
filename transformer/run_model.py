from components import Embedder, MultiHeadAttention
from encoder import EncoderBlock, Encoder
from decoder import DecoderBlock
import torch

VOCAB_DIM = 6
EMBEDDING_DIM = 4
MAX_SEQ_LEN = 3

def main():

    test_tensor = torch.tensor( # (batch, seq_len)
        [
            [1, 2, 5],
            [2, 3, 1],
            [4, 5, 0]
        ]
    )

    encoder = Encoder()

    encoding_res, outputs = encoder(test_tensor)

    print(encoding_res)

    embedder = Embedder(vocab_dim=VOCAB_DIM, embedding_dim=EMBEDDING_DIM, max_seq_len=MAX_SEQ_LEN)
    embed_tensor, non_padding_matrix = embedder(test_tensor)

    decoder_block = DecoderBlock()

    test = decoder_block(embed_tensor, non_padding_matrix, encoding_res)

    print(test)

if (__name__ == "__main__"):
    main()