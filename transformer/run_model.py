from components import Embedder, MultiHeadAttention
from encoder import EncoderBlock, Encoder
import torch


def main():

    test_tensor = torch.tensor( # (batch, seq_len)
        [
            [1, 2, 5],
            [2, 3, 1],
            [4, 5, 0]
        ]
    )

    encoder = Encoder()

    res, outputs = encoder(test_tensor)

    print(outputs)
    print(res.shape)


if (__name__ == "__main__"):
    main()