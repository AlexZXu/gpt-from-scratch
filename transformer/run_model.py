from transformer.components import Embedder, MultiHeadAttention, TransformerProps
from transformer.encoder import EncoderBlock, Encoder
from transformer.decoder import DecoderBlock, Decoder
from transformer.transformer_model import Transformer
import torch
import torch.optim as optim
import torch.nn as nn

VOCAB_DIM = 6
EMBEDDING_DIM = 4
MAX_SEQ_LEN = 3
HEADS = 2
KQ_DIM = 3
V_DIM = 3
FF_DIM = 6
MASKING = False
N = 8

def main():
    # 0 is padding
    # n-1 is end of sequence

    test_tensor = torch.tensor( # (batch, seq_len)
        [
            [1, 2, 2],
            [2, 3, 1],
            [4, 3, 0]
        ]
    )

    test_tensor_2 = torch.tensor(
        [
            [5, 1, 2],
            [5, 3, 4],
            [5, 2, 3]   
        ]
    )

    true_tensor = torch.tensor(
        [
            [1, 2, 4],
            [3, 4, 1],
            [2, 3, 1]
        ]
    )

    transformer_properties = TransformerProps(args={})
    transformer = Transformer(transformer_props=transformer_properties)
    adam = optim.Adam(params=transformer.parameters(), betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss()

    for _ in range(4000):
        transformer.zero_grad()

        outputs = transformer(test_tensor, test_tensor_2)

        outputs = outputs.reshape(-1, outputs.shape[-1])
        true_tensor = true_tensor.flatten()

        loss = criterion(outputs, true_tensor)
        print(loss)

        loss.backward()

        adam.step()


if (__name__ == "__main__"):
    main()