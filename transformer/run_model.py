from transformer.components import Embedder, MultiHeadAttention, TransformerProps
from transformer.encoder import EncoderBlock, Encoder
from transformer.decoder import DecoderBlock, Decoder, DecoderCache
from transformer.transformer_model import Transformer
import torch
import torch.optim as optim
import torch.nn as nn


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

    true_flat = true_tensor.flatten()

    for _ in range(50):
        adam.zero_grad(set_to_none=True)

        outputs = transformer(test_tensor, test_tensor_2)
        outputs = outputs.reshape(-1, outputs.shape[-1])

        loss = criterion(outputs, true_flat)
        print(loss.item())

        loss.backward()
        adam.step()

    input_tensor = torch.tensor([
        [2, 3, 1]
    ])

    transformer.eval()

    # The cache lives with the decode, not on the model, so generation state cannot
    # leak into the next call. Feed only the newest token; the rest is in the cache.
    generated = torch.tensor([[5]])
    cache = transformer.new_cache()

    with torch.no_grad():
        for _ in range(20):
            logits = transformer(input_tensor, generated[:, -1:], cache=cache)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

            generated = torch.cat((generated, next_token), dim=-1)

    print(generated)


if (__name__ == "__main__"):
    main()
