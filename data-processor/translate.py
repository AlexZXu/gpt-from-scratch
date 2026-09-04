from transformer.transformer_model import Transformer
from transformer.components import TransformerProps
import torch
import json

CHECKPOINT = "transformer_weights.pth"
VOCAB = "data-processor/en-fr-short.vocab.json"  # written by og_custom_dataset.py

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def main():
    device = torch.device("mps")

    with open(VOCAB) as f:
        vocab = json.load(f)

    eng_vocab = vocab["src"]
    fra_vocab = vocab["tgt"]
    fra_words = {idx: token for token, idx in fra_vocab.items()}

    checkpoint = torch.load(CHECKPOINT, weights_only=True)
    props = TransformerProps(checkpoint["props"])

    transformer = Transformer(transformer_props=props)
    transformer.load_state_dict(checkpoint["model"])
    transformer = transformer.to(device=device)
    transformer.eval()

    sentences = [
        "site map",
        "how it works",
        "the technology drives change",
    ]

    for sentence in sentences:
        tokens = sentence.lower().split()
        ids = [BOS_ID] + [eng_vocab.get(token, UNK_ID) for token in tokens] + [EOS_ID]

        src = torch.tensor([ids], device=device)
        generated = transformer.generate(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=50)

        words = []
        for token_id in generated[0].tolist()[1:]:  # skip <bos>
            if (token_id == EOS_ID):
                break
            words.append(fra_words[token_id])

        print(f"en: {sentence}")
        print(f"fr: {' '.join(words)}")


if (__name__ == "__main__"):
    main()
