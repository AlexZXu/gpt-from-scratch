from transformer.transformer_model import Transformer
from transformer.components import TransformerProps
import torch
import json

CHECKPOINT = "transformer_weights.pth"
# Only used for checkpoints saved before the vocab path was recorded in them.
FALLBACK_VOCAB = "data-processor/en-fr-short.vocab.json"

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def main():
    device = torch.device("mps")

    checkpoint = torch.load(CHECKPOINT, weights_only=True)

    # The training run records which vocabulary its ids refer to. Reading it from the
    # checkpoint rather than a constant is what keeps the weights and the token
    # mapping from drifting apart and decoding to unrelated words.
    vocab_path = checkpoint.get("vocab", FALLBACK_VOCAB)
    print(f"vocab: {vocab_path}")

    with open(vocab_path) as f:
        vocab = json.load(f)

    eng_vocab = vocab["src"]
    fra_vocab = vocab["tgt"]
    fra_words = {idx: token for token, idx in fra_vocab.items()}

    props = TransformerProps(checkpoint["props"])

    transformer = Transformer(transformer_props=props)
    transformer.load_state_dict(checkpoint["model"])
    transformer = transformer.to(device=device)
    transformer.eval()

    sentences = [
        "the capital of france is paris.",
        "Since the time of our earliest ancestors, humans have used the motions of celestial objects to position themselves in space and time.",
        "In other parts of the country, dry farming is also practiced in hilly areas, but the yields are limited."
    ]

    for sentence in sentences:
        tokens = sentence.lower().split()
        ids = [BOS_ID] + [eng_vocab.get(token, UNK_ID) for token in tokens] + [EOS_ID]

        src = torch.tensor([ids], device=device)

        print(f"en: {sentence}")
        print("fr: ", end="", flush=True)

        # Each word is written the moment the decoder produces it, so the line fills
        # in at the speed the model is actually running rather than appearing whole.
        words = []

        def emit(step_ids):
            token_id = step_ids[0]
            if (token_id == EOS_ID or token_id == PAD_ID):
                return

            word = fra_words[token_id]
            print(word if not words else f" {word}", end="", flush=True)
            words.append(word)

        transformer.generate(src, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=50, on_token=emit)
        print()


if (__name__ == "__main__"):
    main()
