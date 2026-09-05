from transformer.encoder import Encoder
from transformer.decoder import Decoder, DecoderCache
from transformer.components import TransformerProps
import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, transformer_props: TransformerProps):
        super(Transformer, self).__init__()

        self.props = transformer_props
        self.encoder = Encoder(props=transformer_props)
        self.decoder = Decoder(props=transformer_props)

    def new_cache(self) -> DecoderCache:
        return DecoderCache(num_layers=self.props.n)

    def forward(self, X, Y, cache: DecoderCache = None):
        """Unnormalized logits for the decoder positions in Y.

        Without a cache this is a plain full forward pass (training, or scoring a
        whole sequence). With a cache, Y holds only the tokens appended since the
        last call and the encoder runs only on the first call.
        """

        if (cache is None or cache.encoder_output is None):
            encoder_output, _, encoder_padding_mask = self.encoder(X)

            if (cache is not None):
                cache.encoder_output = encoder_output
                cache.encoder_padding_mask = encoder_padding_mask
        else:
            encoder_output = cache.encoder_output
            encoder_padding_mask = cache.encoder_padding_mask

        return self.decoder(Y, encoder_output, encoder_padding_mask, cache=cache)

    @torch.no_grad()
    def generate(self, X, bos_id, eos_id, max_new_tokens=50, use_cache=True, on_token=None):
        """Greedy decode. Returns (batch, generated_len) starting with bos_id.

        Assumes no padding in the decoder input, which holds for greedy decoding:
        every sequence in the batch grows by exactly one token per step.

        on_token, when given, is called with the ids decoded at each step (one per
        batch row) as soon as they are produced, so a caller can show a translation
        while it is being generated instead of only once the loop has finished. A
        row that has already emitted its <eos> keeps reporting padding.
        """

        was_training = self.training
        self.eval()

        batch_size = X.shape[0]
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=X.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=X.device)

        cache = self.new_cache() if use_cache else None

        for _ in range(max_new_tokens):
            # With a cache only the newest token is fed in; without one the model has
            # no memory of previous steps, so the whole prefix goes through again.
            decoder_input = generated[:, -1:] if use_cache else generated

            logits = self(X, decoder_input, cache=cache)
            next_token = logits[:, -1, :].argmax(dim=-1)

            # Anything already past its <eos> keeps emitting padding.
            next_token = next_token.masked_fill(finished, 0)
            generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)

            if (on_token is not None):
                on_token(next_token.tolist())

            finished = finished | (next_token == eos_id)
            if (bool(finished.all())):
                break

        if (was_training):
            self.train()

        return generated
