from transformer.encoder import Encoder
from transformer.decoder import Decoder
from transformer.components import TransformerProps
import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, transformer_props : TransformerProps):
        super(Transformer, self).__init__()

        self.encoder = Encoder(props=transformer_props)
        self.decoder = Decoder(props=transformer_props)

    def forward(self, X, Y):
        encoding_res, outputs, enc_padding_mask = self.encoder(X)
        decoder_res = self.decoder(Y, encoding_res, enc_padding_mask) # outputs are unnormalized logits for CrossEntropy

        return decoder_res