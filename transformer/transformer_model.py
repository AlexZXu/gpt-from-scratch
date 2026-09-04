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
        self.training = True
        self.encoding_res = None
        self.kv_cache = None

    def forward(self, X, Y, training=True):
        self.training = training

        if (self.training):
            encoding_res, outputs, enc_padding_mask = self.encoder(X)
            decoder_res = self.decoder(Y, encoding_res, enc_padding_mask) # outputs are unnormalized logits for CrossEntropy
        else:
            enc_padding_mask = None
            if (self.encoding_res is None):
                encoding_res, outputs, enc_padding_mask = self.encoder(X)
                self.encoding_res = encoding_res

            decoder_res = self.decoder(Y, self.encoding_res, enc_padding_mask, self.kv_cache)
        
        return decoder_res