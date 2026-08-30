from encoder import Encoder
from decoder import Decoder
import torch
import torch.nn as nn

class Transformer(nn.Module):
    def __init__(self):
        super(Transformer, self).__init__()

        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, X, Y):
        encoding_res, outputs = self.encoder(X)
        decoder_res = self.decoder(Y, encoding_res) # outputs are unnormalized logits for CrossEntropy

        return decoder_res