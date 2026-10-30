import math
import torch
import torch.nn as nn

class Translator(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, pad_idx=0, dim_model= 128):
        super().__init__()
        self.pad_idx = pad_idx
        self.dim_model = dim_model
        self.src_emb = nn.Embedding(src_vocab, dim_model, padding_idx= pad_idx)
        self.tgt_emb = nn.Embedding(tgt_vocab, dim_model, padding_idx= pad_idx)
        self.src_pos = nn.Embedding(512, dim_model)
        self.tgt_pos = nn.Embedding(512, dim_model)
        self.transformer = nn.Transformer(
                    d_model=dim_model, nhead=8, num_encoder_layers=4,
                    num_decoder_layers=4, dim_feedforward=512,
                    dropout=0.1, batch_first=True
                )
        self.output = nn.Linear(dim_model, tgt_vocab)

    def add_positions(self, ids, emb, pos):
        B, L = ids.shape
        positions = torch.arange(L, device=ids.device).unsqueeze(0)
        return emb(ids) * math.sqrt(self.dim_model) + pos(positions)

    def forward(self, src_ids, tgt_input):
        src = self.add_positions(src_ids, self.src_emb, self.src_pos)
        tgt = self.add_positions(tgt_input, self.tgt_emb, self.tgt_pos)
        src_pad = src_ids.eq(self.pad_idx)
        tgt_pad = tgt_input.eq(self.pad_idx)
        causal = torch.ones(
            tgt_input.size(1), tgt_input.size(1),
            device=tgt_input.device, dtype=torch.bool,
        ).triu(diagonal=1)
        states = self.transformer(
            src, tgt, tgt_mask=causal,
            src_key_padding_mask=src_pad,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad
        )
        return self.output(states)
