"""Timing-only TypeNet reimplementation for the shared Cadence v2 benchmark."""
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence


class TypeNetV2Encoder(nn.Module):
    """Two 128-unit LSTMs with normalization and dropout between layers."""

    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(3, 128, batch_first=True)
        self.normalization = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(0.5)
        self.second = nn.LSTM(128, 128, batch_first=True)

    def forward(self, features, lengths):
        packed = pack_padded_sequence(
            features, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        sequence, _ = self.first(packed)
        data = self.dropout(self.normalization(sequence.data))
        normalized = PackedSequence(
            data, sequence.batch_sizes, sequence.sorted_indices, sequence.unsorted_indices
        )
        _, (hidden, _) = self.second(normalized)
        return hidden[-1]
