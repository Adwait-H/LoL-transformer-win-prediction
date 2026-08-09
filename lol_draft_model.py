"""A small transformer for predicting the winner from the ten draft picks."""

import torch
from torch import nn


class DraftTransformer(nn.Module):
    def __init__(self, number_of_champions: int) -> None:
        super().__init__()

        model_size = 64
        self.champion_embedding = nn.Embedding(number_of_champions, model_size)
        self.position_embedding = nn.Embedding(10, model_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_size,
            nhead=8,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.classifier = nn.Linear(model_size, 1)

    def forward(self, champion_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(10, device=champion_ids.device)
        x = self.champion_embedding(champion_ids)
        x = x + self.position_embedding(positions)
        x = self.transformer(x)
        x = x.mean(dim=1)
        return self.classifier(x).squeeze(1)
