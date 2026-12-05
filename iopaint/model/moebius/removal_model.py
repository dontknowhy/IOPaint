from typing import Any

import torch
import torch.nn as nn


class RemovalModel(nn.Module):
    """Moebius 的 latent 去噪器：一个条件 embedding 表 + 9 通道 UNet。

    模型没有文本编码器，条件只来自原图与 mask，因此 `input_ids` 只是选择
    条件/无条件 embedding 行的开关（0..9 为条件、10..19 为无条件），CFG 由此成立。
    """

    def __init__(
        self, diff_model: nn.Module, num_embeddings: int = 20, embedding_dim: int = 3072
    ) -> None:
        super().__init__()
        self.embedding_layer = nn.Embedding(num_embeddings, embedding_dim)
        self.diff_model = diff_model
        self.num_embeddings = num_embeddings

    def forward(
        self, noisy_latents: torch.Tensor, timesteps: torch.Tensor, input_ids: torch.Tensor
    ) -> Any:
        encoder_hidden_states = self.embedding_layer(input_ids)
        return self.diff_model(
            noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=encoder_hidden_states,
        )
