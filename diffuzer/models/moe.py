"""MLP and sparse mixture-of-experts (MoE) feed-forward blocks.

The MoE layer keeps the dense MLP interface used by DiT blocks: a routed set
of ``num_experts`` experts (top-k, Switch-style normalized gates) plus an
optional always-on shared expert. The router and expert projections are
ordinary ``nn.Linear`` layers so the layer is fully compatible with fp16/bf16
autocast, gradient checkpointing and DDP.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class MoE(nn.Module):
    """Sparse feed-forward layer with optional shared expert and aux loss.

    Routing is token-wise (each token selects ``top_k`` of ``num_experts``
    routed experts). Selected router probabilities gate each expert output
    (Switch-style), keeping gradients flowing to the router even for top-1.
    When ``shared_expert`` is enabled, its output is added to the routed
    output for every token (always-active capacity).

    During training ``last_aux_loss`` holds the Switch-style load-balancing
    auxiliary loss (already multiplied by ``aux_loss_coef``), or ``None`` when
    disabled/eval. The DiT backbone sums these into its own ``last_aux_loss``
    so the trainer can add them to the velocity objective.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        *,
        num_experts: int = 4,
        top_k: int = 1,
        shared_expert: bool = True,
        aux_loss_coef: float = 0.01,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
        if aux_loss_coef < 0:
            raise ValueError("aux_loss_coef must be >= 0")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_coef = float(aux_loss_coef)
        self.router = nn.Linear(dim, num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.experts = nn.ModuleList(
            [MLP(dim, hidden_dim) for _ in range(num_experts)]
        )
        self.shared_expert = MLP(dim, hidden_dim) if shared_expert else None
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        # Router probabilities are computed in float32 for stable routing and
        # auxiliary loss even when the activations are fp16/bf16.
        logits = self.router(flat).float()
        probs = F.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        # Use the selected probabilities as gate weights (not fixed ones) so
        # the router receives gradients from the main objective as well as the
        # load-balancing auxiliary loss.
        top_weights = top_vals

        out = torch.zeros_like(flat)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot_idx = torch.where(top_idx == expert_idx)
            if token_idx.numel() == 0:
                if self.training and flat.shape[0] > 0:
                    # Keep every expert in the autograd graph during training
                    # so DDP with find_unused_parameters=False stays static even
                    # if a micro-batch sends zero tokens to one expert.
                    dummy = expert(flat[:1])
                    out = out + dummy.sum() * 0.0
                continue
            h = expert(flat.index_select(0, token_idx))
            w = top_weights[token_idx, slot_idx].to(dtype=h.dtype).unsqueeze(-1)
            out = out.index_add(0, token_idx, h * w)

        if self.shared_expert is not None:
            out = out + self.shared_expert(flat)

        aux: torch.Tensor | None = None
        if self.training and self.aux_loss_coef > 0:
            counts = torch.zeros(
                self.num_experts, dtype=probs.dtype, device=probs.device
            )
            counts.scatter_add_(
                0,
                top_idx.reshape(-1),
                torch.ones(top_idx.numel(), dtype=probs.dtype, device=probs.device),
            )
            frac = counts / float(top_idx.numel())
            mean_prob = probs.mean(dim=0)
            aux = self.num_experts * torch.sum(frac * mean_prob) * self.aux_loss_coef
        self.last_aux_loss = aux
        return out.reshape(shape)
