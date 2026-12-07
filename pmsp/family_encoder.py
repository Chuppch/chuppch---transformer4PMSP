"""Query-conditioned family relations for the A3 state representation."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import IDENTITY_DIM, MODEL_CONFIG


class _FamilyAttention(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.W_msg = nn.Linear(input_dim + 2, output_dim, bias=False, dtype=torch.float64)
        self.w_att = nn.Linear(2 * input_dim + 2, 1, bias=False, dtype=torch.float64)
        self.W_self = nn.Linear(input_dim, output_dim, bias=False, dtype=torch.float64)

    def forward(self, h, edges, off_diagonal):
        self_message = self.W_self(h)
        n_f, width = h.shape
        if n_f == 1:
            return self_message.relu()

        # Entry (f, g) combines receiver f, sender g, and both setup directions.
        receiver = h[:, None, :].expand(n_f, n_f, width)
        sender = h[None, :, :].expand(n_f, n_f, width)
        messages = self.W_msg(torch.cat((sender, edges), dim=-1))
        logits = self.w_att(torch.cat((receiver, sender, edges), dim=-1)).squeeze(-1)
        logits = F.leaky_relu(logits, negative_slope=0.01)
        weights = logits.masked_fill(~off_diagonal, -torch.inf).softmax(dim=1)
        return (self_message + (weights.unsqueeze(-1) * messages).sum(dim=1)).relu()


class FamilyEncoder(nn.Module):
    """Map the normalized setup matrix, query family, and identities to family vectors."""

    def __init__(self):
        super().__init__()
        width = MODEL_CONFIG["encoder_dim"]
        self.layer1 = _FamilyAttention(IDENTITY_DIM + 5, width)
        self.layer2 = _FamilyAttention(width, width)

    def forward(self, A, c, R):
        n_f = A.shape[0]
        off_diagonal = ~torch.eye(n_f, dtype=torch.bool, device=A.device)
        if n_f == 1:
            # A single family has no off-diagonal setup costs.
            stats = A.new_zeros((1, 4))
        else:
            outgoing = A[off_diagonal].reshape(n_f, n_f - 1)
            incoming = A.T[off_diagonal].reshape(n_f, n_f - 1)
            stats = torch.stack((
                outgoing.mean(dim=1),
                incoming.mean(dim=1),
                outgoing.std(dim=1, unbiased=False),
                incoming.std(dim=1, unbiased=False),
            ), dim=1)

        family_ids = torch.arange(1, n_f + 1, device=A.device)
        query_indicator = (family_ids == c).to(A.dtype).unsqueeze(1)
        h = torch.cat((R, query_indicator, stats), dim=1)
        edges = torch.stack((A, A.T), dim=-1)
        h = self.layer1(h, edges, off_diagonal)
        return self.layer2(h, edges, off_diagonal)
