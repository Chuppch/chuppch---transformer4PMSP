"""FRE and the minimal adapter for the original PMSP state matrix."""
import torch
import config
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class RelationMessageLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2 * hidden_dim + 2, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, hidden_dim))
        self.update = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU())
        self.norm = nn.LayerNorm(hidden_dim)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "update.0.weight"
        weight = state_dict.get(key)
        hidden_dim = self.update[0].out_features
        if weight is not None and weight.shape == (hidden_dim, 2 * hidden_dim):
            # Keep the previous update for checkpoints trained without the Query path.
            state_dict[key] = nn.functional.pad(weight, (0, hidden_dim))
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, h, setup, current_family=-1):
        n, width = h.shape
        target = h[:, None, :].expand(n, n, width)
        source = h[None, :, :].expand(n, n, width)
        edges = torch.stack((setup, setup.T), dim=-1)
        messages = self.message(torch.cat((target, source, edges), dim=-1))
        mask = ~torch.eye(n, dtype=torch.bool, device=h.device)
        pooled = (messages * mask[..., None]).sum(dim=1) / max(n - 1, 1)
        # Preserve the current family's message independently of the neighbor mean.
        query_message = (
            messages[:, current_family, :] if current_family >= 0 else torch.zeros_like(h)
        )
        return self.norm(h + self.update(torch.cat((h, pooled, query_message), dim=-1)))


class FamilyRelationEncoder(nn.Module):
    """FRE(S,c,f): return [d_r], or [N_F,d_r] when f is omitted.

    In a symmetric graph, equivalent families intentionally receive equal
    embeddings. Pairwise same-family relations are preserved separately below.
    """
    def __init__(self, output_dim=16, hidden_dim=32):
        super().__init__()
        self.output_dim = output_dim
        self.input_mlp = nn.Sequential(nn.Linear(9, hidden_dim), nn.ReLU())
        self.layers = nn.ModuleList([RelationMessageLayer(hidden_dim) for _ in range(2)])
        self.output_mlp = nn.Linear(hidden_dim, output_dim)

    def forward(self, setup, current_family=-1, family=None, setup_scale=10.0):
        if setup.ndim != 2 or setup.shape[0] != setup.shape[1] or setup.shape[0] == 0:
            raise ValueError("FRE requires a nonempty square setup matrix")
        n = len(setup)
        if not -1 <= current_family < n or setup_scale <= 0:
            raise ValueError("Invalid query family or setup scale")
        setup = setup / setup_scale
        mask = ~torch.eye(n, dtype=torch.bool, device=setup.device)

        def stats(matrix):
            mean = (matrix * mask).sum(dim=1) / max(n - 1, 1)
            variance = (((matrix - mean[:, None]) ** 2) * mask).sum(dim=1) / max(n - 1, 1)
            if n == 1:
                minimum = maximum = torch.zeros_like(mean)
            else:
                minimum = matrix.masked_fill(~mask, float("inf")).min(dim=1).values
                maximum = matrix.masked_fill(~mask, -float("inf")).max(dim=1).values
            return torch.stack((mean, variance, minimum, maximum), dim=-1)

        query = (torch.arange(n, device=setup.device) == current_family).to(setup.dtype)
        features = torch.cat((query[:, None], stats(setup), stats(setup.T)), dim=-1)
        h = self.input_mlp(features)
        for layer in self.layers:
            h = layer(h, setup, current_family)
        embeddings = self.output_mlp(h)
        if family is None:
            return embeddings
        if not 0 <= family < n:
            raise ValueError("Target family outside matrix")
        return embeddings[family]


class FamilyStateEncoder(nn.Module):
    """Keep original numeric state columns; replace only family one-hot slots.

    Environment IDs stay one-based. They are lookup indices, never NN features.
    Pairwise equality is supplied separately to preserve same-family relations
    even when a symmetric setup graph gives two families identical embeddings.
    """
    def __init__(self, input_size, relation_mode=None):
        super().__init__()
        self.fre = (None if relation_mode == "local"
                    else FamilyRelationEncoder(config.relation_dim, config.relation_hidden))
        # The original relationship path also uses a same-family attention bias.
        self.use_same_family = relation_mode is None
        self.output_dim = input_size + 1 + config.relation_dim
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)

    def forward(self, observations):
        if isinstance(observations, dict):
            observations = [observations]
        device = self._device_anchor.device
        states, actions, relations = [], [], []
        for observation in observations:
            base = torch.as_tensor(observation['state'], dtype=torch.float32, device=device)
            setup = torch.as_tensor(observation['setup_matrix'], dtype=torch.float32, device=device)
            family = torch.as_tensor(observation['family_ids'], dtype=torch.long, device=device) - 1
            current = int(observation['current_family']) - 1
            current = max(current, -1)
            known = family >= 0
            indices = family.clamp_min(0)
            if (indices >= len(setup)).any():
                raise ValueError('Family ID outside setup matrix')
            direct = base.new_zeros((len(base), 1))
            if current >= 0:
                direct[:, 0] = setup[current, indices] * known / config.d_max

            if self.fre is None:
                # Match the global model's input width without providing global information.
                global_features = base.new_zeros((len(base), config.relation_dim))
            else:
                embedding = self.fre(setup, current, setup_scale=config.setup_time)
                global_features = embedding[indices] * known[:, None]
            states.append(torch.cat((base, direct, global_features), dim=-1))
            actions.append(torch.arange(len(base), device=device) < observation['job_count'])
            if self.use_same_family:
                relations.append(((family[:, None] == family[None, :]) & known[:, None] & known[None, :]).float())
        state = pad_sequence(states, batch_first=True)
        valid = pad_sequence([torch.ones(len(s), dtype=torch.bool, device=device) for s in states], batch_first=True)
        action_mask = pad_sequence(actions, batch_first=True)
        same_family = None
        if self.use_same_family:
            width = state.shape[1]
            same_family = torch.stack([
                torch.nn.functional.pad(r, (0, width - len(r), 0, width - len(r))) for r in relations
            ])
        return state, valid, action_mask, same_family
