"""Late-fusion graph models.

Each patient sample has three graphs (health check-up, questionnaire, pathology). Each graph is encoded by its own
GNN, the visit nodes are pooled into one vector per modality, and a gate fuses the three vectors before a multi-label
head (one logit per target pathology).

    gat  Temporal graph attention fusion   GAT layers; visit pooling = attention with a learned time decay
                                            (weight ~ softmax(w.h + b - softplus(lambda) * delta_t)); node inputs carry
                                            delta_t and the visit position.
    gcn  Graph convolutional fusion        GCN layers; visit pooling = mean; no temporal information (delta_t and visit
                                            position are not node inputs, visit-to-visit edges are removed).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import softmax as scatter_softmax

from .data import MODALITIES

# Architecture used for all reported runs.
ARCH = {"hidden": 64, "n_layers": 2, "heads": 4, "dropout": 0.3}
MODELS = {
    "gat": {"conv": "gat", "temporal": True, "name": "Temporal graph attention fusion"},
    "gcn": {"conv": "gcn", "temporal": False, "name": "Graph convolutional fusion"},
}


def make_conv(kind, dim, heads, dropout):
    if kind == "gcn":
        return GCNConv(dim, dim, add_self_loops=True)
    if kind == "gat":
        return GATConv(dim, dim // heads, heads=heads, dropout=dropout, add_self_loops=True)
    raise ValueError(kind)


class ModalityEncoder(nn.Module):
    """GNN over one modality graph, followed by pooling of the visit nodes."""

    def __init__(self, vocab_size, hidden, n_layers, conv, heads, dropout, temporal):
        super().__init__()
        self.temporal = temporal
        self.dropout = dropout
        self.state_emb = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.visit_emb = nn.Parameter(torch.randn(hidden) * 0.02)
        self.in_proj = nn.Linear(hidden + (3 if temporal else 1), hidden)
        self.convs = nn.ModuleList([make_conv(conv, hidden, heads, dropout) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        # The attention layer is always constructed so that the random initialisation of the following parameters is
        # identical for both models; the non-temporal model does not keep it.
        att = nn.Linear(hidden, 1)
        if temporal:
            self.att = att
            self.time_decay = nn.Parameter(torch.tensor(0.5))

    def forward(self, state, is_visit, delta_t, visit_pos, edge_index, batch, n_graphs):
        h = self.state_emb(state) + is_visit.unsqueeze(-1) * self.visit_emb
        feats = [is_visit.unsqueeze(-1)]
        if self.temporal:
            feats += [delta_t.unsqueeze(-1), visit_pos.float().unsqueeze(-1)]
        h = self.in_proj(torch.cat([h] + feats, dim=-1))
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            h = norm(F.elu(h))
            h = F.dropout(h, p=self.dropout, training=self.training)

        vmask = is_visit > 0.5
        bv = batch[vmask]
        out = h.new_zeros((n_graphs, h.size(-1)))
        if bool(vmask.any()):
            if self.temporal:
                logit = self.att(h).squeeze(-1) - F.softplus(self.time_decay) * delta_t
                w = scatter_softmax(logit[vmask], bv, num_nodes=n_graphs)
            else:
                cnt = torch.zeros(n_graphs, device=h.device, dtype=h.dtype).index_add(
                    0, bv, torch.ones_like(bv, dtype=h.dtype))
                w = (1.0 / cnt.clamp(min=1))[bv]
            out = out.index_add(0, bv, w.unsqueeze(-1) * h[vmask])
        # A graph without visit nodes falls back to the mean of all its nodes.
        has_visit = torch.zeros(n_graphs, dtype=torch.bool, device=h.device)
        if bool(vmask.any()):
            has_visit.index_fill_(0, bv.unique(), True)
        if not bool(has_visit.all()):
            cnt = torch.zeros(n_graphs, device=h.device).index_add(0, batch, torch.ones_like(batch, dtype=h.dtype))
            mean = h.new_zeros((n_graphs, h.size(-1))).index_add(0, batch, h) / cnt.clamp(min=1).unsqueeze(-1)
            out = torch.where(has_visit.unsqueeze(-1), out, mean)
        return out


class LateFusionGNN(nn.Module):
    """Three modality encoders + gated late fusion + multi-label head."""

    def __init__(self, vocab_sizes, n_targets, conv, temporal, hidden=64, n_layers=2, heads=4, dropout=0.3):
        super().__init__()
        self.temporal = temporal
        self.modalities = list(MODALITIES)
        self.encoders = nn.ModuleDict({
            m: ModalityEncoder(vocab_sizes[m], hidden, n_layers, conv, heads, dropout, temporal)
            for m in self.modalities})
        self.gate = nn.Linear(hidden * len(self.modalities), len(self.modalities))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, n_targets))

    def forward(self, batch, n_graphs):
        embs = [self.encoders[m](batch[f"{m}_state"], batch[f"{m}_is_visit"], batch[f"{m}_delta_t"],
                                 batch[f"{m}_visit_pos"], batch[f"{m}_edge_index"], batch[f"{m}_batch"], n_graphs)
                for m in self.modalities]
        present = torch.stack([batch[f"{m}_present"].float() for m in self.modalities], dim=1)   # (B, M)
        g = self.gate(torch.cat(embs, dim=-1)).masked_fill(present < 0.5, float("-inf"))       # missing modality -> 0
        w = torch.nan_to_num(torch.softmax(g, dim=1), nan=1.0 / len(self.modalities))
        fused = (w.unsqueeze(-1) * torch.stack(embs, dim=1)).sum(dim=1)
        return self.head(fused)


def build_model(name, vocab_sizes, n_targets):
    spec = MODELS[name]
    return LateFusionGNN(vocab_sizes, n_targets, spec["conv"], spec["temporal"], **ARCH)


def collate(graphs, rows, device, temporal):
    """Merge the graphs of `rows` into one disjoint graph per modality.

    For the non-temporal model the edges between two visit nodes are removed.
    """
    out = {}
    for m in MODALITIES:
        states, isv, dts, pos, eidx, ebatch, present = [], [], [], [], [], [], []
        offset = 0
        for gi, i in enumerate(rows):
            g = graphs[i][m]
            n = len(g["state"])
            states.append(g["state"]); isv.append(g["is_visit"]); dts.append(g["delta_t"]); pos.append(g["visit_pos"])
            if g["edge_index"].shape[1]:
                eidx.append(g["edge_index"] + offset)
            ebatch.append(np.full(n, gi, dtype=np.int64))
            present.append(1.0 if g["present"] else 0.0)
            offset += n
        out[f"{m}_state"] = torch.as_tensor(np.concatenate(states)).to(device)
        out[f"{m}_is_visit"] = torch.as_tensor(np.concatenate(isv)).to(device)
        out[f"{m}_delta_t"] = torch.as_tensor(np.concatenate(dts)).to(device)
        out[f"{m}_visit_pos"] = torch.as_tensor(np.concatenate(pos)).to(device)
        out[f"{m}_edge_index"] = torch.as_tensor(
            np.concatenate(eidx, axis=1) if eidx else np.zeros((2, 0), dtype=np.int64)).to(device)
        out[f"{m}_batch"] = torch.as_tensor(np.concatenate(ebatch)).to(device)
        out[f"{m}_present"] = torch.as_tensor(np.array(present, dtype=np.float32)).to(device)
        if not temporal and out[f"{m}_edge_index"].shape[1]:
            ei, iv = out[f"{m}_edge_index"], out[f"{m}_is_visit"] > 0.5
            out[f"{m}_edge_index"] = ei[:, ~(iv[ei[0]] & iv[ei[1]])]
    return out


@torch.no_grad()
def predict(model, graphs, device, batch_size=96):
    """Sigmoid probabilities (n_samples, n_targets) for all samples."""
    model.eval()
    out = []
    for start in range(0, len(graphs), batch_size):
        rows = np.arange(start, min(start + batch_size, len(graphs)))
        out.append(torch.sigmoid(model(collate(graphs, rows, device, model.temporal), len(rows))).cpu().numpy())
    return np.concatenate(out)
