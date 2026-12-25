"""The MINT model and its training loss.

Input   feats  [N, feat_dim]  frozen patch embeddings of the N spots of one slide
        coords [N, 2]         spot coordinates in pixels
Output  [N, n_genes]          predicted log1p expression

Forward pass:
  1. descriptor  n_i = mean feature of spot i and its k nearest spatial neighbors
  2. graph       link i to the k_sim spots with the closest descriptors (anywhere on the slide)
  3. L blocks    X = X + NeighborAttention(LN(X)) + W * AttentionPool(LN(X));  X = X + FFN(LN(X))
  4. head        LayerNorm -> Linear

Module names match the original research code, so its checkpoints load unchanged.
"""
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# How the attention neighbors are chosen (the paper's neighborhood ablation).
#   mint    : similar microenvironment descriptors (proposed)
#   spatial : nearest in space, using k neighbors (k_sim is ignored)
#   patch   : most similar patch embeddings
#   random  : random graph, fixed per slide and per run
NEIGHBORHOODS = ("mint", "spatial", "patch", "random")


# ------------------------------------------------------------------ graphs
def knn(z: torch.Tensor, k: int):
    """k nearest rows of z in Euclidean distance, excluding self -> (idx [N,k], dist [N,k])."""
    d = torch.cdist(z, z)
    d.fill_diagonal_(float("inf"))
    dist, idx = torch.topk(d, min(k, z.size(0) - 1), dim=1, largest=False)
    return idx, dist


def microenvironment_descriptor(feats: torch.Tensor, nbr_idx: torch.Tensor) -> torch.Tensor:
    """Mean feature of each spot and its spatial neighbors."""
    return (feats[nbr_idx].sum(1) + feats) / (nbr_idx.size(1) + 1)


def _coords_digest(coords: torch.Tensor) -> bytes:
    return hashlib.sha1(coords.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()).digest()


def random_graph(coords: torch.Tensor, k: int, salt: int):
    """k random distinct neighbors per spot; deterministic given the slide and the run's salt."""
    n = coords.size(0)
    seed = (int.from_bytes(_coords_digest(coords)[:7], "little") ^ salt) & 0x7FFFFFFFFFFFFF
    g = torch.Generator(device=coords.device).manual_seed(int(seed))
    r = torch.rand(n, n, device=coords.device, generator=g)
    r.fill_diagonal_(float("inf"))
    idx = torch.topk(r, min(k, n - 1), dim=1, largest=False).indices
    return idx, torch.ones(idx.shape, device=coords.device)


# ------------------------------------------------------------------ layers
class RBF(nn.Module):
    """exp(-gamma_r * d^2) with gamma_r log-spaced in [1e-3, 1e1]."""

    def __init__(self, num: int = 16):
        super().__init__()
        self.register_buffer("gammas", torch.logspace(-3, 1, num))

    def forward(self, dist):
        return torch.exp(-self.gammas * dist.unsqueeze(-1) ** 2)


class NeighborAttention(nn.Module):
    """Multi-head attention over each spot's neighbors, with a learned distance bias per head."""

    def __init__(self, dim, n_heads, num_rbf=16, dropout=0.1):
        super().__init__()
        self.h, self.dh = n_heads, dim // n_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.dist_bias = nn.Linear(num_rbf, n_heads)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, nbr_idx, rbf, use_distance_bias=True):
        N, k = nbr_idx.shape
        v = self.v(x)[nbr_idx].view(N, k, self.h, self.dh)
        q = self.q(x).view(N, self.h, self.dh)
        key = self.k(x)[nbr_idx].view(N, k, self.h, self.dh)
        logits = torch.einsum("nhd,nkhd->nhk", q, key) / math.sqrt(self.dh)
        if use_distance_bias:
            logits = logits + self.dist_bias(rbf).permute(0, 2, 1)
        a = self.drop(logits.softmax(dim=-1))
        return self.o(torch.einsum("nhk,nkhd->nhd", a, v).reshape(N, -1))


class AttentionPool(nn.Module):
    """Learned weighted average of all spots -> one slide vector."""

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):
        return (self.score(x).softmax(dim=0) * x).sum(dim=0)


class MINTBlock(nn.Module):
    def __init__(self, dim, n_heads, num_rbf, dropout, use_distance_bias=True, use_slide=True):
        super().__init__()
        self.use_distance_bias, self.use_slide = use_distance_bias, use_slide
        self.ln1 = nn.LayerNorm(dim)
        self.local_attn = NeighborAttention(dim, n_heads, num_rbf, dropout)
        if use_slide:
            self.pool = AttentionPool(dim)
            self.slide_proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * dim, dim))

    def forward(self, x, nbr_idx, rbf):
        h = self.ln1(x)
        x = x + self.local_attn(h, nbr_idx, rbf, self.use_distance_bias)
        if self.use_slide:
            x = x + self.slide_proj(self.pool(h)).unsqueeze(0)
        return x + self.ffn(self.ln2(x))


# ------------------------------------------------------------------ model
class MINT(nn.Module):
    def __init__(self, feat_dim=1536, n_genes=50, dim=256, n_layers=4, n_heads=4, k=6, k_sim=8,
                 num_rbf=16, dropout=0.1, use_distance_bias=True, use_slide=True,
                 neighborhood="mint"):
        super().__init__()
        if neighborhood not in NEIGHBORHOODS:
            raise ValueError(f"neighborhood must be one of {NEIGHBORHOODS}, got {neighborhood!r}")
        self.k, self.k_sim, self.neighborhood = k, k_sim, neighborhood
        self.in_proj = nn.Linear(feat_dim, dim)
        self.rbf = RBF(num_rbf)
        self.niche_rbf = RBF(num_rbf)
        self.blocks = nn.ModuleList([
            MINTBlock(dim, n_heads, num_rbf, dropout, use_distance_bias, use_slide)
            for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_genes))
        self._salt = int(torch.initial_seed()) & 0x7FFFFFFFFFFFFF
        self._random_graphs = {}

    def build_graph(self, feats, coords):
        """Return (idx [N,k], rbf-encoded distances [N,k,R]) for the chosen neighborhood."""
        if self.neighborhood == "random":
            key = _coords_digest(coords)
            if key not in self._random_graphs:
                self._random_graphs[key] = random_graph(coords, self.k_sim, self._salt)
            idx, dist = self._random_graphs[key]
            return idx, self.niche_rbf(dist)
        if self.neighborhood == "spatial":
            # Raw pixel distances, as in the paper's runs. They are large enough that the RBFs
            # evaluate to ~0, so this arm effectively attends without a distance bias.
            idx, dist = knn(coords, self.k)
            return idx, self.rbf(dist)
        z = feats
        if self.neighborhood == "mint":
            z = microenvironment_descriptor(feats, knn(coords, self.k)[0])
        idx, dist = knn(z, self.k_sim)
        return idx, self.niche_rbf(dist / dist.median().clamp_min(1e-6))

    def forward(self, feats, coords):
        idx, rbf = self.build_graph(feats, coords)
        x = self.in_proj(feats)
        for block in self.blocks:
            x = block(x, idx, rbf)
        return self.head(x)


def mint_loss(pred, target, corr_weight=1.0, eps=1e-6):
    """MSE + corr_weight * (1 - mean gene-wise Pearson) over the spots of one slide."""
    mse = F.mse_loss(pred, target)
    pd = pred - pred.mean(0, keepdim=True)
    td = target - target.mean(0, keepdim=True)
    corr = (pd * td).sum(0) / (pd.norm(dim=0) * td.norm(dim=0) + eps)
    valid = td.norm(dim=0) > eps
    corr_loss = 1.0 - corr[valid].mean() if valid.any() else pred.new_tensor(0.0)
    return mse + corr_weight * corr_loss
