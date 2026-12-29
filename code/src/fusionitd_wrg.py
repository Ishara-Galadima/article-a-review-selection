"""Documented partial reconstruction of FusionITD's behavioural WR-GNN branch.

Two work/rest models: two edge-aware graph convolutions, temporal GRU and
edge-attribute autoencoding with the paper's relative-error Focal-MSE.
This module contains neither RAG semantics nor FusionITD adaptive fusion.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def focal_mse(predicted, target, gamma=2., eps=1e-8):
    error = (predicted-target).square()
    if error.numel() == 0:
        raise ValueError("Focal-MSE needs nonempty reconstruction targets")
    return ((error/(error.max()+eps)).pow(gamma)*error).mean()


@dataclass
class Graph:
    x: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    attributes: torch.Tensor
    weight: torch.Tensor
    active: torch.Tensor


def make_graph(source, destination, counts, mean, std, num_nodes, num_users, device="cpu"):
    source, destination = np.asarray(source, dtype=np.int64), np.asarray(destination, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (len(source), 5) or len(source) != len(destination):
        raise ValueError("Five aligned event-count attributes are required")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Raw counts must be finite and nonnegative")
    if len(source) and (source.min() < 0 or source.max() >= num_users or
                        destination.min() < num_users or destination.max() >= num_nodes):
        raise ValueError("Expected user-to-host graph edges")
    attrs = ((np.log1p(counts)-mean)/std).astype(np.float32)
    degree = np.zeros(num_nodes, np.float32)
    weighted_degree = np.zeros(num_nodes, np.float64)
    incident = np.zeros((num_nodes, 5), np.float32)
    raw_weight = counts.sum(1)
    for index in (source, destination):
        np.add.at(degree, index, 1.)
        np.add.at(weighted_degree, index, raw_weight)
        np.add.at(incident, index, attrs)
    incident /= np.maximum(degree[:, None], 1.)
    node_types = np.zeros((num_nodes, 2), np.float32)
    node_types[:num_users, 0] = 1.; node_types[num_users:, 1] = 1.
    x = np.column_stack([node_types, incident, np.log1p(degree)]).astype(np.float32)
    weight = (raw_weight/np.sqrt(np.maximum(weighted_degree[source]*weighted_degree[destination], 1.))).astype(np.float32)
    tensor = lambda a, dtype: torch.as_tensor(a, dtype=dtype, device=device)
    return Graph(tensor(x, torch.float32), tensor(source, torch.long),
                 tensor(destination, torch.long), tensor(attrs, torch.float32),
                 tensor(weight, torch.float32), tensor(degree > 0, torch.bool))


class EdgeAwareConvolution(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.self_map = nn.Linear(dim, dim)
        self.neighbour = nn.Linear(dim, dim, bias=False)
        self.edge = nn.Linear(5, dim, bias=False)

    def forward(self, h, graph):
        source = torch.cat([graph.source, graph.destination])
        destination = torch.cat([graph.destination, graph.source])
        attributes = torch.cat([graph.attributes, graph.attributes])
        weight = torch.cat([graph.weight, graph.weight])
        messages = (self.neighbour(h[source])+self.edge(attributes))*weight[:, None]
        aggregated = torch.zeros_like(h).index_add(0, destination, messages)
        return F.relu(self.self_map(h)+aggregated)


class WRGTemporalAE(nn.Module):
    def __init__(self, dim=32, dropout=.3):
        super().__init__()
        self.input = nn.Linear(8, dim)
        self.layers = nn.ModuleList([EdgeAwareConvolution(dim), EdgeAwareConvolution(dim)])
        self.gru = nn.GRUCell(dim, dim)
        self.decoder = nn.Sequential(nn.Linear(2*dim, dim), nn.ReLU(), nn.Linear(dim, 5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph, previous):
        h = F.relu(self.input(graph.x))
        for layer in self.layers:
            h = self.dropout(layer(h, graph))
        state = self.gru(h, previous)
        state = torch.where(graph.active[:, None], state, previous)
        prediction = self.decoder(torch.cat([state[graph.source], state[graph.destination]], 1))
        return prediction, state


class WRGReconstruction(nn.Module):
    def __init__(self, dim=32, dropout=.3):
        super().__init__()
        self.dim = dim
        self.periods = nn.ModuleList([WRGTemporalAE(dim, dropout), WRGTemporalAE(dim, dropout)])

    def initial_state(self, nodes, device):
        return [torch.zeros(nodes, self.dim, device=device) for _ in range(2)]
