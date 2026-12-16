"""Deep neural network models for district-level crop yield prediction.

Run from the project root (or ``src``) with, for example::

    python src/train_DNN.py                       # all models, 4 temporal folds
    python src/train_DNN.py --models mlp,gat_gru  # a subset
    python src/train_DNN.py --quick               # fewer epochs, for a smoke test
    python src/train_DNN.py --models gat_gru --save-final

Every model is evaluated with the same four expanding-window temporal folds as
``train.perform_4fold_temporal_eval`` (train 2017..Y-1, validate on Y for
Y = 2021..2024), so the averages are directly comparable with
``data/model/temporal_eval_4fold.csv``.

Inputs
------
* Categorical: crop_species, crop_type, district, state -> learned embeddings
  (indices fitted on each fold's training years; unseen values map to 0).
* Static numeric: climate summaries, soil, EcoCrop requirements, engineered
  differences from ``feature.load_yield_data_features`` -> median imputation,
  missing-value indicators, standardisation (all fitted per fold).
* Temporal: total rainfall for each month (columns ``1``..``12``) -> log1p and
  standardisation, fed as a 12-step sequence with month sin/cos channels.
* Spatial: district adjacency from ``data/raw/malaysia.district.geojson``
  (districts sharing a border; island districts linked to nearest centroids),
  used by the graph-attention models.

* History (``--no-history`` to disable): past-yield features built per fold by
  ``add_history_features`` -- leave-one-year-out crop / crop x state /
  crop x district mean yields and the previous season's district-crop yield.

Target: yield in tonnes per hectare, standardised for training (``--target
log`` trains on log1p(yield) instead), clipped at 0 for scoring.

Early stopping: inside each fold the last training year is held out to pick the
number of epochs; the model is then refitted on all training years for that
many epochs before predicting the validation year.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feature import load_yield_data_features
from train import (
    MODEL_DATA_DIR,
    PROJECT_ROOT,
    create_models,
    mean_normalized_rmse,
    predict_crop_mean_baseline,
)

YIELD_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "yield_with_climate_cleaned.csv"
GEOJSON_PATH = PROJECT_ROOT / "data" / "raw" / "malaysia.district.geojson"
RESULTS_PATH = MODEL_DATA_DIR / "temporal_eval_4fold_dnn.csv"
OOF_PATH = MODEL_DATA_DIR / "temporal_oof_predictions_dnn.csv"

TEMPORAL_FOLDS = (
    (range(2017, 2021), 2021),
    (range(2017, 2022), 2022),
    (range(2017, 2023), 2023),
    (range(2017, 2024), 2024),
)
CATEGORICAL_FEATURES = ["crop_species", "crop_type", "district", "state"]
MONTH_COLUMNS = [str(month) for month in range(1, 13)]
NUMERIC_FEATURES = [
    # annual climate summaries
    "avg_temp_max", "avg_temp_min", "temperature_range", "rainfall_mean",
    "et0_fao_evapotranspiration", "shortwave_radiation_sum", "rain_days",
    "heavy_rain_days", "xtrm_rain_days",
    # soil
    "pH", "soc", "cec", "nitrogen", "clay",
    # crop requirements (EcoCrop) and engineered crop-environment gaps
    "TOPMN", "TOPMX", "TMIN", "TMAX", "ROPMN", "ROPMX", "PHOPMN", "PHOPMX",
    "ph_diff", "diff_from_maxtmp", "diff_from_mintmp",
    # location
    "latitude", "longitude",
]
ALL_MODELS = ["mlp", "cnn", "gru", "lstm", "gat", "gat_gru", 
              #"ft_transformer", "node", "tabnet" #take longer time to run
              ]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_dnn_data(path: Path = YIELD_DATA_PATH) -> pd.DataFrame:
    """Load yield records with engineered features and the yield target."""
    features, target = load_yield_data_features(str(path))
    data = features.assign(**{"yield": target})
    missing = (
        set(CATEGORICAL_FEATURES + NUMERIC_FEATURES + MONTH_COLUMNS + ["year"])
        - set(data.columns)
    )
    if missing:
        raise ValueError(f"Yield data is missing columns: {sorted(missing)}")
    for column in NUMERIC_FEATURES + MONTH_COLUMNS + ["year", "yield"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=CATEGORICAL_FEATURES + ["year", "yield"])
    data["year"] = data["year"].astype(int)
    return data.reset_index(drop=True)


@dataclass
class DistrictGraph:
    names: list[str]
    adjacency: np.ndarray  # (V, V) bool, symmetric, with self loops
    centroids: np.ndarray  # (V, 2) lon, lat
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index = {name: i for i, name in enumerate(self.names)}

    def node_ids(self, districts: pd.Series) -> np.ndarray:
        unknown = sorted(set(districts) - set(self.index))
        if unknown:
            raise ValueError(f"Districts missing from the GeoJSON: {unknown}")
        return districts.map(self.index).to_numpy(dtype=np.int64)


def _polygon_vertices(geometry: dict) -> list[tuple[float, float]]:
    coords = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        coords = [coords]
    return [tuple(point[:2]) for polygon in coords for ring in polygon for point in ring]


def build_district_graph(
    path: Path = GEOJSON_PATH, precision: int = 4, k_isolated: int = 2
) -> DistrictGraph:
    """Districts are adjacent when their boundaries share at least two vertices.

    Districts with no land neighbour (islands such as Langkawi or Labuan) are
    linked to their ``k_isolated`` nearest districts by centroid distance.
    """
    with open(path, encoding="utf-8") as handle:
        geo = json.load(handle)
    names: list[str] = []
    vertex_sets: list[set[tuple[float, float]]] = []
    centroids: list[np.ndarray] = []
    for feature in geo["features"]:
        vertices = _polygon_vertices(feature["geometry"])
        names.append(feature["properties"]["name"])
        vertex_sets.append({(round(x, precision), round(y, precision)) for x, y in vertices})
        centroids.append(np.asarray(vertices, dtype=float).mean(axis=0))
    if len(set(names)) != len(names):
        raise ValueError("District names in the GeoJSON are not unique")

    owners: dict[tuple[float, float], list[int]] = {}
    for node, vertices in enumerate(vertex_sets):
        for vertex in vertices:
            owners.setdefault(vertex, []).append(node)
    shared = np.zeros((len(names), len(names)), dtype=np.int32)
    for nodes in owners.values():
        for i in nodes:
            for j in nodes:
                if i != j:
                    shared[i, j] += 1
    adjacency = shared >= 2

    centroid_array = np.vstack(centroids)
    for node in np.where(~adjacency.any(axis=1))[0]:
        distances = np.linalg.norm(centroid_array - centroid_array[node], axis=1)
        distances[node] = np.inf
        for neighbour in np.argsort(distances)[:k_isolated]:
            adjacency[node, neighbour] = adjacency[neighbour, node] = True
    np.fill_diagonal(adjacency, True)
    return DistrictGraph(names, adjacency, centroid_array)


HISTORY_KEYS = {
    "hist_crop": ["crop_species"],
    "hist_crop_state": ["crop_species", "state"],
    "hist_crop_district": ["crop_species", "district"],
}
HISTORY_FEATURES = list(HISTORY_KEYS) + ["hist_crop_district_n", "lag1_yield", "lag1_vs_hist"]


def add_history_features(
    train: pd.DataFrame, target: pd.DataFrame, smoothing: float = 3.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add past-yield features using only ``train`` rows, without target leakage.

    * ``hist_*``: mean yield of the crop / crop×state / crop×district group,
      shrunk towards the coarser group's mean. For ``train`` rows it is a
      leave-one-year-out mean (the row's own year is excluded), so the model
      never sees an encoding that contains its own target; for ``target``
      rows it uses all training years.
    * ``lag1_yield``: the same district-crop's yield in the previous year, if
      that year is in ``train`` (for the validation year this is the last
      training season, which is known at forecast time).
    """
    train, target = train.copy(), target.copy()
    years = train.groupby("year")["yield"].agg(["sum", "count"])
    prior_train = (years["sum"].sum() - train["year"].map(years["sum"])) / (
        years["count"].sum() - train["year"].map(years["count"])
    )
    prior_target = pd.Series(train["yield"].mean(), index=target.index)

    for name, keys in HISTORY_KEYS.items():
        by_year = train.groupby(keys + ["year"])["yield"].agg(["sum", "count"])
        total = by_year.groupby(level=keys).sum()
        # train rows: leave the row's own year out
        row_year = pd.MultiIndex.from_frame(train[keys + ["year"]])
        row_key = pd.MultiIndex.from_frame(train[keys]) if len(keys) > 1 else pd.Index(train[keys[0]])
        own = by_year.reindex(row_year).to_numpy()
        tot = total.reindex(row_key).to_numpy()
        loo_sum, loo_count = tot[:, 0] - own[:, 0], tot[:, 1] - own[:, 1]
        train[name] = (loo_sum + smoothing * prior_train.to_numpy()) / (loo_count + smoothing)
        # target rows: all training years
        target_key = pd.MultiIndex.from_frame(target[keys]) if len(keys) > 1 else pd.Index(target[keys[0]])
        tgt = total.reindex(target_key).fillna(0).to_numpy()
        target[name] = (tgt[:, 0] + smoothing * prior_target.to_numpy()) / (tgt[:, 1] + smoothing)
        if name == "hist_crop_district":
            train[f"{name}_n"] = loo_count
            target[f"{name}_n"] = tgt[:, 1]
        # the next, finer group shrinks towards this one
        prior_train, prior_target = train[name], target[name]

    last = train.groupby(["crop_species", "district", "year"])["yield"].mean()
    for frame in (train, target):
        key = pd.MultiIndex.from_arrays(
            [frame["crop_species"], frame["district"], frame["year"] - 1]
        )
        frame["lag1_yield"] = last.reindex(key).to_numpy()
        frame["lag1_vs_hist"] = frame["lag1_yield"] - frame["hist_crop_district"]
    return train, target


class TabularPreprocessor:
    """Fold-local encoding and scaling for categorical, numeric and monthly inputs."""

    def __init__(self, graph: DistrictGraph, target: str = "raw",
                 numeric_features: list[str] | None = None) -> None:
        self.graph = graph
        self.target = target
        self.numeric_features = list(numeric_features or NUMERIC_FEATURES)

    def fit(self, data: pd.DataFrame) -> "TabularPreprocessor":
        self.category_maps = {
            column: {value: i + 1 for i, value in enumerate(sorted(data[column].astype(str).unique()))}
            for column in CATEGORICAL_FEATURES
        }
        numeric = data[self.numeric_features]
        self.medians = numeric.median()
        self.indicator_columns = [c for c in self.numeric_features if numeric[c].isna().any()]
        filled = self._numeric_matrix(data, scale=False)
        self.numeric_mean = filled.mean(axis=0)
        self.numeric_std = np.where(filled.std(axis=0) > 1e-8, filled.std(axis=0), 1.0)
        rain = np.log1p(data[MONTH_COLUMNS].clip(lower=0).to_numpy(dtype=float))
        self.rain_mean, self.rain_std = np.nanmean(rain), np.nanstd(rain) or 1.0
        target = self._forward_target(data["yield"].to_numpy(dtype=float))
        self.target_mean, self.target_std = target.mean(), target.std() or 1.0
        return self

    # numeric ---------------------------------------------------------------- #
    def _numeric_matrix(self, data: pd.DataFrame, scale: bool = True) -> np.ndarray:
        numeric = data[self.numeric_features]
        indicators = numeric[self.indicator_columns].isna().to_numpy(dtype=float)
        values = numeric.fillna(self.medians).to_numpy(dtype=float)
        matrix = np.hstack([values, indicators])
        if scale:
            matrix = (matrix - self.numeric_mean) / self.numeric_std
        return matrix

    @property
    def numeric_dim(self) -> int:
        return len(self.numeric_features) + len(self.indicator_columns)

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.category_maps[c]) + 1 for c in CATEGORICAL_FEATURES]

    # target ----------------------------------------------------------------- #
    def _forward_target(self, y: np.ndarray) -> np.ndarray:
        return np.log1p(np.clip(y, 0, None)) if self.target == "log" else y

    def encode_target(self, y: np.ndarray) -> np.ndarray:
        return (self._forward_target(y) - self.target_mean) / self.target_std

    def decode_target(self, z: np.ndarray) -> np.ndarray:
        values = z * self.target_std + self.target_mean
        values = np.expm1(values) if self.target == "log" else values
        return np.clip(values, 0, None)

    # all inputs -------------------------------------------------------------- #
    def transform(self, data: pd.DataFrame) -> dict[str, np.ndarray]:
        categorical = np.stack(
            [
                data[column].astype(str).map(self.category_maps[column]).fillna(0).to_numpy(dtype=np.int64)
                for column in CATEGORICAL_FEATURES
            ],
            axis=1,
        )
        rain = np.log1p(data[MONTH_COLUMNS].clip(lower=0).to_numpy(dtype=float))
        rain = np.nan_to_num((rain - self.rain_mean) / self.rain_std)
        return {
            "cat": categorical,
            "num": self._numeric_matrix(data).astype(np.float32),
            "rain": rain.astype(np.float32),
            "node": self.graph.node_ids(data["district"]),
        }


# --------------------------------------------------------------------------- #
# Model building blocks
# --------------------------------------------------------------------------- #
def embedding_dim(cardinality: int) -> int:
    return int(min(32, max(4, round(1.6 * cardinality ** 0.56))))


class CategoricalEmbeddings(nn.Module):
    def __init__(self, cardinalities: list[int], skip: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.columns = [i for i in range(len(cardinalities)) if i not in skip]
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinalities[i], embedding_dim(cardinalities[i])) for i in self.columns
        )
        self.out_dim = sum(e.embedding_dim for e in self.embeddings)

    def forward(self, cat: torch.Tensor) -> torch.Tensor:
        return torch.cat([emb(cat[:, i]) for i, emb in zip(self.columns, self.embeddings)], dim=1)


def mlp_block(in_dim: int, hidden: list[int], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in hidden:
        layers += [nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout)]
        in_dim = width
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


def month_channels(rain: torch.Tensor) -> torch.Tensor:
    """(N, 12) rainfall -> (N, 12, 3) with sin/cos month position channels."""
    months = torch.arange(12, device=rain.device, dtype=rain.dtype)
    angle = 2 * math.pi * months / 12
    position = torch.stack([torch.sin(angle), torch.cos(angle)], dim=1).expand(rain.shape[0], 12, 2)
    return torch.cat([rain.unsqueeze(-1), position], dim=-1)


class RainCNN(nn.Module):
    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, channels, kernel_size=3, padding=1), nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1), nn.SiLU(),
        )
        self.out_dim = 2 * channels

    def forward(self, rain: torch.Tensor) -> torch.Tensor:
        hidden = self.net(month_channels(rain).transpose(1, 2))
        return torch.cat([hidden.mean(dim=2), hidden.amax(dim=2)], dim=1)


class RainRNN(nn.Module):
    def __init__(self, kind: str, hidden: int = 32) -> None:
        super().__init__()
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(3, hidden, batch_first=True, bidirectional=True)
        self.out_dim = 2 * hidden

    def forward(self, rain: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(month_channels(rain))
        return output.mean(dim=1)


class GATLayer(nn.Module):
    """Dense multi-head graph attention (Velickovic et al., 2018)."""

    def __init__(self, in_dim: int, out_dim: int, heads: int, dropout: float, concat: bool = True) -> None:
        super().__init__()
        self.heads, self.out_dim, self.concat = heads, out_dim, concat
        self.linear = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(heads, out_dim))
        self.attn_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        nodes = x.shape[0]
        h = self.linear(x).view(nodes, self.heads, self.out_dim)
        scores = (h * self.attn_dst).sum(-1).unsqueeze(1) + (h * self.attn_src).sum(-1).unsqueeze(0)
        scores = F.leaky_relu(scores, 0.2).masked_fill(~adjacency.unsqueeze(-1), float("-inf"))
        attention = self.dropout(torch.softmax(scores, dim=1))  # (dst, src, heads)
        out = torch.einsum("ijh,jhd->ihd", attention, h)
        return out.reshape(nodes, -1) if self.concat else out.mean(dim=1)


class DistrictGAT(nn.Module):
    """Encodes every district from its learned embedding, location and neighbours."""

    def __init__(self, graph: DistrictGraph, dim: int = 32, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        centroids = torch.tensor(graph.centroids, dtype=torch.float32)
        centroids = (centroids - centroids.mean(0)) / centroids.std(0)
        self.register_buffer("adjacency", torch.tensor(graph.adjacency))
        self.register_buffer("centroids", centroids)
        self.node_embedding = nn.Embedding(len(graph.names), dim)
        self.gat1 = GATLayer(dim + 2, dim, heads, dropout, concat=True)
        self.gat2 = GATLayer(dim * heads, dim, heads, dropout, concat=False)
        self.out_dim = dim

    def forward(self, node: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.node_embedding.weight, self.centroids], dim=1)
        x = F.elu(self.gat1(x, self.adjacency))
        x = self.gat2(x, self.adjacency)
        return x[node]


class HybridNet(nn.Module):
    """MLP head over embeddings + numeric inputs, with optional rainfall and graph encoders.

    rain_encoder: "flat" (12 monthly values as features), "cnn", "gru" or "lstm".
    use_gat: replace the plain district embedding with a GAT district encoding.
    """

    def __init__(
        self, prep: TabularPreprocessor, rain_encoder: str = "flat", use_gat: bool = False,
        hidden: tuple[int, ...] = (256, 128, 64), dropout: float = 0.15,
    ) -> None:
        super().__init__()
        district_column = CATEGORICAL_FEATURES.index("district")
        self.embeddings = CategoricalEmbeddings(
            prep.cardinalities, skip=(district_column,) if use_gat else ()
        )
        self.gat = DistrictGAT(prep.graph) if use_gat else None
        if rain_encoder == "flat":
            self.rain = None
            rain_dim = len(MONTH_COLUMNS)
        elif rain_encoder == "cnn":
            self.rain = RainCNN()
            rain_dim = self.rain.out_dim
        else:
            self.rain = RainRNN(rain_encoder)
            rain_dim = self.rain.out_dim
        in_dim = self.embeddings.out_dim + prep.numeric_dim + rain_dim
        in_dim += self.gat.out_dim if self.gat is not None else 0
        self.head = mlp_block(in_dim, list(hidden), dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = [self.embeddings(batch["cat"]), batch["num"]]
        parts.append(batch["rain"] if self.rain is None else self.rain(batch["rain"]))
        if self.gat is not None:
            parts.append(self.gat(batch["node"]))
        return self.head(torch.cat(parts, dim=1)).squeeze(1)


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer (Gorishniy et al., 2021)."""

    # Kept small: attention over ~46 feature tokens is ~30 s/epoch on CPU even at this size.
    def __init__(self, prep: TabularPreprocessor, dim: int = 32, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1) -> None:
        super().__init__()
        n_numeric = prep.numeric_dim + len(MONTH_COLUMNS)
        self.numeric_weight = nn.Parameter(torch.randn(n_numeric, dim) * 0.02)
        self.numeric_bias = nn.Parameter(torch.zeros(n_numeric, dim))
        self.category_embeddings = nn.ModuleList(nn.Embedding(c, dim) for c in prep.cardinalities)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=2 * dim, dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        numeric = torch.cat([batch["num"], batch["rain"]], dim=1)
        numeric_tokens = numeric.unsqueeze(-1) * self.numeric_weight + self.numeric_bias
        category_tokens = torch.stack(
            [emb(batch["cat"][:, i]) for i, emb in enumerate(self.category_embeddings)], dim=1
        )
        tokens = torch.cat([self.cls.expand(numeric.shape[0], -1, -1), category_tokens, numeric_tokens], 1)
        return self.head(self.encoder(tokens)[:, 0]).squeeze(1)


class ObliviousTrees(nn.Module):
    """Soft oblivious decision trees, the building block of NODE (Popov et al., 2019).

    Uses softmax feature selection and sigmoid splits in place of entmax.
    """

    def __init__(self, in_dim: int, n_trees: int = 128, depth: int = 6) -> None:
        super().__init__()
        self.depth = depth
        self.feature_logits = nn.Parameter(torch.randn(in_dim, n_trees, depth) * 0.1)
        self.thresholds = nn.Parameter(torch.randn(n_trees, depth) * 0.5)
        self.log_temperature = nn.Parameter(torch.zeros(n_trees, depth))
        self.leaf_values = nn.Parameter(torch.randn(n_trees, 2 ** depth) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        selection = torch.softmax(self.feature_logits, dim=0)
        values = torch.einsum("ni,itd->ntd", x, selection)
        right = torch.sigmoid((values - self.thresholds) * torch.exp(-self.log_temperature))
        leaves = torch.ones(x.shape[0], right.shape[1], 1, device=x.device)
        for level in range(self.depth):
            split = torch.stack([1 - right[:, :, level], right[:, :, level]], dim=-1)
            leaves = (leaves.unsqueeze(-1) * split.unsqueeze(2)).flatten(2)
        return (leaves * self.leaf_values).sum(-1)  # (N, trees)


class NODE(nn.Module):
    def __init__(self, prep: TabularPreprocessor, n_trees: int = 64, depth: int = 5, n_layers: int = 2) -> None:
        super().__init__()
        self.embeddings = CategoricalEmbeddings(prep.cardinalities)
        in_dim = self.embeddings.out_dim + prep.numeric_dim + len(MONTH_COLUMNS)
        self.input_norm = nn.LayerNorm(in_dim)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):  # densely connected, as in NODE
            self.layers.append(ObliviousTrees(in_dim, n_trees, depth))
            in_dim += n_trees
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.input_norm(torch.cat([self.embeddings(batch["cat"]), batch["num"], batch["rain"]], 1))
        outputs = []
        for layer in self.layers:
            out = layer(x)
            outputs.append(out)
            x = torch.cat([x, out], dim=1)
        return torch.cat(outputs, dim=1).mean(dim=1) + self.bias


MODEL_BUILDERS = {
    "mlp": lambda prep: HybridNet(prep, rain_encoder="flat"),
    "cnn": lambda prep: HybridNet(prep, rain_encoder="cnn"),
    "gru": lambda prep: HybridNet(prep, rain_encoder="gru"),
    "lstm": lambda prep: HybridNet(prep, rain_encoder="lstm"),
    "gat": lambda prep: HybridNet(prep, rain_encoder="flat", use_gat=True),
    "gat_gru": lambda prep: HybridNet(prep, rain_encoder="gru", use_gat=True),
    "ft_transformer": lambda prep: FTTransformer(prep),
    "node": lambda prep: NODE(prep),
}
LEARNING_RATES = {"ft_transformer": 5e-4, "node": 3e-3}
# Per-model cap on training epochs, for models that are slow on CPU.
EPOCH_CAPS = {"ft_transformer": 40}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    max_epochs: int = 120
    patience: int = 15
    batch_size: int = 512
    weight_decay: float = 1e-4
    seeds: int = 1
    target: str = "raw"
    history: bool = True


def to_tensors(arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(np.array(value, copy=True)) for key, value in arrays.items()}


def predict_torch(model: nn.Module, inputs: dict[str, torch.Tensor], batch_size: int = 4096) -> np.ndarray:
    model.eval()
    n = next(iter(inputs.values())).shape[0]
    with torch.no_grad():
        chunks = [
            model({k: v[start:start + batch_size] for k, v in inputs.items()})
            for start in range(0, n, batch_size)
        ]
    return torch.cat(chunks).numpy()


def train_torch(
    name: str, prep: TabularPreprocessor, train: pd.DataFrame, cfg: TrainConfig, seed: int,
    epochs: int | None = None, validation: pd.DataFrame | None = None,
) -> tuple[nn.Module, int]:
    """Train for ``epochs``, or early-stop on ``validation`` and return the best epoch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODEL_BUILDERS[name](prep)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATES.get(name, 1e-3), weight_decay=cfg.weight_decay
    )
    inputs = to_tensors(prep.transform(train))
    target = torch.from_numpy(prep.encode_target(train["yield"].to_numpy(dtype=float)).astype(np.float32))
    if validation is not None:
        val_inputs = to_tensors(prep.transform(validation))
        val_target = prep.encode_target(validation["yield"].to_numpy(dtype=float))

    n = target.shape[0]
    total_epochs = epochs if epochs is not None else min(cfg.max_epochs, EPOCH_CAPS.get(name, cfg.max_epochs))
    best_loss, best_epoch, best_state, stale = np.inf, total_epochs, None, 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(1, total_epochs + 1):
        model.train()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, cfg.batch_size):
            index = order[start:start + cfg.batch_size]
            if len(index) < 2:
                continue
            loss = F.mse_loss(model({k: v[index] for k, v in inputs.items()}), target[index])
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
        if validation is None:
            continue
        val_loss = float(np.mean((predict_torch(model, val_inputs) - val_target) ** 2))
        if val_loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch


def tabnet_arrays(prep: TabularPreprocessor, data: pd.DataFrame) -> np.ndarray:
    arrays = prep.transform(data)
    return np.hstack([arrays["cat"].astype(np.float32), arrays["num"], arrays["rain"]])


def fit_predict_tabnet(
    prep_inner: TabularPreprocessor, prep_full: TabularPreprocessor, inner: pd.DataFrame,
    holdout: pd.DataFrame, train: pd.DataFrame, validation: pd.DataFrame, cfg: TrainConfig, seed: int,
) -> tuple[np.ndarray, int]:
    from pytorch_tabnet.tab_model import TabNetRegressor

    def make() -> TabNetRegressor:
        return TabNetRegressor(
            n_d=16, n_a=16, n_steps=4, gamma=1.5, seed=seed, verbose=0,
            cat_idxs=list(range(len(CATEGORICAL_FEATURES))),
            cat_dims=prep_full.cardinalities, cat_emb_dim=[embedding_dim(c) for c in prep_full.cardinalities],
            optimizer_params={"lr": 2e-2, "weight_decay": cfg.weight_decay},
        )

    def target(prep: TabularPreprocessor, frame: pd.DataFrame) -> np.ndarray:
        return prep.encode_target(frame["yield"].to_numpy(dtype=float)).reshape(-1, 1)

    # Category indices differ between the inner and full preprocessors, so the
    # inner run uses the full fold's cardinalities (an upper bound) for safety.
    model = make()
    model.fit(
        tabnet_arrays(prep_inner, inner), target(prep_inner, inner),
        eval_set=[(tabnet_arrays(prep_inner, holdout), target(prep_inner, holdout))],
        max_epochs=cfg.max_epochs, patience=cfg.patience, batch_size=1024, virtual_batch_size=256,
    )
    best_epoch = max(1, int(model.best_epoch) + 1)
    model = make()
    model.fit(
        tabnet_arrays(prep_full, train), target(prep_full, train),
        max_epochs=best_epoch, patience=0, batch_size=1024, virtual_batch_size=256,
    )
    z = model.predict(tabnet_arrays(prep_full, validation)).ravel()
    return prep_full.decode_target(z), best_epoch


def fit_predict_fold(
    name: str, graph: DistrictGraph, train: pd.DataFrame, validation: pd.DataFrame, cfg: TrainConfig,
) -> tuple[np.ndarray, list[int]]:
    """Pick epochs on the last training year, refit on all training years, predict validation."""
    last_year = train["year"].max()
    inner, holdout = train[train["year"] < last_year], train[train["year"] == last_year]
    numeric = NUMERIC_FEATURES
    if cfg.history:
        inner, holdout = add_history_features(inner, holdout)
        train, validation = add_history_features(train, validation)
        numeric = NUMERIC_FEATURES + HISTORY_FEATURES
    prep_inner = TabularPreprocessor(graph, cfg.target, numeric).fit(inner)
    prep_full = TabularPreprocessor(graph, cfg.target, numeric).fit(train)

    predictions, epochs = [], []
    for seed in range(cfg.seeds):
        if name == "tabnet":
            predicted, best_epoch = fit_predict_tabnet(
                prep_inner, prep_full, inner, holdout, train, validation, cfg, seed
            )
        else:
            _, best_epoch = train_torch(name, prep_inner, inner, cfg, seed, validation=holdout)
            model, _ = train_torch(name, prep_full, train, cfg, seed, epochs=best_epoch)
            predicted = prep_full.decode_target(predict_torch(model, to_tensors(prep_full.transform(validation))))
        predictions.append(predicted)
        epochs.append(best_epoch)
    return np.mean(predictions, axis=0), epochs


def fit_predict_extra_trees(train: pd.DataFrame, validation: pd.DataFrame, history: bool = False) -> np.ndarray:
    """Reference: the project's Extra Trees pipeline on the same tabular inputs."""
    numeric = NUMERIC_FEATURES + MONTH_COLUMNS
    if history:
        train, validation = add_history_features(train, validation)
        numeric = numeric + HISTORY_FEATURES
    features = CATEGORICAL_FEATURES + numeric
    model = clone(create_models([], numeric, CATEGORICAL_FEATURES)["Extra Trees Regressor"])
    model.fit(train[features], train["yield"])
    return np.maximum(model.predict(validation[features]), 0)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def score(actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    mae, baseline_mae = mean_absolute_error(actual, predicted), mean_absolute_error(actual, baseline)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    baseline_rmse = mean_squared_error(actual, baseline) ** 0.5
    return {
        "MAE": mae, "RMSE": rmse, "NRMSE": mean_normalized_rmse(actual, predicted),
        "R2": r2_score(actual, predicted),
        "Baseline_MAE": baseline_mae, "Baseline_RMSE": baseline_rmse,
        "Baseline_NRMSE": mean_normalized_rmse(actual, baseline),
        "Baseline_R2": r2_score(actual, baseline),
        "MAE_improvement_pct": 100 * (baseline_mae - mae) / baseline_mae,
        "RMSE_improvement_pct": 100 * (baseline_rmse - rmse) / baseline_rmse,
    }


def average_rows(fold_rows: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [c for c in fold_rows.columns if c not in {"Model", "Fold", "Training years", "Validation year", "Epochs"}]
    averages = []
    for model_name, rows in fold_rows.groupby("Model", sort=False):
        row = {"Model": model_name, "Fold": "Average across 4 folds",
               "Training years": "2017-2024 expanding window", "Validation year": "2021-2024"}
        row |= rows[metric_columns].mean().to_dict()
        row["R2_std"] = rows["R2"].std()
        averages.append(row)
    return pd.DataFrame(averages)


def run_temporal_evaluation(models: list[str], cfg: TrainConfig, include_reference: bool = True) -> pd.DataFrame:
    data = load_dnn_data()
    graph = build_district_graph()
    degrees = graph.adjacency.sum(1) - 1
    print(f"District graph: {len(graph.names)} nodes, {int(degrees.sum() // 2)} edges, "
          f"median degree {np.median(degrees):.0f}")

    fold_rows, oof = [], []
    for fold, (training_years, validation_year) in enumerate(TEMPORAL_FOLDS, start=1):
        train = data[data["year"].isin(training_years)]
        validation = data[data["year"] == validation_year]
        actual = validation["yield"].to_numpy(dtype=float)
        baseline = predict_crop_mean_baseline(
            train[CATEGORICAL_FEATURES], train["yield"], validation[CATEGORICAL_FEATURES]
        )
        fold_predictions = validation[["state", "district", "crop_species", "year", "yield"]].copy()
        fold_predictions["baseline_pred"] = baseline
        fold_predictions["Fold"] = fold

        references = []
        if include_reference:
            references = ["extra_trees"] + (["extra_trees_history"] if cfg.history else [])
        for name in references + models:
            start = time.perf_counter()
            if name.startswith("extra_trees"):
                predicted = fit_predict_extra_trees(train, validation, history=name == "extra_trees_history")
                epochs = []
            else:
                predicted, epochs = fit_predict_fold(name, graph, train, validation, cfg)
            fold_predictions[name] = predicted
            metrics = score(actual, predicted, baseline)
            fold_rows.append({
                "Model": name, "Fold": fold,
                "Training years": f"{min(training_years)}-{max(training_years)}",
                "Validation year": validation_year, "Epochs": ",".join(map(str, epochs)), **metrics,
            })
            print(f"Fold {fold} ({validation_year}) {name:<15} R²={metrics['R2']:.4f} "
                  f"MAE={metrics['MAE']:.3f} RMSE={metrics['RMSE']:.3f} "
                  f"epochs={epochs or '-'} [{time.perf_counter() - start:.0f}s]", flush=True)

        # Simple equal-weight ensembles (no weights tuned on validation data).
        dnn_names = [m for m in models if m in fold_predictions]
        ensembles = {}
        if len(dnn_names) > 1:
            ensembles["ensemble_dnn"] = fold_predictions[dnn_names].mean(axis=1)
        if include_reference and dnn_names:
            ensembles["ensemble_dnn_extra_trees"] = (
                fold_predictions[dnn_names].mean(axis=1) + fold_predictions[references[-1]]
            ) / 2
        for name, predicted in ensembles.items():
            fold_predictions[name] = predicted
            metrics = score(actual, predicted.to_numpy(), baseline)
            fold_rows.append({"Model": name, "Fold": fold,
                              "Training years": f"{min(training_years)}-{max(training_years)}",
                              "Validation year": validation_year, "Epochs": "", **metrics})
            print(f"Fold {fold} ({validation_year}) {name:<15} R²={metrics['R2']:.4f}")
        oof.append(fold_predictions)

    folds = pd.DataFrame(fold_rows)
    averages = average_rows(folds)
    results = pd.concat([folds, averages], ignore_index=True)
    MODEL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    pd.concat(oof, ignore_index=True).to_csv(OOF_PATH, index=False)

    print("\nAverage across 4 temporal folds (sorted by R²):")
    print(averages.sort_values("R2", ascending=False)[
        ["Model", "R2", "R2_std", "MAE", "RMSE", "NRMSE", "Baseline_R2", "MAE_improvement_pct"]
    ].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved fold results to {RESULTS_PATH}\nSaved out-of-fold predictions to {OOF_PATH}")
    return results


def save_final_model(name: str, cfg: TrainConfig, results: pd.DataFrame | None) -> Path:
    """Fit ``name`` on every year (2017-2024) and save weights and preprocessing."""
    if name == "tabnet":
        raise ValueError("--save-final supports the PyTorch models, not TabNet")
    data = load_dnn_data()
    graph = build_district_graph()
    epochs = None
    if results is not None:
        rows = results[(results["Model"] == name) & results["Fold"].apply(lambda f: str(f).isdigit())]
        fold_epochs = [int(e) for value in rows["Epochs"] for e in str(value).split(",") if e]
        epochs = int(round(np.mean(fold_epochs))) if fold_epochs else None
    if epochs is None:  # pick epochs on 2024 when no evaluation results are available
        prep_inner = TabularPreprocessor(graph, cfg.target).fit(data[data["year"] < 2024])
        _, epochs = train_torch(name, prep_inner, data[data["year"] < 2024], cfg, 0,
                                validation=data[data["year"] == 2024])
    prep = TabularPreprocessor(graph, cfg.target).fit(data)
    model, _ = train_torch(name, prep, data, cfg, seed=0, epochs=epochs)
    path = MODEL_DATA_DIR / f"final_dnn_{name}.pt"
    torch.save({"model": name, "state_dict": model.state_dict(), "epochs": epochs}, path)
    joblib.dump(prep, MODEL_DATA_DIR / f"final_dnn_{name}_preprocessor.pkl")
    print(f"Saved final {name} model ({epochs} epochs) to {path}")
    return path


def load_final_model(name: str) -> tuple[nn.Module, TabularPreprocessor]:
    """Load a model saved by ``save_final_model`` for use in prediction code."""
    prep: TabularPreprocessor = joblib.load(MODEL_DATA_DIR / f"final_dnn_{name}_preprocessor.pkl")
    checkpoint = torch.load(MODEL_DATA_DIR / f"final_dnn_{name}.pt", weights_only=True)
    model = MODEL_BUILDERS[name](prep)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, prep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(ALL_MODELS),
                        help=f"comma-separated subset of: {', '.join(ALL_MODELS)}")
    parser.add_argument("--seeds", type=int, default=1, help="seeds averaged per model and fold")
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--target", choices=["log", "raw"], default="raw",
                        help="train on raw yield (default) or log1p(yield)")
    parser.add_argument("--no-history", action="store_true",
                        help="drop the leakage-free past-yield features")
    parser.add_argument("--quick", action="store_true", help="20 epochs max, patience 5")
    parser.add_argument("--no-reference", action="store_true", help="skip the Extra Trees reference")
    parser.add_argument("--save-final", action="store_true",
                        help="after evaluation, fit the best DNN on all years and save it")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = sorted(set(models) - set(ALL_MODELS))
    if unknown:
        parser.error(f"unknown models: {unknown}")
    torch.set_num_threads(args.threads)
    cfg = TrainConfig(max_epochs=20 if args.quick else args.max_epochs,
                      patience=5 if args.quick else args.patience,
                      seeds=args.seeds, target=args.target, history=not args.no_history)

    results = run_temporal_evaluation(models, cfg, include_reference=not args.no_reference)
    if args.save_final:
        averages = results[results["Fold"] == "Average across 4 folds"]
        candidates = averages[averages["Model"].isin([m for m in models if m != "tabnet"])]
        if candidates.empty:
            print("No PyTorch model to save")
            return
        best = candidates.sort_values("R2", ascending=False)["Model"].iloc[0]
        save_final_model(best, cfg, results)


if __name__ == "__main__":
    main()
