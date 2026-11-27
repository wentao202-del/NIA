"""Channel-token hierarchy, matched contrastive learning, and cascades."""

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    channels: int = 17
    time_samples: int = 250
    feature_dims: tuple[int, ...] = (3200, 3200, 3200)
    token_dim: int = 252
    attention_dim: int = 468
    embedding_dim: int = 512
    attention_heads: int = 36
    head_grouping: str = "partitioned"
    tokenization: str = "channel"
    temporal_patch_size: int = 5
    pdhc_parameter_sharing: str = "separate"
    pdhc_sides: str = "both"
    pdhc_direction: str = "forward"
    pdhc_update: str = "cross_level"
    pdhc_steps: int = 2
    gate_init: float = -3.0
    temperature_init: float = 0.07
    temperature_min: float = 0.03
    temperature_max: float = 0.20
    temperature_prior_weight: float = 0.01

    def __post_init__(self):
        self.feature_dims = tuple(self.feature_dims)
        positive = [self.channels, self.time_samples, self.token_dim, self.attention_dim,
                    self.embedding_dim, self.attention_heads, self.pdhc_steps, *self.feature_dims]
        if not self.feature_dims or any(n <= 0 for n in positive):
            raise ValueError("Model dimensions, levels, and propagation steps must be positive")
        if self.attention_dim % self.attention_heads or self.attention_heads % self.levels:
            raise ValueError("Attention width must divide into heads and heads into levels")
        choices = {
            "head_grouping": {"partitioned", "shared"},
            "tokenization": {"channel", "temporal"},
            "pdhc_parameter_sharing": {"separate", "shared"},
            "pdhc_sides": {"both", "neural", "visual", "none"},
            "pdhc_direction": {"forward", "reverse", "middle_out", "middle_in"},
            "pdhc_update": {"cross_level", "within_level"},
        }
        for key, allowed in choices.items():
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key} must be one of {sorted(allowed)}")
        if self.tokenization == "temporal" and (
            self.temporal_patch_size <= 0 or self.time_samples % self.temporal_patch_size
        ):
            raise ValueError("Temporal patches must evenly partition the waveform")
        if self.pdhc_direction.startswith("middle") and self.levels != 3:
            raise ValueError("Middle-in/out controls require three levels")
        if self.pdhc_update == "within_level" and self.pdhc_direction != "forward":
            raise ValueError("The within-level control uses the forward update destinations")
        if not self.temperature_min < self.temperature_init < self.temperature_max:
            raise ValueError("Initial temperature must lie inside the allowed interval")

    @property
    def levels(self):
        return len(self.feature_dims)

    def to_dict(self):
        return asdict(self)


class GroupedAttention(nn.Module):
    def __init__(self, width, heads, levels, partitioned=True):
        super().__init__()
        self.heads, self.head_dim, self.levels = heads, width // heads, levels
        self.partitioned = partitioned
        self.qkv = nn.Linear(width, 3 * width)
        group_width = width // levels if partitioned else width
        count = levels if partitioned else 1
        self.output_projections = nn.ModuleList(nn.Linear(group_width, width) for _ in range(count))

    def forward(self, sequence, return_attention=False):
        batch, length, width = sequence.shape
        qkv = self.qkv(sequence).reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        logits = (query @ key.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        outputs, attention = [], []
        count = self.levels if self.partitioned else 1
        heads_per_group = self.heads // count
        for level in range(count):
            group = slice(level * heads_per_group, (level + 1) * heads_per_group)
            weights = logits[:, group].softmax(dim=-1)
            context = (weights @ value[:, group]).transpose(1, 2).reshape(batch, length, -1)
            outputs.append(self.output_projections[level](context))
            if return_attention:
                attention.append(weights.mean(dim=1))
        if not self.partitioned:
            outputs *= self.levels
            attention *= self.levels
        return outputs, attention if return_attention else None


class HPCT(nn.Module):
    """Hierarchy-Partitioned Channel Transformer; one channel per token."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        temporal = config.tokenization == "temporal"
        token_input = config.channels * config.temporal_patch_size if temporal else config.time_samples
        tokens = config.time_samples // config.temporal_patch_size if temporal else config.channels
        self.tokenizer = nn.Linear(token_input, config.token_dim)
        self.position = nn.Parameter(torch.empty(1, tokens, config.token_dim))
        self.input_projection = (nn.Linear(config.token_dim, config.attention_dim)
                                 if config.token_dim != config.attention_dim else nn.Identity())
        self.cls_token = nn.Parameter(torch.empty(1, 1, config.attention_dim))
        self.attention = GroupedAttention(config.attention_dim, config.attention_heads,
                                          config.levels, config.head_grouping == "partitioned")
        self.output_projections = nn.ModuleList(
            nn.Linear(config.attention_dim, config.token_dim)
            if config.attention_dim != config.token_dim else nn.Identity()
            for _ in range(config.levels)
        )
        self.embedding_projections = nn.ModuleList(
            nn.Linear(config.token_dim, config.embedding_dim) for _ in range(config.levels)
        )
        nn.init.trunc_normal_(self.position, std=.02)
        nn.init.trunc_normal_(self.cls_token, std=.02)

    def forward(self, signal, return_attention=False):
        cfg = self.config
        if signal.ndim != 3 or tuple(signal.shape[1:]) != (cfg.channels, cfg.time_samples):
            raise ValueError(f"Expected [batch, {cfg.channels}, {cfg.time_samples}], got {tuple(signal.shape)}")
        if cfg.tokenization == "temporal":
            signal = signal.reshape(signal.shape[0], cfg.channels, -1, cfg.temporal_patch_size)
            signal = signal.permute(0, 2, 1, 3).flatten(2)
        tokens = self.input_projection(self.tokenizer(signal) + self.position)
        sequence = torch.cat([self.cls_token.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        updates, attention = self.attention(sequence, return_attention)
        embeddings = []
        for level, update in enumerate(updates):
            cls = self.output_projections[level](sequence + update)[:, 0]
            embeddings.append(self.embedding_projections[level](cls))
        return embeddings, attention


class PDHC(nn.Module):
    """One hierarchy's synchronous gated cascade; weights shared across steps."""

    def __init__(self, width, levels, steps=2, gate_init=-3.0, direction="forward", update="cross_level"):
        super().__init__()
        self.levels, self.steps, self.direction, self.update = levels, steps, direction, update
        self.transforms = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(levels - 1))
        self.gate_logits = nn.Parameter(torch.full((levels - 1,), float(gate_init)))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(levels))

    def edges(self):
        if self.direction == "forward":
            return [(i, i + 1, i) for i in range(self.levels - 1)]
        if self.direction == "reverse":
            return [(i + 1, i, i) for i in range(self.levels - 1)]
        if self.direction == "middle_out":
            return [(1, 0, 0), (1, 2, 1)]
        return [(0, 1, 0), (2, 1, 1)]

    def forward(self, features):
        if len(features) != self.levels:
            raise ValueError("Cascade feature count differs from hierarchy size")
        for _ in range(self.steps):
            previous = list(features)
            updated = list(previous)
            for source, target, edge in self.edges():
                source = target if self.update == "within_level" else source
                gate = self.gate_logits[edge].sigmoid().to(previous[target].dtype)
                updated[target] = updated[target] + gate * self.transforms[edge](previous[source])
            features = [norm(value) for norm, value in zip(self.norms, updated)]
        return features


class NIA(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hpct = HPCT(config)
        self.visual_projections = nn.ModuleList(nn.Linear(width, config.embedding_dim) for width in config.feature_dims)
        def cascade():
            return PDHC(config.embedding_dim, config.levels, config.pdhc_steps, config.gate_init,
                        config.pdhc_direction, config.pdhc_update)
        self.neural_cascade = cascade() if config.pdhc_sides in {"both", "neural"} else None
        image_active = config.pdhc_sides in {"both", "visual"}
        image_independent = config.pdhc_parameter_sharing == "separate" or self.neural_cascade is None
        self.visual_cascade = cascade() if image_active and image_independent else None
        initial = (config.temperature_init - config.temperature_min) / (config.temperature_max - config.temperature_min)
        self.temperature_logits = nn.Parameter(torch.full((config.levels,), math.log(initial / (1 - initial))))

    def temperatures(self):
        cfg = self.config
        return cfg.temperature_min + (cfg.temperature_max - cfg.temperature_min) * self.temperature_logits.sigmoid()

    def encode_neural(self, signal, return_attention=False):
        embeddings, attention = self.hpct(signal, return_attention)
        if self.neural_cascade is not None:
            embeddings = self.neural_cascade(embeddings)
        return (embeddings, attention) if return_attention else embeddings

    def encode_visual(self, features):
        if len(features) != self.config.levels:
            raise ValueError("Visual feature count differs from hierarchy size")
        embeddings = [layer(F.normalize(torch.nan_to_num(x, nan=0., posinf=1e3, neginf=-1e3), dim=1))
                      for layer, x in zip(self.visual_projections, features)]
        if self.config.pdhc_sides in {"both", "visual"}:
            cascade = self.visual_cascade if self.visual_cascade is not None else self.neural_cascade
            embeddings = cascade(embeddings)
        return embeddings

    def forward(self, signal, features):
        return self.encode_neural(signal), self.encode_visual(features)


class HMCL(nn.Module):
    """Mean symmetric contrastive loss and the learnable-temperature prior."""

    def forward(self, model: NIA, neural, visual):
        if len(neural) != model.config.levels or len(visual) != model.config.levels:
            raise ValueError("HMCL requires one neural/visual pair per hierarchy level")
        temperatures = model.temperatures()
        labels = torch.arange(neural[0].shape[0], device=neural[0].device)
        losses = []
        for n, v, temperature in zip(neural, visual, temperatures):
            logits = (F.normalize(n, dim=1) @ F.normalize(v, dim=1).T) * temperature.reciprocal()
            losses.append(.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)))
        contrastive = torch.stack(losses).mean()
        prior = (temperatures - model.config.temperature_init).square().mean()
        return contrastive + model.config.temperature_prior_weight * prior


def retrieval_scores(neural, visual, levels=None):
    """Equal-weight mean of level-specific cosine similarity matrices."""
    if len(neural) != len(visual):
        raise ValueError("Neural and visual hierarchies must have the same number of levels")
    levels = list(range(len(neural))) if levels is None else list(levels)
    if not levels or len(set(levels)) != len(levels) or any(i < 0 or i >= len(neural) for i in levels):
        raise ValueError("Select at least one distinct valid hierarchy level")
    weight = 1.0 / len(levels)
    return sum(weight * (F.normalize(neural[i], dim=1) @ F.normalize(visual[i], dim=1).T) for i in levels)


def retrieval_metrics(scores):
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or scores.shape[0] == 0:
        raise ValueError("The aligned retrieval gallery must contain one candidate per query")
    values = scores.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Retrieval scores contain non-finite values")
    # Match the ranking/tie convention used by the archived benchmark evaluator.
    ranked = np.argsort(-values, axis=1)
    truth = np.arange(values.shape[0])
    hits1 = int((ranked[:, 0] == truth).sum())
    hits5 = int((ranked[:, :5] == truth[:, None]).any(axis=1).sum())
    return {"top1": 100.0 * hits1 / len(truth), "top5": 100.0 * hits5 / len(truth)}
