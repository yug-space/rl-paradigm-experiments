"""SmolLM2 causal attention backbone and LoRA adapter management."""

import json

from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = width // self.heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden, cos, sin):
        def to_heads(projection, count):
            return projection.unflatten(-1, (count, self.head_dim)).transpose(1, 2)

        def rotate(x):
            first, second = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-second, first), dim=-1) * sin

        q = rotate(to_heads(self.q_proj(hidden), self.heads))
        k = rotate(to_heads(self.k_proj(hidden), self.kv_heads))
        v = to_heads(self.v_proj(hidden), self.kv_heads)
        repeats = self.heads // self.kv_heads
        # Expand the key/value groups for SDPA across CPU, MPS and CUDA.
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(context.transpose(1, 2).flatten(-2))


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, hidden):
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class RMSNorm(nn.Module):
    def __init__(self, width, epsilon):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, x):
        fp32 = x.float()
        normalized = fp32 * torch.rsqrt(fp32.square().mean(-1, keepdim=True) + self.epsilon)
        return self.weight * normalized.to(x.dtype)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = SwiGLU(config)
        self.input_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class SmolLM2(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.embed_tokens = nn.Embedding(config["vocab_size"], width)
        self.layers = nn.ModuleList(Block(config) for _ in range(config["num_hidden_layers"]))
        self.norm = RMSNorm(width, config["rms_norm_eps"])
        self.head_dim = width // config["num_attention_heads"]
        self.rope_theta = config["rope_theta"]

    def forward(self, tokens, positions=None, vocabulary=None):
        x = self.embed_tokens(tokens)
        indices = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
        frequencies = self.rope_theta ** (-indices / self.head_dim)
        steps = torch.arange(tokens.shape[1], device=x.device, dtype=torch.float32)
        phases = steps[:, None] * frequencies[None, :]
        phases = torch.cat((phases, phases), dim=-1)
        cos, sin = phases.cos().to(x.dtype), phases.sin().to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        if positions is not None:
            batch = torch.arange(len(tokens), device=x.device)[:, None]
            x = x[batch, positions]
        weight = self.embed_tokens.weight
        if vocabulary is not None:
            weight = weight[vocabulary]
        return F.linear(self.norm(x), weight).float()


class LoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.a = nn.Parameter(torch.randn(rank, base.in_features, device=device) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
        self.scale = 2

    def forward(self, hidden):
        low_rank = F.linear(F.linear(hidden.float(), self.a), self.b)
        return self.base(hidden) + (low_rank * self.scale).to(hidden.dtype)


def load_backbone(checkpoint, device):
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("model_type") != "llama" or not config.get("tie_word_embeddings"):
        raise ValueError("Expected the tied-embedding SmolLM2 Llama checkpoint")
    with torch.device("meta"):
        model = SmolLM2(config)
    state = load_file(checkpoint / "model.safetensors")
    head = state.pop("lm_head.weight", None)
    if head is not None and not torch.equal(head, state["model.embed_tokens.weight"]):
        raise ValueError("Checkpoint output and input embeddings are different")
    model.load_state_dict({key.removeprefix("model."): value for key, value in state.items()},
                          strict=True, assign=True)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    return model.requires_grad_(False).to(device=device, dtype=dtype).eval(), config


def add_adapters(model, rank, layers):
    for block in model.layers[-layers:]:
        block.self_attn.q_proj = LoRA(block.self_attn.q_proj, rank)
        block.self_attn.v_proj = LoRA(block.self_attn.v_proj, rank)
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def snapshot(parameters):
    return {name: value.detach().clone() for name, value in parameters.items()}


@torch.no_grad()
def restore(parameters, weights):
    for name, value in parameters.items():
        value.copy_(weights[name])
