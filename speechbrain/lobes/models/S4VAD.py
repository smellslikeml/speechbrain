"""S4VAD: State Space Voice Activity Detection.

Port of the reference implementation (github.com/arm-research/AAIR-S4VAD,
Apache-2.0; arXiv:2609.11110, "Low-Latency State Space Voice Activity
Detection with Robust Onset Time Evaluation", Cohen, Netzer, Habi; ARM
Research, 2026) into speechbrain.

The model is a stack of structured state-space (S4D) blocks over frame
features (e.g. log-mel): each block projects to ``d_model``, applies a
diagonal SSM convolution kernel built from learned C parameters (A/dt are
fixed buffers), and normalizes with a residual + LayerNorm; a linear head
emits frame-level voice logits. A streaming ``step()`` path exists for
low-latency inference with explicit state.

Porting notes (relative to the reference):
- ``einops.repeat`` replaced with pure torch ``expand`` (one call site).
- The reference's global ``get_device()`` helper is replaced by inline
  device detection (buffers follow the module's device as usual).
- The reference's ``S4VADAdapter`` (dataset harness, median filter
  postprocessing, online normalizer) is not ported; use speechbrain's own
  feature front-end and postprocessing. Only the ``S4VAD`` nn.Module is
  provided, with checkpoint-compatible parameter names (the official
  ``s4vad_10ms.pth`` / ``s4vad_25ms.pth`` load directly).

Example
-------
>>> import torch
>>> model = S4VAD(feat_dim=40, d_model=16, num_layers=2, T=[21, 21], dt_min=[0.6, 0.6], dt_max=[1.0, 1.0])
>>> logits = model(torch.randn(2, 100, 40))
>>> logits.shape
torch.Size([2, 100])
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class S4D(nn.Module):
    """Diagonal SSM core: builds a convolution kernel from C (learned) and
    fixed A/dt buffers; provides the recurrent single-step update."""

    def __init__(self, d_model, T=21, N=64, dt_min=0.66, dt_max=1.0):
        super().__init__()
        self.T = T
        N2 = N // 2
        self.register_buffer("const2", torch.tensor([2.0]), persistent=False)
        device = next(self.parameters(), torch.empty(0)).device if False else None
        dt = (dt_max / dt_min) ** (torch.rand(d_model)) * dt_min
        A_real = -0.5 * torch.ones(d_model, N2)
        A_imag = math.pi * torch.arange(N2).unsqueeze(0).expand(d_model, -1)
        A = A_real + 1j * A_imag
        self.register_buffer("dt", dt, persistent=False)
        self.register_buffer("A", A, persistent=False)
        self.B = 1
        self.C = nn.Parameter(torch.randn(d_model, N2, 2, dtype=torch.float))
        dA, dB = self.setup_step(self.dt, self.A, self.B)
        self.register_buffer("dA", dA)
        self.register_buffer("dB", dB)

    def setup_step(self, dt, A, B):
        dt_ = dt.unsqueeze(-1)
        dA = torch.exp(A * dt_)
        dB = (dA - 1) / A * B
        return torch.view_as_real(dA), torch.view_as_real(dB)

    def build_kernel(self, dt, A, B, C) -> torch.Tensor:
        dC = torch.view_as_complex(C)
        dt_ = dt.unsqueeze(-1)
        dtA = A * dt_
        dB = (torch.exp(dtA) - 1) / A * B
        v = dtA.unsqueeze(-1) * torch.arange(self.T, device=dtA.device)
        K = 2 * torch.einsum("dn, dnt -> dt", dC * dB, torch.exp(v)).real
        # flipped because conv1d implements correlation
        return K.flip(-1).unsqueeze(1)

    def single_step(self, dA, dB, C, u_t, state):
        z_re = dA[..., 0] * state[..., 0] - dA[..., 1] * state[..., 1]
        z_im = dA[..., 1] * state[..., 0] + dA[..., 0] * state[..., 1]
        u = u_t.unsqueeze(-1)
        u_re = u * dB[..., 0]
        u_im = u * dB[..., 1]
        next_state_re = z_re + u_re
        next_state_im = z_im + u_im
        y_t = self.const2 * (
            (next_state_re * C[..., 0]).sum(dim=-1)
            - (next_state_im * C[..., 1]).sum(dim=-1)
        )
        return y_t, torch.stack([next_state_re, next_state_im], dim=-1)

    def step(self, u_t, state):
        return self.single_step(self.dA, self.dB, self.C, u_t, state)


class S4Layer(nn.Module):
    def __init__(self, d_model, T=21, N=64, dt_min=0.66, dt_max=1.0, causal=False):
        super().__init__()
        self.d_model = d_model
        self.ssm = S4D(d_model, T=T, N=N, dt_min=dt_min, dt_max=dt_max)
        self.pad_left = T - 1 if causal else (T - 1) // 2
        self.pad_right = T - 1 - self.pad_left

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.ssm.build_kernel(self.ssm.dt, self.ssm.A, self.ssm.B, self.ssm.C)
        x_T = x.transpose(1, 2)
        x_padded = F.pad(x_T, (self.pad_left, self.pad_right))
        return F.conv1d(x_padded, kernel, groups=self.d_model).transpose(1, 2)

    def step(self, x, state):
        return self.ssm.step(x, state)


class S4Block(nn.Module):
    def __init__(
        self,
        d_in,
        d_model,
        T=21,
        N=64,
        dt_min=0.66,
        dt_max=1.0,
        dropout=0.0,
        causal=False,
    ):
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model)
        self.s4 = S4Layer(d_model, T=T, N=N, dt_min=dt_min, dt_max=dt_max, causal=causal)
        self.act = nn.GELU()
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.skip_proj = nn.Linear(d_in, d_model) if d_in != d_model else None

    def forward(self, x):
        residual = x
        h = self.in_proj(x)
        h = self.s4(h)
        h = self.act(h)
        h = self.out_proj(h)
        h = self.dropout(h)
        if self.skip_proj is not None:
            residual = self.skip_proj(residual)
        return self.norm(h + residual)

    def step(self, x, state):
        residual = x
        h = self.in_proj(x)
        h, new_state = self.s4.step(h, state)
        h = self.act(h)
        h = self.out_proj(h)
        if self.skip_proj is not None:
            residual = self.skip_proj(residual)
        return self.norm(h + residual), new_state


class S4VAD(nn.Module):
    """Voice Activity Detector with SSM-based architecture.

    Input: ``[B, T, feat_dim]`` frame features (e.g. log-mel).
    Output (offline): frame-level voice logits ``[B, T]``.
    Output (streaming): per-frame logits and updated states.
    """

    def __init__(
        self,
        feat_dim,
        d_model=128,
        num_layers=4,
        T=(21, 21, 21, 21),
        N=64,
        dt_min=(0.6, 0.6, 0.6, 0.6),
        dt_max=(1.0, 1.0, 1.0, 1.0),
        dropout=0.0,
        causal=False,
        streaming=False,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.N2 = N // 2
        self.num_layers = num_layers
        layers = []
        d_in = feat_dim
        for i in range(num_layers):
            layers.append(
                S4Block(
                    d_in=d_in,
                    d_model=d_model,
                    T=T[i],
                    N=N,
                    dt_min=dt_min[i],
                    dt_max=dt_max[i],
                    dropout=dropout,
                    causal=causal,
                )
            )
            d_in = d_model
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(d_model, 1)
        self.final_norm = nn.LayerNorm(d_model)
        self.streaming = streaming

    def state_init(self, batch_size=1, device=torch.device("cpu")):
        return torch.zeros(
            (batch_size, self.num_layers, self.d_model, self.N2, 2), device=device
        )

    def forward(self, x: torch.Tensor, state: torch.Tensor = None):
        if self.streaming:
            assert x.shape[1] == 1, "second dim of frame should be 1"
            h = x.squeeze(1)
            next_states = []
            for l, layer in enumerate(self.layers):
                h, next_state = layer.step(h, state[:, l, ...])
                next_states.append(next_state)
            h = self.final_norm(h)
            logits = self.head(h).squeeze(-1)
            return logits, torch.stack(next_states, dim=1)
        h = x
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        return self.head(h).squeeze(-1)
