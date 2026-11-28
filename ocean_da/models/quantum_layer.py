"""
quantum_layer.py -- an OPTIONAL simulated quantum circuit (pure PyTorch, no Qiskit needed).

HONESTY NOTE: this simulates n qubits on a classical computer by storing all 2^n amplitudes. It is
therefore SLOWER than the classical layer it replaces. It exists to test whether a variational quantum
circuit can match a classical layer's accuracy with fewer parameters, NOT to make anything faster.
Report accuracy, parameter count, qubits and depth; make no speed claim.

Circuit (real-amplitude ansatz, differentiable end to end):
  1. angle encoding : RY(x_q) on each qubit q, where x = the input features
  2. L layers       : trainable RY(w[l,q]) on each qubit, then a ring of CNOT gates
  3. read-out       : the expectation <Z_q> of every qubit -> n numbers in [-1, 1]

Only RY rotations and CNOTs are used, so all amplitudes stay real: no complex arithmetic needed.
The state is stored as a tensor of shape [B, 2, 2, ..., 2] (one axis of size 2 per qubit).
"""
import math

import torch
import torch.nn as nn


def _ry(state, theta, q, n):
    """Apply RY(theta) to qubit q of `state` [B,2,...,2]. theta: a scalar or one angle per sample [B].
    RY(theta) is the real rotation matrix [[cos,-sin],[sin,cos]] with the half angle theta/2."""
    st = torch.movedim(state, q + 1, -1)                       # put qubit q's axis last
    a, b = st[..., 0], st[..., 1]                              # amplitudes of |0> and |1> for that qubit
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    if theta.dim() == 1:                                       # per-sample angle: broadcast over the other axes
        shape = [-1] + [1] * (n - 1)
        c, s = c.view(shape), s.view(shape)
    new = torch.stack([c * a - s * b, s * a + c * b], dim=-1)  # multiply by the rotation matrix
    return torch.movedim(new, -1, q + 1)                       # put the axis back


def _cnot(state, control, target):
    """CNOT: flip the target qubit wherever the control qubit is |1>."""
    sl = [slice(None)] * state.dim()
    sl[control + 1] = 1                                        # select the control == 1 half of the state
    sub = state[tuple(sl)]
    axis = target + 1 if target < control else target          # target's axis after the control axis was removed
    out = state.clone()
    out[tuple(sl)] = sub.flip(dims=[axis])                     # swap the |0> and |1> amplitudes of the target
    return out


class QuantumLayer(nn.Module):
    def __init__(self, n_qubits: int = 6, n_layers: int = 2):
        super().__init__()
        assert 2 <= n_qubits <= 10, "classical simulation cost doubles with every qubit"
        self.n, self.layers = n_qubits, n_layers
        self.w = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits))   # trainable rotation angles

    def forward(self, x):                                      # x [B, n_qubits]
        B, n = x.shape[0], self.n
        state = torch.zeros(B, *([2] * n), device=x.device, dtype=x.dtype)
        state[(slice(None),) + (0,) * n] = 1.0                 # start in the state |00...0>
        for q in range(n):                                     # 1. data encoding
            state = _ry(state, x[:, q], q, n)
        for l in range(self.layers):                           # 2. variational layers
            for q in range(n):
                state = _ry(state, self.w[l, q], q, n)
            for q in range(n):                                 #    entangle neighbours in a ring
                state = _cnot(state, q, (q + 1) % n)
        p = state ** 2                                         # 3. probabilities (amplitudes are real)
        out = []
        for q in range(n):
            pq = torch.movedim(p, q + 1, 1).reshape(B, 2, -1).sum(-1)    # [B,2]: P(qubit q = 0), P(qubit q = 1)
            out.append(pq[:, 0] - pq[:, 1])                    # <Z> = P0 - P1
        return torch.stack(out, dim=1)

    def resources(self) -> dict:
        """What to report in a paper instead of a speed claim."""
        return {"qubits": self.n, "layers": self.layers, "trainable_params": self.w.numel(),
                "gates": self.n * (1 + 2 * self.layers), "state_amplitudes": 2 ** self.n}


class QuantumMixer(nn.Module):
    """Classical -> quantum -> classical sandwich: Linear(d -> n_qubits), circuit, Linear(n_qubits -> d).
    The output layer starts at zero, so at the start of training the mixer has no effect."""

    def __init__(self, d: int, n_qubits: int, n_layers: int):
        super().__init__()
        self.pre = nn.Linear(d, n_qubits)
        self.q = QuantumLayer(n_qubits, n_layers)
        self.post = nn.Linear(n_qubits, d)
        nn.init.zeros_(self.post.weight)
        nn.init.zeros_(self.post.bias)

    def forward(self, v):
        return self.post(self.q(math.pi * torch.tanh(self.pre(v))))   # tanh keeps the angles in (-pi, pi)
