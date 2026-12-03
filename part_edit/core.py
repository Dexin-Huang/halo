"""Part-edit mechanics on any transformers causal LM: hooks at a part, the task gradient through the frozen suffix,
the consumer Fisher, the calibrated target, the local fit, the law's prediction and the measured collateral.

Batches are dicts of input_ids, attention_mask and loss_mask ([B, T]); loss_mask marks the tokens whose next-token
loss counts (assistant tokens for task rows). Positions are "valid" where attention_mask is 1 and the position is not
the first of its row (position 0 carries no target shift, as in ShapeLab).

Ported from proteus/shapelab/experiments/e25_reinsert.py and e23_mlp_parts.py (grad_out, fisher_mlp, targets,
local_loss, kl_windows), generalised from fixed windows to padded chat rows and from a block index to a module name.
"""

from __future__ import annotations

import contextlib
import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

GAMMA = 1e-3          # ridge, times the mean eigenvalue of G


def _out0(out):
    return out[0] if isinstance(out, tuple) else out


def _with0(out, h):
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def _x_of(args, kwargs):
    return args[0] if args else kwargs["hidden_states"] if "hidden_states" in kwargs else kwargs["input"]


def _hi(t: torch.Tensor) -> torch.Tensor:
    """At least fp32."""
    return t if t.dtype == torch.float64 else t.float()


def call(part: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The part on x in the part's dtype, returned in x's dtype."""
    return part(x.to(part.weight.dtype)).to(x.dtype)


def valid_positions(batch: dict) -> torch.Tensor:
    m = batch["attention_mask"].bool().clone()
    first = m.int().argmax(1)                     # the first attended position of each row (left or right padding)
    m[torch.arange(m.shape[0]), first] = False
    return m


class Site:
    """The part at `name` in `model`. Every hook refuses a second call in one forward: a part inside a looped stack
    (Inkling 2 Mini's layers 6-17) runs once per pass and feeds its own later passes, so it has no single frozen
    suffix."""

    def __init__(self, model: nn.Module, name: str):
        self.model, self.name = model, name
        self.module = model.get_submodule(name)

    @contextlib.contextmanager
    def _hook(self, fn):
        calls = {"n": 0}

        def pre(mod, args, kwargs):
            calls["n"] += 1
            if calls["n"] > 1:
                raise RuntimeError(f"{self.name} ran twice in one forward: a looped part has no frozen suffix")

        hp = self.module.register_forward_pre_hook(pre, with_kwargs=True)
        hf = self.module.register_forward_hook(fn, with_kwargs=True)
        try:
            yield calls
        finally:
            hp.remove()
            hf.remove()

    def forward(self, batch: dict, *, leaf: bool = False, replace=None, keep: bool = False) -> tuple:
        """One forward. leaf: the part's output becomes a grad-requiring leaf (the backward then runs through the
        frozen suffix only). replace: a module whose output on the part's input replaces the part's. keep: return the
        part's (input, output). Returns (logits, captured dict)."""
        cap: dict = {}

        def fn(mod, args, kwargs, out):
            x = _x_of(args, kwargs)
            h = _out0(out) if replace is None else replace(x)
            if keep:
                cap["x"], cap["h"] = x.detach(), h.detach()
            if leaf:
                h = h.detach().requires_grad_(True)
                cap["leaf"] = h
            return _with0(out, h) if (leaf or replace is not None) else out

        with self._hook(fn) as calls:
            logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                use_cache=False).logits
            cap["calls"] = calls["n"]
        return logits, cap


def row_mean_task_loss(logits: torch.Tensor, batch: dict) -> torch.Tensor:
    """Sum over rows of each row's mean next-token loss on its loss_mask tokens (E25b's window-mean target scale)."""
    lm = batch["loss_mask"][:, 1:].float()
    ce = F.cross_entropy(_hi(logits[:, :-1]).transpose(1, 2), batch["input_ids"][:, 1:], reduction="none")
    return ((ce * lm).sum(1) / lm.sum(1).clamp(min=1)).sum()


def task_gradient(site: Site, batches: list, replace=None) -> list:
    """Per batch (x, h, g, valid): the part's input and output and g = d(row-mean task loss)/dh through the frozen
    suffix, with the part replaced by `replace` when given. g is zero at invalid positions."""
    out = []
    for b in batches:
        with torch.enable_grad():
            logits, cap = site.forward(b, leaf=True, replace=replace, keep=True)
            g = torch.autograd.grad(row_mean_task_loss(logits, b), cap["leaf"])[0]
        v = valid_positions(b)
        out.append((cap["x"], cap["h"], g * v[..., None], v))
    return out


def consumer_fisher(site: Site, batches: list, seed: int = 0) -> torch.Tensor:
    """G = E[g g^T] over valid general-text positions, g = d log p(y)/dh with y sampled from the model itself."""
    G, n, gen = None, 0, None
    for b in batches:
        with torch.enable_grad():
            logits, cap = site.forward(b, leaf=True)
            if gen is None:
                gen = torch.Generator(device=logits.device).manual_seed(seed)
            p = F.softmax(_hi(logits), -1)
            y = torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=gen).view(p.shape[:2])
            lp = F.log_softmax(_hi(logits), -1).gather(-1, y[..., None])[..., 0]
            # Position t's logits depend on h_s for s <= t, so one backward of the summed log-probabilities gives,
            # at each s, the sum of its contributions: the position-diagonal estimator of ShapeLab's fisher_mlp.
            g = torch.autograd.grad((lp * b["attention_mask"]).sum(), cap["leaf"])[0]
        v = valid_positions(b)
        gv = g[v].double()
        G = gv.T @ gv if G is None else G + gv.T @ gv
        n += gv.shape[0]
    if n == 0:
        raise ValueError("no valid positions for the Fisher")
    return G / n


@dataclass
class Metric:
    """G_gamma = G + gamma I, its Cholesky factor and inverse."""

    G: torch.Tensor
    gamma: float
    L: torch.Tensor
    inv: torch.Tensor

    @classmethod
    def of(cls, G: torch.Tensor, gamma_rel: float = GAMMA) -> Metric:
        d = G.shape[0]
        gamma = gamma_rel * float(G.trace()) / d
        Gg = G + gamma * torch.eye(d, dtype=G.dtype, device=G.device)
        L = torch.linalg.cholesky(Gg)
        return cls(G=G, gamma=gamma, L=L, inv=torch.cholesky_inverse(L))


def calibrate(grads: list, metric: Metric, c: float) -> float:
    """alpha such that 1/2 alpha^2 mean_t g^T G_gamma^-1 g = c over valid positions."""
    num, n = 0.0, 0
    for _, _, g, v in grads:
        gv = g[v].double()
        num += float((gv * (gv @ metric.inv)).sum())
        n += gv.shape[0]
    s = num / max(n, 1)
    return math.sqrt(2.0 * c / s) if s > 0 else 0.0


def targets(grads: list, metric: Metric, alpha: float) -> list:
    """h* = h - alpha G_gamma^-1 g per batch (h at position 0 and at padding stays, since g is 0 there)."""
    return [(x, h - alpha * (g.double() @ metric.inv).to(h.dtype), v) for x, h, g, v in grads]


def fisher_loss(out: torch.Tensor, tgt: torch.Tensor, metric: Metric) -> torch.Tensor:
    """1/2 (out - h*)^T G_gamma (out - h*) per token, mean over tokens."""
    return 0.5 * ((out - tgt).double() @ metric.L).pow(2).sum(-1).mean()


def fit(part: nn.Module, data: list, metric: Metric, steps: int, lr: float, tokens: int, seed: int) -> list:
    """AdamW (no decay, clip 1) on random tokens of the cached (x, h*) at valid positions; the part must be
    token-local. Returns the loss per step."""
    X = torch.cat([x[v] for x, _, v in data])
    T = torch.cat([t[v] for _, t, v in data])
    params = [p for p in part.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, X.shape[0], (min(tokens, X.shape[0]),), generator=gen).to(X.device)
        loss = fisher_loss(part(X[idx].to(part.weight.dtype)), T[idx], metric)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def trainable_copy(module: nn.Module) -> nn.Module:
    """An fp32 copy of a linear part with its weight trainable; a bias stays frozen, since the exported LoRA adapter
    carries a weight delta only."""
    if not isinstance(module, nn.Linear):
        raise TypeError(f"part edits are exported as LoRA, so the part must be nn.Linear, not {type(module).__name__}")
    part = copy.deepcopy(module)
    if part.weight.dtype in (torch.bfloat16, torch.float16):
        part.float()
    part.requires_grad_(False)
    part.weight.requires_grad_(True)
    return part


@torch.no_grad()
def predicted_collateral(part: nn.Module, reference: nn.Module, cached: list, metric: Metric) -> float:
    """The law's moment form, 1/2 mean_t delta^T G delta over valid positions, delta = part(x) - reference(x)
    (cached: [(x, v)] on general text)."""
    num, n = 0.0, 0
    for x, v in cached:
        dl = (call(part, x).double() - call(reference, x).double())[v]
        num += float(0.5 * ((dl @ metric.G) * dl).sum())
        n += dl.shape[0]
    return num / max(n, 1)


@torch.no_grad()
def collateral(site: Site, part: nn.Module, reference: nn.Module, batches: list) -> float:
    """Measured mean KL(reference || part) per valid token. Both run through the same replacement path, so the
    dtype difference between the model's own module and an fp32 copy does not count as collateral."""
    num, n = 0.0, 0
    for b in batches:
        lo, _ = site.forward(b, replace=lambda x: call(reference, x))
        lw, _ = site.forward(b, replace=lambda x: call(part, x))
        lo, lw = F.log_softmax(lo.double(), -1), F.log_softmax(lw.double(), -1)
        kl = (lo.exp() * (lo - lw)).sum(-1)
        v = valid_positions(b)
        num += float(kl[v].sum())
        n += int(v.sum())
    return num / max(n, 1)


@torch.no_grad()
def task_loss(site: Site, part: nn.Module, batches: list) -> float:
    """Mean over rows of the row-mean task loss with the part installed."""
    tot, rows = 0.0, 0
    for b in batches:
        logits, _ = site.forward(b, replace=lambda x: call(part, x))
        tot += float(row_mean_task_loss(logits, b))
        rows += b["input_ids"].shape[0]
    return tot / max(rows, 1)
