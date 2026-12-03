"""CPU checks of the part-edit mechanics on a tiny random Llama (fp64): the suffix gradient, the Fisher, the dial,
the law against a measured edit, the looped-part refusal and the LoRA export."""

import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from part_edit import core
from part_edit.export import save_adapter

PART = "model.layers.1.self_attn.o_proj"


def tiny(seed=0, layers=3):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      attn_implementation="eager")
    return LlamaForCausalLM(cfg).double().eval().requires_grad_(False)


def rows(n, t=24, seed=1, pad=True):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 96, (n, t), generator=g)
    att = torch.ones_like(ids)
    if pad:
        att[0, -5:] = 0                     # right padding on one row
    lm = torch.zeros_like(ids)
    lm[:, t // 2:] = 1
    lm = lm * att
    return [dict(input_ids=ids[i:i + 4], attention_mask=att[i:i + 4], loss_mask=lm[i:i + 4]) for i in range(0, n, 4)]


def test_suffix_gradient_is_the_directional_derivative():
    m = tiny()
    site = core.Site(m, PART)
    b = rows(4)[0]
    x, h, g, v = core.task_gradient(site, [b])[0]
    u = torch.randn_like(h) * v[..., None]
    eps = 1e-4                                      # Llama's RMSNorm computes in fp32 even in an fp64 model

    def loss_at(s):
        logits, _ = site.forward(b, replace=lambda xx: torch.nn.functional.linear(xx, site.module.weight) + s * u)
        return float(core.row_mean_task_loss(logits, b))

    fd = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
    assert fd == pytest.approx(float((g * u).sum()), rel=1e-4)


def test_fisher_is_symmetric_psd():
    m = tiny()
    G = core.consumer_fisher(core.Site(m, PART), rows(8), seed=0)
    assert torch.allclose(G, G.T)
    assert float(torch.linalg.eigvalsh(G)[0]) >= -1e-12


def test_dial_calibrates_the_target():
    m = tiny()
    site = core.Site(m, PART)
    metric = core.Metric.of(core.consumer_fisher(site, rows(8, seed=2)))
    grads = core.task_gradient(site, rows(8))
    a = core.calibrate(grads, metric, 0.01)
    gv = torch.cat([g[v] for _, _, g, v in grads]).double()
    assert 0.5 * a ** 2 * float((gv * (gv @ metric.inv)).sum(-1).mean()) == pytest.approx(0.01)


def test_small_edit_gains_and_the_law_prices_its_collateral():
    m = tiny()
    site = core.Site(m, PART)
    gen_fit, gen_val, task_fit, task_val = rows(32, seed=3), rows(16, seed=4), rows(32, seed=5), rows(16, seed=6)
    metric = core.Metric.of(core.consumer_fisher(site, gen_fit, seed=0))
    part = core.trainable_copy(site.module)
    reference = core.trainable_copy(site.module).requires_grad_(False)
    for seg in range(2):
        rep = None if seg == 0 else (lambda x: core.call(part, x))
        grads = core.task_gradient(site, task_fit, replace=rep)
        data = core.targets(grads, metric, core.calibrate(grads, metric, 0.002))
        losses = core.fit(part, data, metric, steps=300, lr=3e-3, tokens=512, seed=seg)
        assert losses[-1] < losses[0]
    cached = []
    for b in gen_val:
        _, c = site.forward(b, keep=True)
        cached.append((c["x"], core.valid_positions(b)))
    fresh = core.Metric.of(core.consumer_fisher(site, gen_val, seed=1))
    pred = core.predicted_collateral(part, reference, cached, fresh)
    meas = core.collateral(site, part, reference, gen_val)
    gain = core.task_loss(site, reference, task_val) - core.task_loss(site, part, task_val)
    assert meas > 0 and 0.5 < meas / pred < 2.0, (meas, pred)
    assert core.task_loss(site, reference, task_fit) > core.task_loss(site, part, task_fit)
    assert core.collateral(site, reference, reference, gen_val) == 0.0
    print(dict(pred=pred, measured=meas, val_gain=gain))


def test_a_looped_part_is_refused():
    m = tiny(layers=3)
    m.model.layers[2] = m.model.layers[1]           # the same layer runs twice per forward
    with pytest.raises(RuntimeError, match="twice"):
        core.task_gradient(core.Site(m, PART), rows(4))


def test_lora_export_reproduces_the_fitted_part(tmp_path):
    from peft import PeftModel

    m = tiny().float()                              # PEFT loads adapters into fp32 LoRA layers
    site = core.Site(m, PART)
    part = core.trainable_copy(site.module)
    with torch.no_grad():
        part.weight.add_(0.05 * torch.randn_like(part.weight))
    info = save_adapter(tmp_path, PART, site.module.weight, part.weight, "tiny")
    assert info["relative_residual"] < 1e-6
    assert json.loads((tmp_path / "adapter_config.json").read_text())["target_modules"] == [PART]
    b = rows(4)[0]
    want, _ = site.forward(b, replace=lambda x: core.call(part, x))
    pm = PeftModel.from_pretrained(tiny().float(), str(tmp_path))
    got = pm(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
    assert torch.allclose(got, want, atol=1e-4)
