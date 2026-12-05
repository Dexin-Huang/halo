"""The build, offline-GRPO row and resumable generation steps on fixture dialogues, with stubs for the model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_voice_thinker import PIVOT, STABLE, dialogue

from voice_thinker import expand, grpo_data, replay, stack_lora, tool_replay
from voice_thinker.protocol import partial_output
from voice_thinker.runner import Output, Runner, generate_cached

ROOT = Path(__file__).resolve().parents[2]


class CountingRunner:
    def __init__(self):
        self.calls = 0

    def generate(self, conversations, seed, temperature):
        self.calls += 1
        return [
            Output(text=f"s{seed}-{i}", n_tokens=3, leak_tokens=None if i else 2) for i in range(len(conversations))
        ]


def test_generate_cached_reuses_a_finished_seed_and_refuses_other_items(tmp_path):
    runner, convs = CountingRunner(), [["a"], ["b"]]
    first = generate_cached(runner, convs, ["x", "y"], 1, 0.7, tmp_path)
    again = generate_cached(runner, convs, ["x", "y"], 1, 0.7, tmp_path)
    assert runner.calls == 1 and again == first
    generate_cached(runner, convs, ["x", "y"], 2, 0.7, tmp_path)
    assert runner.calls == 2
    with pytest.raises(ValueError):
        generate_cached(runner, convs, ["x", "z"], 1, 0.7, tmp_path)


class Encoding(dict):
    def to(self, device):
        return self


class LengthTokenizer:
    """Each character is one token whose id is the prompt's length; decode names the first id."""

    pad_token_id = 0

    def apply_chat_template(self, msgs, tokenize, **kw):
        return msgs[0]

    def __call__(self, prompts, return_tensors=None, padding=False, add_special_tokens=False):
        ids = [[len(p)] * len(p) for p in prompts]
        if return_tensors:
            width = max(map(len, ids))
            ids = torch.tensor([[0] * (width - len(r)) + r for r in ids])
        return Encoding(input_ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        return str(ids[0])


class EchoModel:
    """Generates each row's own prompt-length id, then the stop token; records the padded shape of every batch."""

    device = "cpu"

    def __init__(self):
        self.shapes = []

    def generate(self, input_ids, eos_token_id, **kw):
        self.shapes.append(tuple(input_ids.shape))
        new = torch.stack([input_ids.max(dim=1).values, torch.full((len(input_ids),), eos_token_id[0])], dim=1)
        return torch.cat([input_ids, new], dim=1)


def test_runner_batches_by_length_within_the_token_budget_and_keeps_input_order():
    r = Runner.__new__(Runner)
    r.tok, r.model, r.answer_prefix, r.reasoning_effort = LengthTokenizer(), EchoModel(), "", None
    r.batch_size, r.max_batch_tokens, r.max_new_tokens, r.stop_ids = 3, 12, 4, [999]
    lengths = [5, 1, 4, 2, 6, 1, 3]
    outs = r.generate([["x" * n] for n in lengths], seed=0)
    assert [o.text for o in outs] == [str(n) for n in lengths]
    assert all(rows <= 3 and rows * width <= 12 for rows, width in r.model.shapes)
    assert sum(rows for rows, _ in r.model.shapes) == len(lengths)


class ExactSim:
    def table(self, pairs):
        return {(a, b): float(a == b) for a, b in pairs}


def test_build_writes_disjoint_splits(tmp_path):
    src = tmp_path / "dialogues"
    src.mkdir()
    (src / "train.jsonl").write_text(
        "\n".join(json.dumps(d.to_json()) for d in [dialogue("t1"), dialogue("t2", (PIVOT,))]) + "\n"
    )
    (src / "test.jsonl").write_text(json.dumps(dialogue("e1").to_json()) + "\n")
    out = tmp_path / "release"
    subprocess.run(
        [sys.executable, "-m", "voice_thinker.build", "--dialogues", str(src), "--out", str(out), "--no-replay"],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    stats = json.loads((out / "stats.json").read_text())
    assert stats["splits"]["train"]["dialogues"] == 1  # t1 duplicates the test dialogue e1
    assert stats["dropped_duplicates"] == [["train", "t1", "test:e1"]]
    rows = [json.loads(x) for x in (out / "sft" / "train.jsonl").read_text().splitlines()]
    assert rows and all(r["messages"][-1]["role"] == "assistant" for r in rows)
    assert (out / "eval" / "test.jsonl").exists() and (out / "calls" / "train.jsonl").exists()


def test_grpo_rows_keep_informative_groups_only():
    items = expand.eval_items([dialogue("d", (STABLE,))])
    due = next(it for it in items if it["call"] == "partial" and it["label"]["draft"] is not None)
    waiting = next(it for it in items if it["call"] == "partial" and it["label"]["draft"] is None)
    good = expand.target_of(due)
    samples = [
        {"id": due["id"], "outputs": [good, partial_output("still_thinking", None), "nonsense"]},
        {"id": waiting["id"], "outputs": ["nonsense", "nonsense"]},
    ]
    rows, stats = grpo_data.build_rows(items, samples, ExactSim())
    assert stats == {"groups": 2, "kept": 1, "flat_dropped": 1}
    r = rows[0]
    assert r["rewards"][0] == max(r["rewards"]) and r["rewards"][2] == 0.0
    assert r["prompt"][-1]["role"] == "user" and r["completions"][0][0]["content"] == good


def test_stacked_lora_equals_the_sum_of_the_two_deltas():
    torch.manual_seed(0)
    key = "base_model.model.layers.0.q_proj.linear"

    def adapter(r, alpha):
        cfg = {
            "r": r,
            "lora_alpha": alpha,
            "target_modules": ".*q_proj",
            "use_rslora": False,
            "use_dora": False,
            "bias": "none",
            "modules_to_save": None,
        }
        return cfg, {f"{key}.lora_A.weight": torch.randn(r, 6), f"{key}.lora_B.weight": torch.randn(5, r)}

    def delta(cfg, t):
        return stack_lora.scale(cfg) * t[f"{key}.lora_B.weight"] @ t[f"{key}.lora_A.weight"]

    first, second = adapter(4, 8), adapter(2, 6)
    cfg, t = stack_lora.stack(first, second)
    assert cfg["r"] == 6
    torch.testing.assert_close(delta(cfg, t), delta(*first) + delta(*second))
    with pytest.raises(ValueError):
        stack_lora.stack(first, (dict(second[0], use_dora=True), second[1]))


def test_self_replay_rewrites_replay_answers_and_drops_cut_replies(tmp_path, monkeypatch):
    class FakeRunner:
        def __init__(self, model, max_new_tokens, **kw):
            self.cap = max_new_tokens

        def generate(self, conversations, seed, temperature):
            # the second prompt runs into the cap
            return [
                Output(text=f"own {i}", n_tokens=self.cap if i == 1 else 3, leak_tokens=None)
                for i in range(len(conversations))
            ]

    rows = [
        {
            "id": "t",
            "call": "partial",
            "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
        },
        *[
            {
                "id": f"u{i}",
                "call": "replay",
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "old"}],
            }
            for i in range(3)
        ],
    ]
    src, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(replay, "Runner", FakeRunner)
    monkeypatch.setattr(
        sys,
        "argv",
        ["replay", "--sft", str(src), "--out", str(out), "--cache", str(tmp_path / "c"), "--max-new-tokens", "8"],
    )
    replay.main()
    got = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in got] == ["t", "u0", "u2"]
    assert got[0] == rows[0] and got[1]["messages"][-1]["content"] == "own 0"


def test_tool_turn_parsing_keeps_thinking_and_every_call():
    raw = (
        "<|message_model|><|content_thinking|>Need the tool.<|end_message|>"
        '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Oslo"}}'
        "<|end_message|>"
        '<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":{}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    assert tool_replay.parse_turn(raw) == ("Need the tool.", [("get_weather", {"city": "Oslo"}), ("get_time", {})])
    assert tool_replay.parse_turn("<|message_model|><|content_text|>25<|end_message|>") == (None, [])
    refs = [{"name": "get_weather", "arguments": {"city": "Oslo"}}]
    assert tool_replay.score([{"refs": refs}, {"refs": refs}], [raw, "plain text"]) == {
        "n": 2,
        "call_rate": 0.5,
        "name_acc": 0.5,
        "args_exact": 0.5,
    }
