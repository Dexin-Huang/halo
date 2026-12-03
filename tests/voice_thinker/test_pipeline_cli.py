"""The build, offline-GRPO row and resumable generation steps on fixture dialogues, with stubs for the model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_voice_thinker import PIVOT, STABLE, dialogue

from voice_thinker import expand, grpo_data
from voice_thinker.protocol import partial_output
from voice_thinker.runner import Output, generate_cached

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
