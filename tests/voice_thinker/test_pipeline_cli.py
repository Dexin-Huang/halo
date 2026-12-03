"""The build and offline-GRPO row steps end to end on two fixture dialogues, with a stub similarity."""

import json
import subprocess
import sys
from pathlib import Path

from voice_thinker import expand, grpo_data
from voice_thinker.protocol import partial_output

from test_voice_thinker import PIVOT, STABLE, dialogue

ROOT = Path(__file__).resolve().parents[2]


class ExactSim:
    def table(self, pairs):
        return {(a, b): float(a == b) for a, b in pairs}


def test_build_writes_disjoint_splits(tmp_path):
    src = tmp_path / "dialogues"
    src.mkdir()
    (src / "train.jsonl").write_text("\n".join(json.dumps(d.to_json()) for d in
                                               [dialogue("t1"), dialogue("t2", (PIVOT,))]) + "\n")
    (src / "test.jsonl").write_text(json.dumps(dialogue("e1").to_json()) + "\n")
    out = tmp_path / "release"
    subprocess.run([sys.executable, "-m", "voice_thinker.build", "--dialogues", str(src), "--out", str(out),
                    "--no-replay"], check=True, cwd=ROOT, capture_output=True)
    stats = json.loads((out / "stats.json").read_text())
    assert stats["splits"]["train"]["dialogues"] == 1            # t1 duplicates the test dialogue e1
    assert stats["dropped_duplicates"] == [["train", "t1", "test:e1"]]
    rows = [json.loads(x) for x in (out / "sft" / "train.jsonl").read_text().splitlines()]
    assert rows and all(r["messages"][-1]["role"] == "assistant" for r in rows)
    assert (out / "eval" / "test.jsonl").exists() and (out / "calls" / "train.jsonl").exists()


def test_grpo_rows_keep_informative_groups_only():
    items = expand.eval_items([dialogue("d", (STABLE,))])
    due = next(it for it in items if it["call"] == "partial" and it["label"]["draft"] is not None)
    waiting = next(it for it in items if it["call"] == "partial" and it["label"]["draft"] is None)
    good = expand.target_of(due)
    samples = [dict(id=due["id"], outputs=[good, partial_output("still_thinking", None), "nonsense"]),
               dict(id=waiting["id"], outputs=["nonsense", "nonsense"])]
    rows, stats = grpo_data.build_rows(items, samples, ExactSim())
    assert stats == dict(groups=2, kept=1, flat_dropped=1)
    r = rows[0]
    assert r["rewards"][0] == max(r["rewards"]) and r["rewards"][2] == 0.0
    assert r["prompt"][-1]["role"] == "user" and r["completions"][0][0]["content"] == good
