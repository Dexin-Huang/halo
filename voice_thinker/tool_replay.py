"""Tool-calling replay: the base model's own full turns on function-calling prompts, as SFT rows, plus a held-out
tool-call check.

Every voice-thinker row trains the assistant to answer in plain text with no thinking message, which taught the
first adapters to stop calling tools (BFCL simple: the base calls a tool on 96.5% of prompts, the adapter on 4%). These
rows replay what the base itself does when tools are declared: a short thinking message, then one or more calls.

    python -m voice_thinker.tool_replay build --out tool_replay/ [--n 1500] [--heldout 200]
    python -m voice_thinker.tool_replay mix --tool-rows tool_replay/train.jsonl --sft sft_selfreplay.jsonl --out patch.jsonl
    python -m voice_thinker.tool_replay check --items tool_replay/heldout.jsonl [--adapter <dir>]

Prompts come from NousResearch/hermes-function-calling-v1 (func_calling_singleturn and glaive-function-calling-5k),
skipping any row that declares a function named in BFCL v3 (simple, multiple, parallel, parallel_multiple), which
stays the final check. `build` writes train.jsonl (SFT rows `{id, call, reasoning_effort, tools, messages}`, tools as
JSON text, call arguments as JSON text) from the turns where the base made at least one call, and heldout.jsonl
(prompts with the dataset's reference calls) for `check`. `check` reports the call rate, the share of first calls that
name a reference function, and the share whose arguments equal the reference's.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from .runner import Runner

HERMES = "NousResearch/hermes-function-calling-v1"
HERMES_FILES = ("func-calling-singleturn.json", "glaive-function-calling-5k.json")
BFCL = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_FILES = ("simple", "multiple", "parallel", "parallel_multiple")
INVOKE, END_TURN = "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>"
THINK = re.compile(r"<\|message_model\|><\|content_thinking\|>(.*?)<\|end_message\|>", re.S)
CALL = re.compile(r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.S)
REF_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def bfcl_names() -> set:
    names = set()
    for part in BFCL_FILES:
        with open(hf_hub_download(BFCL, f"BFCL_v3_{part}.json", repo_type="dataset")) as f:
            for line in f:
                if line.strip():
                    names |= {fn["name"] for fn in json.loads(line)["function"]}
    return names


def hermes_rows() -> list[dict]:
    """(id, tools, user text, reference calls) of single-turn rows that declare tools and expect calls."""
    out = []
    for name in HERMES_FILES:
        with open(hf_hub_download(HERMES, name, repo_type="dataset")) as f:
            data = json.load(f)
        for r in data:
            turns = r.get("conversations") or []
            human = [t["value"] for t in turns if t.get("from") == "human"]
            gpt = [t["value"] for t in turns if t.get("from") == "gpt"]
            try:
                tools = json.loads(r["tools"]) if isinstance(r.get("tools"), str) else r.get("tools")
                refs = [json.loads(c) for c in REF_CALL.findall(gpt[0])] if gpt else []
            except (json.JSONDecodeError, TypeError):
                continue
            if tools and human and refs and len(human) == 1:
                out.append({"id": f"{name.split('.')[0]}-{r['id']}", "tools": tools, "user": human[0], "refs": refs})
    return out


def parse_turn(raw: str) -> tuple[str | None, list]:
    """The thinking text and the calls [(name, args)] of one generated assistant turn."""
    think = THINK.search(raw)
    calls = []
    for name, body in CALL.findall(raw):
        try:
            call = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and isinstance(call.get("args", {}), dict):
            calls.append((call.get("name") or name.strip(), call.get("args") or {}))
    return (think.group(1).strip() if think else None), calls


@torch.no_grad()
def generate_turns(runner, rows: list[dict], batch: int = 32, max_new: int = 768) -> list[str]:
    tok, model = runner.tok, runner.model
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": r["user"]}], tools=r["tools"], tokenize=False, reasoning_effort="none"
        )
        for r in rows
    ]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [""] * len(prompts)
    end = tok.convert_tokens_to_ids(END_TURN)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        gen = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False, eos_token_id=end, pad_token_id=tok.pad_token_id
        )
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1] :], strict=True):
            outs[i] = tok.decode(g, skip_special_tokens=False)
    return outs


def build(a) -> None:
    names = bfcl_names()
    rows = [r for r in hermes_rows() if not names & {t.get("function", t).get("name") for t in r["tools"]}]
    random.Random(0).shuffle(rows)
    heldout, pool = rows[: a.heldout], rows[a.heldout : a.heldout + a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "heldout.jsonl", "w") as f:
        for r in heldout:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    runner = Runner(a.model)
    kept = 0
    with open(a.out / "train.jsonl", "w") as f:
        for r, raw in zip(pool, generate_turns(runner, pool), strict=True):
            think, calls = parse_turn(raw)
            if not calls or END_TURN not in raw:
                continue
            msg = {
                "role": "assistant",
                "content": "",
                "reasoning_content": think or "",
                "tool_calls": [
                    {"type": "function", "function": {"name": n, "arguments": json.dumps(args, ensure_ascii=False)}}
                    for n, args in calls
                ],
            }
            row = {
                "id": f"tool-{r['id']}",
                "call": "tool",
                "reasoning_effort": "none",
                "tools": json.dumps(r["tools"], ensure_ascii=False),
                "messages": [{"role": "user", "content": r["user"]}, msg],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1
    sys.stdout.write(
        json.dumps({"pool": len(pool), "kept": kept, "heldout": len(heldout), "bfcl_names": len(names)}) + "\n"
    )


def score(rows: list[dict], raws: list[str]) -> dict:
    called = named = exact = 0
    for r, raw in zip(rows, raws, strict=True):
        _, calls = parse_turn(raw)
        if not calls:
            continue
        called += 1
        name, args = calls[0]
        refs = [c for c in r["refs"] if c.get("name") == name]
        named += bool(refs)
        exact += any(c.get("arguments") == args for c in refs)
    n = len(rows)
    return {"n": n, "call_rate": called / n, "name_acc": named / n, "args_exact": exact / n}


def mix(a) -> None:
    """The patch SFT set: every tool row, as many voice-thinker rows and a fifth as many general-chat replay rows,
    drawn from the stage 1 SFT rows (seed 0); rows without tools carry tools = null."""
    with open(a.tool_rows) as f:
        tools = [json.loads(line) for line in f if line.strip()]
    with open(a.sft) as f:
        sft = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(0)
    thinker = rng.sample([r for r in sft if r["call"] != "replay"], len(tools))
    chat = rng.sample([r for r in sft if r["call"] == "replay"], len(tools) // 5)
    rows = tools + [dict(r, tools=None) for r in thinker + chat]
    rng.shuffle(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sys.stdout.write(json.dumps({"tool": len(tools), "thinker": len(thinker), "chat": len(chat)}) + "\n")


def check(a) -> None:
    with open(a.items) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    runner = Runner(a.model, a.adapter)
    res = {}
    if a.adapter:
        with runner.model.disable_adapter():
            res["base"] = score(rows, generate_turns(runner, rows))
    res["adapter" if a.adapter else "base"] = score(rows, generate_turns(runner, rows))
    sys.stdout.write("TOOLCHECK " + json.dumps(res) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n", type=int, default=1500)
    b.add_argument("--heldout", type=int, default=200)
    c = sub.add_parser("check")
    c.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    c.add_argument("--adapter", default=None)
    c.add_argument("--items", type=Path, required=True)
    m = sub.add_parser("mix")
    m.add_argument("--tool-rows", type=Path, required=True)
    m.add_argument("--sft", type=Path, required=True, help="the stage 1 SFT rows (sft_selfreplay/train.jsonl)")
    m.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"build": build, "check": check, "mix": mix}[a.cmd](a)


if __name__ == "__main__":
    main()
