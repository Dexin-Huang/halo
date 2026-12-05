"""General-ability probe, base against adapter: instruction following and tool calling, the two areas of the judges'
general check that voice_thinker.regression does not cover. No thinker prompt.

- Instruction following: the first --ifeval prompts of google/IFEval, greedy, scored with IFEval's own checkers
  (lm-evaluation-harness's copy of instructions.py, fetched at a pinned tag): prompt-level strict and loose accuracy
  and instruction-level strict accuracy.
- Tool calling: the first --tools questions of BFCL v3 "simple" (one function, one call), greedy, rendered with the
  chat template's own tool declaration. The assistant turn is opened with <|message_model|> alone, so the model may
  answer in text or call a tool (<name><|content_invoke_tool_json|>{"name", "args"}). Scored like BFCL's AST check,
  simplified: the call names the function, and every argument the answer lists has one of its accepted values
  (optional arguments, whose accepted values include "", may be left out). Also reported: the share of answers that
  are a parsable call at all.

    python ops/general_probe.py --adapter <dir> [--ifeval 200] [--tools 200]

Prints one GENERAL line per model (base, then adapter) and one GENERAL_DELTA line.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from voice_thinker import regression
from voice_thinker.runner import Runner

LM_EVAL_TAG = "v0.4.8"
IFEVAL_FILES = ("instructions.py", "instructions_registry.py", "instructions_util.py")
BFCL = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
INVOKE = "<|content_invoke_tool_json|>"


def ifeval_registry():
    """IFEval's checkers as lm-evaluation-harness ships them, without importing the harness itself."""
    root = Path("/tmp/ifeval_pkg/lm_eval/tasks/ifeval")
    root.mkdir(parents=True, exist_ok=True)
    for pkg in (root.parents[1], root.parent, root):
        (pkg / "__init__.py").touch()
    base = f"https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/{LM_EVAL_TAG}/lm_eval/tasks/ifeval"
    for f in IFEVAL_FILES:
        if not (root / f).exists():
            urllib.request.urlretrieve(f"{base}/{f}", root / f)
    sys.path.insert(0, "/tmp/ifeval_pkg")
    import nltk  # noqa: PLC0415

    nltk.download("punkt_tab", quiet=True)
    from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415

    return instructions_registry


def ifeval_follows(registry, row: dict, response: str, loose: bool) -> list[bool]:
    variants = [response]
    if loose:
        lines = response.split("\n")
        cut = ["\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
        variants = [r for v in [response, *cut] for r in (v, v.replace("*", ""))]
    out = []
    for i, iid in enumerate(row["instruction_id_list"]):
        inst = registry.INSTRUCTION_DICT[iid](iid)
        kwargs = {k: v for k, v in row["kwargs"][i].items() if v is not None}
        inst.build_description(**kwargs)
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=row["prompt"])
        out.append(any(v.strip() and inst.check_following(v) for v in variants))
    return out


def ifeval(runner, registry, n: int) -> dict:
    rows = regression._rows("google/IFEval", "train", n)
    saved, runner.max_new_tokens = runner.max_new_tokens, 768
    try:
        outs = runner.generate([[{"role": "user", "content": r["prompt"]}] for r in rows], seed=0, temperature=0.0)
    finally:
        runner.max_new_tokens = saved
    strict = [ifeval_follows(registry, r, o.text, False) for r, o in zip(rows, outs, strict=True)]
    loose = [ifeval_follows(registry, r, o.text, True) for r, o in zip(rows, outs, strict=True)]
    return {
        "ifeval_n": len(rows),
        "ifeval_prompt_strict": sum(all(s) for s in strict) / len(rows),
        "ifeval_prompt_loose": sum(all(s) for s in loose) / len(rows),
        "ifeval_inst_strict": sum(map(sum, strict)) / sum(map(len, strict)),
    }


def bfcl_rows(n: int) -> list[tuple[dict, dict]]:
    def read(path: str) -> list[dict]:
        with open(hf_hub_download(BFCL, path, repo_type="dataset")) as f:
            return [json.loads(line) for line in f if line.strip()]

    answers = {a["id"]: a for a in read("possible_answer/BFCL_v3_simple.json")}
    return [(q, answers[q["id"]]) for q in read("BFCL_v3_simple.json")[:n]]


def parse_call(raw: str) -> tuple[str, dict] | None:
    if INVOKE not in raw:
        return None
    try:
        call = json.loads(raw.split(INVOKE, 1)[1].split("<|", 1)[0])
    except json.JSONDecodeError:
        return None
    return (call.get("name"), call.get("args") or {}) if isinstance(call, dict) else None


def call_correct(call: tuple[str, dict] | None, truth: dict) -> bool:
    if call is None:
        return False
    ((fname, accepted),) = truth.items()
    name, args = call
    if name != fname:
        return False
    for arg, values in accepted.items():
        if arg not in args:
            if "" not in values:
                return False
        elif args[arg] not in values and str(args[arg]) not in [str(v) for v in values]:
            return False
    return True


@torch.no_grad()
def tools(runner, n: int) -> dict:
    tok, model, ok, parsed = runner.tok, runner.model, 0, 0
    for q, a in bfcl_rows(n):
        msgs = q["question"][0]
        tools_ = [{"type": "function", "function": f} for f in q["function"]]
        prompt = tok.apply_chat_template(msgs, tools=tools_, tokenize=False, reasoning_effort="none")
        enc = tok(prompt + "<|message_model|>", return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(
            **enc, max_new_tokens=256, do_sample=False, eos_token_id=runner.stop_ids, pad_token_id=tok.pad_token_id
        )
        raw = tok.decode(gen[0, enc["input_ids"].shape[1] :], skip_special_tokens=False)
        call = parse_call(raw)
        parsed += call is not None
        ok += call_correct(call, a["ground_truth"][0])
    return {"tools_n": n, "tools_call_rate": parsed / n, "tools_ast_acc": ok / n}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ifeval", type=int, default=200)
    ap.add_argument("--tools", type=int, default=200)
    a = ap.parse_args()
    registry = ifeval_registry()
    runner = Runner(a.model, a.adapter, batch_size=64, max_batch_tokens=49152)
    res = {}
    for name in ("base", "adapter"):
        if name == "base":
            with runner.model.disable_adapter():
                res[name] = ifeval(runner, registry, a.ifeval) | tools(runner, a.tools)
        else:
            res[name] = ifeval(runner, registry, a.ifeval) | tools(runner, a.tools)
        sys.stdout.write(f"GENERAL {json.dumps({'model': name, **res[name]})}\n")
        sys.stdout.flush()
    delta = {k: round(res["adapter"][k] - res["base"][k], 4) for k in res["base"] if not k.endswith("_n")}
    sys.stdout.write(f"GENERAL_DELTA {json.dumps(delta)}\n")


if __name__ == "__main__":
    main()
