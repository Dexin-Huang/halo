"""CPU checks of the data pipeline, the reward and the metrics, with no model, network or API key."""

import pytest

from voice_thinker import expand, metrics, rewards
from voice_thinker.dedup import dedup
from voice_thinker.generate import check
from voice_thinker.protocol import Call, final_output, parse, partial_output, render_user
from voice_thinker.schema import Dialogue, turn_from_teacher
from voice_thinker.spoken import spoken_failures, spoken_score
from voice_thinker.teacher import Plan, extract_json
from voice_thinker.verify import apply, render

STABLE = {
    "user": "so um i just got back from the vet and [CUE:oh no] my cat has to get surgery [INFO] next week",
    "reply": "Oh no, I'm sorry. How is she doing right now?",
    "pre_pivot_reply": None,
}
PIVOT = {
    "user": "i'm flying out to see my sister [PREINFO] on friday and i'm so excited [PIVOT] but actually she "
    "just called and cancelled the whole [INFO] thing",
    "reply": "Oh, that's disappointing. Did she say why?",
    "pre_pivot_reply": "That sounds lovely, have a great trip!",
}


def dialogue(id_="d1", turns=(STABLE, PIVOT)) -> Dialogue:
    parsed = []
    for t in turns:
        turn, problems = turn_from_teacher(t)
        assert not problems, problems
        parsed.append(turn)
    return Dialogue(id=id_, split="train", seed_source="soda", seed_id=id_, teacher="test", turns=parsed)


def test_markers_parse_to_word_positions():
    t, _ = turn_from_teacher(STABLE)
    w = t.words
    assert " ".join(w[: t.info]).endswith("get surgery")
    assert t.cues == ((10, "oh no"),) and w[9] == "and"
    p, _ = turn_from_teacher(PIVOT)
    assert p.pre_info == 7 and " ".join(p.words[: p.pivot]).endswith("so excited")
    assert (p.pre_info, p.pivot, p.info, len(p.words)) == (7, 13, 22, 23)


@pytest.mark.parametrize(
    "bad, why",
    [
        (dict(STABLE, user=STABLE["user"].replace(" [INFO]", "")), "[INFO]"),
        (dict(STABLE, reply="Here are options: (1) rest; (2) surgery"), "reply"),
        (dict(PIVOT, pre_pivot_reply=None), "pivot"),
        (dict(STABLE, user=STABLE["user"] + " [NOTE]"), "unknown marker"),
    ],
)
def test_invalid_teacher_turns_are_rejected(bad, why):
    turn, problems = turn_from_teacher(bad)
    assert turn is None and any(why in p for p in problems)


def test_plan_compliance():
    _, problems = check({"turns": [STABLE, PIVOT]}, Plan(2, pivots=(1,), cues=(0,)))
    assert problems == []
    _, problems = check({"turns": [STABLE, PIVOT]}, Plan(2, pivots=(0,), cues=(1,)))
    assert any("pivot" in p for p in problems) and any("cue" in p for p in problems)
    _, problems = check({"turns": [STABLE, PIVOT]}, Plan(2, pivots=(1,), cues=(0,), early=(0,)))
    assert problems == ["turn 1: early turn with 2 words after [INFO]"]


def test_labels_follow_markers():
    d = dialogue()
    s, p = d.turns
    assert expand.partial_label(s, s.info - 1)[2] is None
    assert expand.partial_label(s, s.info) == ("about_to_speak", "", s.reply)
    assert expand.partial_label(s, 10) == ("reacting", "oh no", None)
    assert expand.partial_label(s, 12)[0] == "still_thinking"  # the cue is 2 words back: no longer reacting
    assert expand.partial_label(p, p.pre_info)[2] == p.pre_pivot_reply
    assert expand.partial_label(p, p.pivot)[2] is None  # the late clause has started, reply unclear
    assert expand.partial_label(p, p.info)[2] == p.reply


def test_eval_items_and_train_rows_round_trip_through_the_grammar():
    ds = [dialogue("a"), dialogue("b", (STABLE,))]
    items = expand.eval_items(ds)
    finals = [it for it in items if it["call"] == "final"]
    assert {it["label"]["case"] for it in finals} >= {"pivot"}
    for it in items:
        target = expand.target_of(it)
        parsed = parse(target, it["call"] == "final")
        assert parsed.valid, target
        if it["call"] == "partial":
            assert parsed.kind == it["label"]["kind"] and parsed.draft == it["label"]["draft"]
    rows = expand.train_rows(ds)
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)
    assert sum(r["call"] == "final" for r in rows) == 3
    assert all(r["reasoning_effort"] == "none" for r in rows)


def test_history_holds_earlier_turns_only():
    d = dialogue()
    assert expand.history(d, 0) == ()
    assert expand.history(d, 1) == (("user", d.turns[0].text), ("agent", d.turns[0].reply))


def test_parser_is_strict():
    assert parse(partial_output("reacting", "Oh no, is he okay?", "oh no"), final=False).filler == "oh no"
    assert parse(partial_output("still_thinking", None), final=False).draft is None
    assert parse(final_output(None), final=True).commit
    assert parse(final_output("New reply."), final=True).revise == "New reply."
    for bad in [
        "Sure! <draft>hi</draft>",
        '<leak kind="happy"></leak><wait/>',
        "<commit/> and more",
        '<leak kind="reacting"></leak><draft></draft>',
    ]:
        assert not parse(bad, final=False).valid and not parse(bad, final=True).valid
    with pytest.raises(ValueError):
        render_user(Call(history=(), transcript="hi", final=True))


def test_spoken_rules():
    assert spoken_score("Oh no, I'm sorry. How is she doing?") == 1.0
    assert set(spoken_failures("**Tips:**\n- rest 2 days (see www.vet.com)")) >= {
        "no_markup",
        "no_links_emoji_symbols",
        "no_parentheses_semicolons",
        "numbers_as_words",
    }
    assert "short" in spoken_failures("word " * 41)
    assert spoken_score("") == 0.0


def test_reward_orders_outputs_sensibly():
    d = dialogue()
    items = expand.eval_items([d])
    it = next(i for i in items if i["call"] == "partial" and i["label"]["kind"] == "about_to_speak")
    good = parse(expand.target_of(it), False)
    wrong_kind = parse(partial_output("still_thinking", it["label"]["draft"]), False)
    waits = parse(partial_output("still_thinking", None), False)
    prose = parse("Here is a detailed answer about cats.", False)
    sims = {(it["label"]["draft"], it["label"]["draft"]): 1.0}
    r = {
        name: rewards.reward(it, p, sims)[0]
        for name, p in {"good": good, "wrong_kind": wrong_kind, "waits": waits, "prose": prose}.items()
    }
    assert r["good"] == pytest.approx(1.0)
    assert r["good"] > r["wrong_kind"] > r["waits"] > r["prose"] == 0.0


def _record(it, text, seed=0, leak_tokens=4):
    return {"item": it, "seed": seed, "parsed": parse(text, it["call"] == "final"), "leak_tokens": leak_tokens}


def test_metrics_on_oracle_and_on_silence():
    items = expand.eval_items([dialogue("a"), dialogue("b", (STABLE,))])
    oracle = [_record(it, expand.target_of(it)) for it in items]
    sims = {p: 1.0 for p in metrics.needed_pairs(oracle)}
    m = metrics.compute(oracle, sims)
    assert m["format_validity"] == m["leak_f1"] == m["decision_ba"] == m["early_draft_agreement"] == 1.0
    s = dialogue().turns[0]
    n = len(s.words)
    first_due = min(k for k in expand.snapshot_positions(n) if k >= s.info)  # the oracle's first draft
    assert m["lead_time_median_s"] == pytest.approx((n - first_due) / metrics.WORDS_PER_SECOND)
    silent = [_record(it, "") for it in items]
    m0 = metrics.compute(silent, {})
    assert m0["thinker_score"] == 0.0 and m0["lead_time_share_1s"] == 0.0
    ci = metrics.bootstrap(oracle, sims, ("thinker_score",), n=20)
    assert ci["thinker_score"] == [1.0, 1.0]


def test_dedup_drops_train_copies_of_eval_dialogues():
    ev, tr_dup, tr_new = dialogue("e"), dialogue("t1"), dialogue("t2", (PIVOT,))
    kept, dropped = dedup({"test": [ev], "train": [tr_dup, tr_new]})
    assert [d.id for d in kept["train"]] == ["t2"] and dropped == [("train", "t1", "test:e")]


def test_dialogue_json_round_trip():
    d = dialogue()
    assert Dialogue.from_json(d.to_json()) == d


def test_extract_json_tolerates_fences():
    assert extract_json('```json\n{"turns": []}\n```') == {"turns": []}
    assert extract_json('Here you go: {"turns": [1]} thanks') == {"turns": [1]}


def test_check_pass_moves_info_and_unpivots_bad_pivots():
    d = dialogue()
    assert "HEARD: so um i just got back" in render(d) and "PRE_REPLY: That sounds lovely" in render(d)
    kept, info = apply(d, [{"a": False, "b": None}, {"a": True, "b": True}])
    assert info == {"moved": 1, "unpivoted": 0} and kept.turns[0].info == len(kept.turns[0].words)
    assert kept.turns[1] == d.turns[1]
    kept, info = apply(d, [{"a": True, "b": None}, {"a": True, "b": False}])
    assert info == {"moved": 0, "unpivoted": 1} and not kept.turns[1].is_pivot
    assert expand.eval_items([kept])[-1]["label"]["decision"] == "commit"
    with pytest.raises(ValueError):
        apply(d, [{"a": True}])
