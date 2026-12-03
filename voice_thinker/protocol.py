"""The thinker protocol: the system prompt, how a call is rendered, and the output grammar with its parser.

A call is one of two kinds:

- partial: the user is still speaking. The output opens with a leak tag, then a draft or a wait:
      <leak kind="reacting">oh no</leak><draft>That sounds awful, are you okay?</draft>
      <leak kind="still_thinking"></leak><wait/>
- final: the user has stopped. The output keeps the last draft or replaces it:
      <commit/>
      <revise>Oh, so you're not going after all. What changed?</revise>

The leak tag comes first so a speech model can voice it before the rest is generated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LEAK_KINDS = ("reacting", "still_thinking", "about_to_speak")
AGENT, USER = "agent", "user"

SYSTEM_PROMPT = """You are the thinker inside a real-time voice assistant. You read the user's speech as a live \
transcript while they are still talking, and a speech model voices what you write.

Each message shows the conversation so far, then either a partial transcript (final="false": the user is still \
speaking) or the finished turn (final="true") with your last draft.

For a partial transcript, answer with exactly:
<leak kind="K">F</leak> followed by <draft>R</draft> or <wait/>
- K is reacting (the user just said something surprising or emotional), about_to_speak (you know what to say), or \
still_thinking (you can't tell yet what to say).
- F is an optional short vocal reaction such as "oh no" or "wow"; leave it empty unless K is reacting.
- R is the reply you would say if the user stopped now. Write <wait/> when you cannot reply yet.

For a finished turn, answer with exactly <commit/> if your last draft still fits, or <revise>R</revise> with a new \
reply if it does not.

Replies are spoken aloud: one or two short sentences, plain words, no lists, markdown, symbols, links or emoji, \
numbers written as they are said.

Examples.
Partial "so i finally got the test results back and" → <leak kind="still_thinking"></leak><wait/>
Partial "so i finally got the test results back and i passed all of them" → <leak kind="about_to_speak"></leak>\
<draft>That's great news, congratulations!</draft>
Partial "my dog got hit by a car" → <leak kind="reacting">oh no</leak><draft>Oh no, is he okay?</draft>
Finished turn "i passed all of them but honestly i'm thinking of quitting the program", last draft "That's great \
news, congratulations!" → <revise>Congrats on passing. What's making you want to quit?</revise>"""

_LEAK = r'<leak kind="(?P<kind>reacting|still_thinking|about_to_speak)">(?P<filler>[^<]*)</leak>'
_PARTIAL_RE = re.compile(rf"\s*{_LEAK}\s*(?:<draft>(?P<draft>[^<]*)</draft>|(?P<wait><wait/>))\s*", re.S)
_FINAL_RE = re.compile(r"\s*(?:(?P<commit><commit/>)|<revise>(?P<revise>[^<]*)</revise>)\s*", re.S)
_LEAK_OPEN_RE = re.compile(r'\s*<leak kind="[a-z_]+">[^<]*</leak>')


@dataclass(frozen=True)
class Call:
    """One thinker call. history: [(role, text)] with role USER or AGENT, oldest first; last_draft only on final."""

    history: tuple
    transcript: str
    final: bool
    last_draft: str | None = None


@dataclass(frozen=True)
class Parsed:
    valid: bool
    final: bool
    kind: str | None = None
    filler: str = ""
    draft: str | None = None  # partial: the draft text, None on <wait/>
    commit: bool = False
    revise: str | None = None
    leak_end: int | None = None  # character offset where the leak tag closes (partial only)

    @property
    def reply(self) -> str | None:
        """The text a speech model would voice as the reply: the draft or the revision."""
        return self.revise if self.final else self.draft


def render_user(call: Call) -> str:
    lines = ["<history>"]
    lines += [f"{role}: {text}" for role, text in call.history]
    lines.append("</history>")
    if call.final:
        if call.last_draft is None:
            raise ValueError("a final call shows the last draft")
        lines.append(f"<last_draft>{call.last_draft}</last_draft>")
    lines.append(f'<transcript final="{"true" if call.final else "false"}">{call.transcript}</transcript>')
    return "\n".join(lines)


def messages(call: Call, target: str | None = None) -> list[dict]:
    """Chat messages for a call, with the assistant target appended when given (a training row)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": render_user(call)}]
    if target is not None:
        msgs.append({"role": "assistant", "content": target})
    return msgs


def _clean(text: str) -> str:
    if "<" in text or ">" in text:
        raise ValueError(f"protocol text may not contain angle brackets: {text!r}")
    return " ".join(text.split())


def partial_output(kind: str, draft: str | None, filler: str = "") -> str:
    if kind not in LEAK_KINDS:
        raise ValueError(f"unknown leak kind {kind!r}")
    body = "<wait/>" if draft is None else f"<draft>{_clean(draft)}</draft>"
    return f'<leak kind="{kind}">{_clean(filler)}</leak>{body}'


def final_output(revise: str | None) -> str:
    return "<commit/>" if revise is None else f"<revise>{_clean(revise)}</revise>"


def parse(text: str, final: bool) -> Parsed:
    """Strict parse: the whole output must match the grammar of its call kind."""
    if final:
        m = _FINAL_RE.fullmatch(text)
        if not m:
            return Parsed(valid=False, final=True)
        if m["commit"]:
            return Parsed(valid=True, final=True, commit=True)
        rev = m["revise"].strip()
        return Parsed(valid=bool(rev), final=True, revise=rev or None)
    m = _PARTIAL_RE.fullmatch(text)
    if not m:
        return Parsed(valid=False, final=False)
    draft = None if m["wait"] else m["draft"].strip()
    valid = m["wait"] is not None or bool(draft)
    return Parsed(
        valid=valid,
        final=False,
        kind=m["kind"],
        filler=m["filler"].strip(),
        draft=draft or None,
        leak_end=_LEAK_OPEN_RE.match(text).end(),
    )
