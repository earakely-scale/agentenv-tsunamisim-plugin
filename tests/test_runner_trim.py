"""Runner-4's context policy (scripts/run_episode.py, TRIM_EVERY 3): the context is trimmed when turn 1, 4, 7, ...
starts and only grows in between; an accepted product's output is never cleared.

- every turn is shown at least as fully as under runner-3 (trimmed at every turn): in full, as its page with long
  outputs cleared, or summarised, never less than runner-3 shows it at the same moment;
- no new wording: every message is one runner-3 itself sends (its context at the last trim) or a turn's own message;
- deterministic, and the turns are not changed;
- between trims each request only adds messages to the one before it, and the cache mark after the summaries stays on
  the same message, so the prompt's prefix is unchanged and read from the provider's cache;
- the runner end to end: the log's harness record, the cache marks, the prefix, and the same system prompt as with
  runner-3's trimming. No network."""

from __future__ import annotations

import copy
import itertools
import json

import pytest
import test_runner as TR

from tsunamisim_v2 import present as P2

R = TR.R
GAUGE = "7" * 700          # a long output: cleared once its turn is older than the last FULL_TURNS turns


class Pages:
    """The V2 presenter's two context hooks (an older page, the stub of a long output)."""

    def old_page(self, t, note_chars):
        return P2.Presenter.old_page(self, t, note_chars)

    stub = staticmethod(P2.Presenter.stub)


def turns_of(n: int) -> list[dict]:
    """n runner turn records: a page, a note with three tool calls (a long gauge output, a short one, and on even turns
    an accepted product longer than the stub limit, on odd turns a refused one), and a closing note."""
    out = []
    for i in range(n):
        tcs = [{"id": f"c{i}_{k}", "type": "function", "function": {"name": nm, "arguments": "{}"}}
               for k, nm in enumerate(("get_gauge", "list_zones", "issue_product"))]
        msgs = [{"role": "user", "content": f"page {i}"},
                {"role": "assistant", "content": f"note {i}", "tool_calls": tcs},
                {"role": "tool", "tool_call_id": f"c{i}_0", "_name": "get_gauge", "content": f'{{"h": "{GAUGE}{i}"}}'},
                {"role": "tool", "tool_call_id": f"c{i}_1", "_name": "list_zones", "content": f'{{"zones": {i}}}'}]
        products = []
        if i % 2 == 0:
            p = {"accepted": True, "issued_utc": f"2027-01-01T00:{i:02d}:00Z", "headline": "h" * 700,
                 "levels_set": {"ZA": 1 + i % 3}}
            msgs.append({"role": "tool", "tool_call_id": f"c{i}_2", "_name": "issue_product", "content": json.dumps(p),
                         "_product": True})
            products.append(p)
        else:
            msgs.append({"role": "tool", "tool_call_id": f"c{i}_2", "_name": "issue_product",
                         "content": '{"error": "refused"}'})
        msgs.append({"role": "assistant", "content": f"plan {i}"})
        out.append({"turn": i + 1, "digest": f"page {i}", "products": products, "last_text": f"plan {i}",
                    "messages": msgs})
    return out


def level(msgs: list[dict], i: int) -> int:
    """How fully turn i is shown: 2 in full, 1 as its page with long outputs cleared, 0 summarised."""
    texts = [m.get("content") for m in msgs]
    if f'{{"h": "{GAUGE}{i}"}}' in texts:
        return 2
    return 1 if any(m["role"] == "assistant" and m.get("tool_calls") and m["content"] == f"note {i}" for m in msgs) else 0


def plain(m: dict) -> dict:
    return {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]} if m["role"] == "tool" else m


PRESENTERS = [None, Pages()]
N = 20


def test_trims_happen_when_turn_1_4_7_starts():
    assert R.TRIM_EVERY == 3 and R.HARNESS_VERSION == "runner-4"
    assert [R.trim_point(n) for n in range(11)] == [0, 1, 1, 1, 4, 4, 4, 7, 7, 7, 10]
    assert [R.trim_point(n, 1) for n in range(11)] == list(range(11))
    assert [R.n_summarised(n) for n in range(6, 14)] == [0, 1, 1, 1, 4, 4, 4, 7]


@pytest.mark.parametrize("pres", PRESENTERS)
def test_every_turn_is_shown_at_least_as_fully_as_under_runner_3(pres):
    turns = turns_of(N)
    for n in range(1, N + 1):
        new, old = R.context("SYS", turns[:n], present=pres), R.context("SYS", turns[:n], present=pres, every=1)
        for i in range(n):
            assert level(new, i) >= level(old, i), (n, i)
        if R.trim_point(n) == n:                                # at a trim the two policies agree exactly
            assert new == old
    # in between, more is shown: at 9 turns runner-3 summarises turns 0-2, runner-4 only turn 0
    n9 = turns[:9]
    assert [level(R.context("SYS", n9, present=pres, every=1), i) for i in range(9)] == [0, 0, 0, 1, 1, 1, 1, 2, 2]
    assert [level(R.context("SYS", n9, present=pres), i) for i in range(9)] == [0, 1, 1, 1, 1, 2, 2, 2, 2]


@pytest.mark.parametrize("pres", PRESENTERS)
def test_no_new_wording(pres):
    """Every message is runner-3's own (its context at the last trim) or a turn's own message as sent in full."""
    turns = turns_of(N)
    for n in range(1, N + 1):
        own = R.context("SYS", turns[:R.trim_point(n)], present=pres, every=1)
        raw = [plain(m) for t in turns[:n] for m in t["messages"]]
        for m in R.context("SYS", turns[:n], present=pres):
            assert m in own or m in raw, (n, m)


@pytest.mark.parametrize("pres", PRESENTERS)
def test_deterministic_and_the_turns_are_not_changed(pres):
    turns = turns_of(N)
    before = copy.deepcopy(turns)
    for n in range(1, N + 1):
        a = json.dumps(R.context("SYS", turns[:n], present=pres))
        assert a == json.dumps(R.context("SYS", turns[:n], present=pres))
    assert turns == before


def requests(turns: list[dict], pres, every=None):
    """The runner's request sequence: one request after each message of the current turn is in (n turns, context)."""
    out = []
    for n in range(1, len(turns) + 1):
        last = turns[n - 1]
        for k in range(1, len(last["messages"]) + 1):
            part = {**last, "messages": last["messages"][:k]}
            out.append((n, R.context("SYS", [*turns[:n - 1], part], present=pres, every=every)))
    return out


@pytest.mark.parametrize("pres", PRESENTERS)
def test_the_prompt_prefix_is_unchanged_between_trims(pres):
    turns = turns_of(N)
    reqs = requests(turns, pres)
    breaks = []
    for (n1, a), (n2, b) in itertools.pairwise(reqs):
        i = 2 * R.n_summarised(n2)                              # the cache mark after the summaries
        if R.trim_point(n2) == R.trim_point(n1):
            assert b[:len(a)] == a, (n1, n2)
            assert R.n_summarised(n1) == R.n_summarised(n2) and a[i] == b[i]
        elif b[:len(a)] != a:
            breaks.append(n2)
    # the prefix changes only at a trim that clears something (a turn older than the last FULL_TURNS: 4, 7, 10, ...)
    assert breaks == [n for n in range(2, N + 1) if R.trim_point(n) == n and n > R.FULL_TURNS + 1]
    # runner-3 changes the prefix at every new turn once there is a turn to clear (3 turns on)
    old = requests(turns, pres, every=1)
    n_old = sum(1 for (_n1, a), (_n2, b) in itertools.pairwise(old) if b[:len(a)] != a)
    assert n_old == N - 2 and len(breaks) < n_old / 2


@pytest.mark.parametrize("pres", PRESENTERS)
@pytest.mark.parametrize("every", [1, 3])
def test_an_accepted_products_output_is_never_cleared(pres, every):
    turns = turns_of(N)
    for n in range(1, N + 1):
        msgs = R.context("SYS", turns[:n], present=pres, every=every)
        texts = [m.get("content") for m in msgs]
        for i, t in enumerate(turns[:n]):
            lv = level(msgs, i)
            if lv >= 1 and t["products"]:
                assert t["messages"][4]["content"] in texts, (n, i)       # the product's output, as it was sent
            if lv == 1:                                                  # its long gauge output is cleared
                k = next(j for j, m in enumerate(msgs) if m.get("tool_call_id") == f"c{i}_0")
                assert GAUGE not in texts[k] and ("cleared" in texts[k] or "omitted" in texts[k])
            if lv == 0 and t["products"]:                                # a summary lists the product
                s = next(x for x in texts if x and x.startswith(f"page {i}") and ("Console log" in x or x == f"page {i}"))
                k = texts.index(s)
                both = s + (texts[k + 1] or "")
                assert t["products"][0]["issued_utc"] in both and '"ZA"' in both


def test_the_runner_end_to_end(tmp_path):
    """A scripted Claude-named model over 12 turns: the harness record, the cache marks on every request, the prefix
    between trims, and the system prompt and tools of runner-3's trimming."""
    _, log, client = TR.run_fake(tmp_path, TR.scripted_agent, model="anthropic/claude-x", max_turns=12)
    assert log["harness"]["version"] == "runner-4" and log["harness"]["trim_every"] == 3
    assert log["n_turns"] == 12

    def text(m):
        c = m.get("content")
        return "".join(p["text"] for p in c) if isinstance(c, list) else c

    prev = None
    for p in client.payloads:
        msgs = p["messages"]
        n = sum(1 for m in msgs if m["role"] == "user")                  # one page message per turn (no nudges)
        marked = [i for i, m in enumerate(msgs) if isinstance(m["content"], list)]
        assert marked == sorted({0, 2 * R.n_summarised(n), len(msgs) - 1}), n
        flat = [{**m, "content": text(m)} for m in msgs]
        if prev is not None and R.trim_point(n) == R.trim_point(prev[0]):
            assert flat[:len(prev[1])] == prev[1], n
        prev = (n, flat)


def test_runner_3_trimming_sends_the_same_system_prompt_and_tools(tmp_path, monkeypatch):
    _, _, new = TR.run_fake(tmp_path, TR.scripted_agent, max_turns=9)
    monkeypatch.setattr(R, "TRIM_EVERY", 1)
    _, log, old = TR.run_fake(tmp_path, TR.scripted_agent, tag="r3", max_turns=9)
    assert log["harness"]["trim_every"] == 1
    assert new.payloads[0] == old.payloads[0] and new.payloads[-1]["messages"][0] == old.payloads[-1]["messages"][0]
    assert all(p["tools"] == old.payloads[0]["tools"] for p in new.payloads)
    # the same calls, products and score: the scripted agent does not read its history
    assert len(new.payloads) == len(old.payloads)
