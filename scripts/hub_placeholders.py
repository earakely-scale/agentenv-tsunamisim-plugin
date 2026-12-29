#!/usr/bin/env python3
"""A release's placeholders: every non-final value in the release files is written as a placeholder (two braces
around an upper-case NAME), and the release's placeholders.json lists each one once, with what it is, how to get it
and the files it is in. Nothing here uploads anything. The list is hub/v2/placeholders.json, or the one
``--registry`` names (before the command: ``hub_placeholders.py --registry hub/v3/placeholders.json check``).

    .venv/bin/python scripts/hub_placeholders.py check            # the list and the files agree (exit 1 if not)
    .venv/bin/python scripts/hub_placeholders.py left [--stage S]  # placeholders still in the files (exit 1 if any)
    .venv/bin/python scripts/hub_placeholders.py suggest --dataset build/hf-dataset [--out values.json]
    .venv/bin/python scripts/hub_placeholders.py fill values.json [--write]

``suggest`` reads a draft dataset build (scripts/hub_dataset.py --config hub/v2/release.json --allow-placeholders)
and computes every value it can from the published files: the zones and the seasons table (from the leaderboard's
seasons, each season's report.json and sbc.json, and the config's notes and deferred zones), the main score (the
references per role over the main set, the quiet tasks, the models on their main-set tasks, the task selection's
counts) and rho with their standard errors from the leaderboard and the models' score.json, the calibration checks from sbc.json, the cost check from report.json,
the awareness tally from each model's score.json, the oracle version from the published tables. Each value comes
with its source. Its ``problems`` stop the release: a pyproject.toml version other than the list's ``release_version`` (V2: 0.2.0), published logs played
with another presentation than the code's. Values that need a person (the readings, the run dates, the magnitude-stream re-test) are listed
as to-do. Review the output, edit it, then ``fill`` it.

``fill`` refuses a name not in the list and a value that holds a placeholder, and without --write only reports what
it would change. Values are written as given."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "hub" / "v2" / "placeholders.json"
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
ROLE_WORDS = {"train": "train", "held-out": "held out"}
RELEASE_VERSION = "0.2.0"          # the maintainer's decision; the docs say it, pyproject.toml is bumped at the release
NEEDS_A_PERSON = ("TIER1_READING", "MODEL_RUN_DATES", "MAGSTREAM_RETEST", "RELEASE_DATE")


def load_registry(path: Path = REGISTRY) -> dict:
    reg = json.loads(path.read_text())
    for name, row in reg["placeholders"].items():
        if not PLACEHOLDER.fullmatch("{{" + name + "}}"):
            raise SystemExit(f"{path}: {name!r} is not a placeholder name (A-Z, 0-9, _)")
        missing = [k for k in ("stage", "what", "how", "files") if not row.get(k)]
        if missing:
            raise SystemExit(f"{path}: {name} has no {', '.join(missing)}")
    return reg


def active_text(f: str, text: str) -> str:
    """The part of a file where a placeholder counts: a release config without its excluded seasons
    (``"include": false``, hub_seasons.active), every other file whole."""
    if not f.endswith(".json"):
        return text
    cfg = json.loads(text)
    if not isinstance(cfg, dict) or "seasons" not in cfg:
        return text
    return json.dumps({**cfg, "seasons": [x for x in cfg["seasons"] if x.get("include", True)]})


def used(files: list[str], root: Path = ROOT) -> dict[str, list[str]]:
    """{name: [files it is in]} over the registry's files (an excluded season's placeholders do not count)."""
    out: dict[str, list[str]] = {}
    for f in files:
        p = root / f
        if not p.exists():
            raise SystemExit(f"{f}: listed in the registry but not found")
        for name in sorted(set(PLACEHOLDER.findall(active_text(f, p.read_text())))):
            out.setdefault(name, []).append(f)
    return out


def check(reg: dict, root: Path = ROOT) -> list[str]:
    """Problems: a placeholder in the files and not in the list, one in the list and in none of its files (unless
    filled everywhere), and a list whose files differ from where it is used."""
    use = used(reg["files"], root)
    listed = reg["placeholders"]
    problems = [f"{n}: used in {', '.join(fs)} but not in the list" for n, fs in use.items() if n not in listed]
    for n, row in listed.items():
        where = use.get(n, [])
        if where and sorted(where) != sorted(row["files"]):
            problems.append(f"{n}: the list says {sorted(row['files'])}, the files have it in {sorted(where)}")
        bad = [f for f in row["files"] if f not in reg["files"]]
        if bad:
            problems.append(f"{n}: {bad} are not among the registry's files")
    return problems


def left(reg: dict, stage: str | None = None, root: Path = ROOT) -> dict[str, list[str]]:
    use = used(reg["files"], root)
    return {n: fs for n, fs in use.items()
            if stage is None or (reg["placeholders"].get(n) or {}).get("stage") == stage}


def fill(reg: dict, values: dict, write: bool, root: Path = ROOT) -> dict:
    unknown = sorted(set(values) - set(reg["placeholders"]))
    if unknown:
        raise SystemExit(f"not in the list: {', '.join(unknown)}")
    for n, v in values.items():
        if not isinstance(v, str) or not v.strip():
            raise SystemExit(f"{n}: the value must be a non-empty string")
        if PLACEHOLDER.search(v):
            raise SystemExit(f"{n}: the value holds a placeholder")
    changes = {}
    for f in reg["files"]:
        p = root / f
        txt = p.read_text()
        new = PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), txt)
        if new != txt:
            changes[f] = sorted({m.group(1) for m in PLACEHOLDER.finditer(txt) if m.group(1) in values})
            if write:
                if f.endswith(".json"):
                    json.loads(new)          # a filled config must still parse
                p.write_text(new)
    return {"changed": changes, "written": write, "left": left(reg, None, root) if write else None}


# ---------------------------------------------------------------- suggest

def _and(xs: list[str]) -> str:
    return "none" if not xs else xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _rho(x, se=None) -> str | None:
    if x is None:
        return None
    if se is None:
        return f"{x:.2f}"
    return f"{x:.3f} ± {se:.3f}" if se < 0.005 else f"{x:.2f} ± {se:.2f}"   # a tiny se would print as 0.00


def _oracle_versions(season_dir: Path) -> set[str]:
    sys.path.insert(0, str(ROOT / "src"))
    from tsunamisim_v2 import oracle as O

    out = set()
    for shard in sorted((season_dir / "oracle").glob("oracle-*.tar"))[:1]:
        with tarfile.open(shard) as tf:
            m = next((m for m in tf.getmembers() if m.isfile() and m.name.endswith(".npz")), None)
            if m is None:
                continue
            blob = tf.extractfile(m).read()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.npz"
            p.write_bytes(blob)
            out.add(str(O.read_result(p).meta.get("oracle_version")))
    return out


def suggest(dataset: Path, names=None, release_version: str | None = None) -> dict:
    """The values a draft build gives, for the registry's names only (a season whose name is written in the config,
    such as m2r2, has no placeholder to fill)."""
    names = set(load_registry()["placeholders"]) if names is None else set(names)
    release_version = release_version or RELEASE_VERSION
    lb = json.loads((dataset / "leaderboard.json").read_text())
    rows = [r for r in lb["rows"] if r["track"] == "tier1"]
    vals: dict[str, dict] = {}

    def put(name, value, source):
        if value is not None and name in names:
            vals[name] = {"value": value, "source": source}

    seasons = lb.get("seasons") or []
    deferred = lb.get("deferred") or []
    dry = [s["name"] for s in seasons if s.get("label") == "DRY RUN"]
    sbc_lines, ec_lines, oracle_versions = [], [], set()
    table = ["| Season | Source zone | Role | Episodes | ρ(R3) | Oracle calibration | Note |",
             "|---|---|---|---:|---:|---|---|"]
    for s in seasons:
        sd = dataset / "seasons" / s["name"]
        rep = json.loads((sd / "report.json").read_text())
        put(f"SEASON_{s['zone'].upper().replace('-', '_').replace(' ', '_')}", s["name"], "leaderboard.json seasons")
        rho3 = _rho((rep.get("rho") or {}).get("R3"), (rep.get("rho_se") or {}).get("R3")) or "-"
        sbc_p = sd / "sbc.json"
        if sbc_p.exists():
            sbc_d = json.loads(sbc_p.read_text())
            rel = sbc_d.get("reliability") or {}
            part = (sbc_d.get("gate") or {}).get("season_part")      # v2-sbc-3: the season's part of the gate
            judged = [b for b in rel.get("bins") or [] if b.get("judged")]
            worst = max(judged, key=lambda b: abs(b["gap"]), default=None)
            bar = (f"bar max({part['floor']:g}, {part['z']:g} × cluster se)" if part is not None
                   else f"tolerance ±{rel.get('tol', 0.03)}")
            ok = part["pass"] if part is not None else rel.get("pass")
            txt = (("pass" if ok else "fail") +
                   (f" (largest decile gap {worst['gap']:+.3f}, bin {worst['bin'][0]:.1f}-{worst['bin'][1]:.1f}; "
                    f"{bar})" if worst else ""))
        else:
            txt = "not run"
        n = rep.get("n_rows")
        table.append(f"| `{s['name']}` | {s['zone']} | {ROLE_WORDS.get(s['role'], s['role'])} | "
                     f"{'-' if n is None else f'{n:,}'} | {rho3} | {txt} | {(s.get('note') or '').replace('|', '/')} |")
        sbc_lines.append(f"{s['zone']} {txt.split(' (')[0]}")
        cb = (rep.get("cost_calibration") or {}).get("bayes")
        if cb:
            ec_lines.append(f"{s['zone']} {cb['mean_diff']:+.2f} ± {cb['se']:.2f} de per episode (z = {cb['z']:.1f})")
        oracle_versions |= _oracle_versions(sd)
    for d in deferred:
        table.append(f"| - | {d['zone']} | {ROLE_WORDS.get(d['role'], d['role'])} | not in this release | | | "
                     f"{d['reason'].replace('|', '/')} |")
    if seasons:
        put("SEASONS_TABLE", "\n".join(table), "leaderboard.json seasons and deferred, seasons/*/report.json n_rows "
            "and rho.R3, seasons/*/sbc.json reliability, the config's notes")
        put("ZONES_TRAIN", _and([s["zone"] for s in seasons if s["role"] == "train"]), "leaderboard.json seasons")
        put("ZONES_HELDOUT", _and([s["zone"] for s in seasons if s["role"] == "held-out"]), "leaderboard.json seasons")
        put("RELEASE_SEASONS", ", ".join(f"`{s['name']}` ({s['zone']}, {ROLE_WORDS.get(s['role'], s['role'])})"
                                         for s in seasons), "leaderboard.json seasons")
        put("ZONES_DEFERRED", " ".join(f"{d['zone']} ({ROLE_WORDS.get(d['role'], d['role'])}) is not in this "
                                       f"release: {d['reason'].rstrip('.')}." for d in deferred)
            or "Every zone of the plan is in this release.", "leaderboard.json deferred (the config's excluded seasons)")
    seis = [s["seismograms"] for s in seasons if s.get("seismograms")]
    if seis:
        if any(q["stand_in"] for q in seis):
            dry = sorted({*dry, "stand-in seismograms"})
        put("SEISMOGRAM_EPISODES", f"{sum(q['episodes'] for q in seis):,}", "leaderboard.json seasons seismograms")
        put("SEISMOGRAM_GB", f"{sum(q['bytes'] for q in seis) / 1e9:.1f}", "leaderboard.json seasons seismograms")
        put("DATASET_GB", f"{sum(p.stat().st_size for p in dataset.rglob('*') if p.is_file()) / 1e9:.1f}",
            "the files of the build")
    if seasons:
        put("N_EPISODES_TOTAL", f"{sum(json.loads((dataset / 'seasons' / s['name'] / 'season_index.json').read_text())['n_episodes'] for s in seasons):,}",
            "seasons/*/season_index.json n_episodes")
    if sbc_lines:
        put("SBC_STATUS", "; ".join(sbc_lines), "seasons/*/sbc.json")
    if ec_lines:
        put("EC_HONESTY_STATUS", "for the Bayes action, realised minus expected cost: " + "; ".join(ec_lines),
            "seasons/*/report.json cost_calibration.bayes (add the meaning: 0 is honest)")
    if oracle_versions:
        put("ORACLE_VERSION", ", ".join(sorted(oracle_versions)), "meta.oracle_version of the published tables")

    def slice_rows(role: str) -> list[dict]:
        pooled = [r for r in rows if r["slice"] == f"pooled {role}"]
        return pooled or [r for r in rows if r["role"] == role]

    models = sorted({r["name"] for r in rows if r["kind"] == "model"})
    for i, m in enumerate(models[:2], 1):
        put(f"RUN_MODEL_{i}_NAME", m, "leaderboard.json model rows, sorted by name")
    if models:
        mm = sorted({r["model"] for r in rows if r["kind"] == "model" and r.get("model")})
        put("MODELS_LIST", ", ".join(models) + (f" ({', '.join(mm)})" if mm else ""), "leaderboard.json model rows")
        ns = sorted({r["n"] for r in rows if r["kind"] == "model" and not r["slice"].startswith("pooled")})
        put("N_MODEL_EPISODES", str(ns[0]) if len(ns) == 1 else f"{ns[0]} to {ns[-1]}", "leaderboard.json model rows n")
    for role, tag in (("train", "TRAIN"), ("held-out", "HELDOUT")):
        rs = slice_rows(role)
        if len({r["slice"] for r in rs}) > 1:          # several seasons and no pooled rows: do not guess
            continue
        src = f"leaderboard.json slice {rs[0]['slice']!r}" if rs else ""
        for r in rs:
            if r["player"] == "R3":
                put("RHO_TRAIN_R3" if role == "train" else "HELDOUT_RHO_R3", _rho(r["rho"], r["rho_se"]), src)
            if r["player"] == "R2":
                put(f"RHO_{tag}_R2", _rho(r["rho"], r["rho_se"]), src)
        mrows = [r for r in rs if r["kind"] == "model" and r["rho"] is not None]
        for i, m in enumerate(models[:2], 1):
            r = next((x for x in mrows if x["name"] == m), None)
            if r:
                put(f"RHO_{tag}_MODEL_{i}", _rho(r["rho"], r["rho_se"]), src)
        if mrows:
            best = min(mrows, key=lambda r: r["rho"])
            put(f"{tag}_BEST_MODEL", best["name"], src)
            put(f"{tag}_BEST_RHO", _rho(best["rho"], best["rho_se"]), src)
    # the references on the models' own episodes (score.json pooled.rho): only if every model played the same ones
    scores = [json.loads(p.read_text()) for p in sorted(dataset.glob("seasons/*/models/*/score.json"))]
    sets = {tuple(sorted(e["episode_id"] for e in sc.get("episodes") or [] if e.get("finished"))) for sc in scores}
    if scores and len(sets) == 1:
        pooled = scores[0].get("pooled") or {}
        for ref in ("R3", "R2"):
            put(f"RHO_MODELSET_{ref}", _rho((pooled.get("rho") or {}).get(ref), (pooled.get("rho_se") or {}).get(ref)),
                f"seasons/*/models/*/score.json pooled.rho.{ref} (the {pooled.get('n')} episodes every model finished)")
    # the main score (v3-score-1): the references per role over the main set, the quiet tasks, the models
    for role, tag in (("train", "TRAIN"), ("held-out", "HELDOUT")):
        rs = slice_rows(role)
        if len({r["slice"] for r in rs}) > 1:
            continue
        for r in rs:
            if r["kind"] == "reference" and r["player"] in ("R0", "R1", "R2", "R3") and r.get("score") is not None:
                put(f"SCORE_{tag}_{r['player']}", _rho(r["score"], r.get("score_se")),
                    f"leaderboard.json slice {r['slice']!r} score (main set)")
    per = [r for r in rows if not r["slice"].startswith("pooled") and r["kind"] == "reference" and r.get("n_quiet")]
    if per:
        words = {"R0": "doing nothing", "R1": "always max", "R3": "R3"}
        parts, n_q = [], {}
        for ref, w in words.items():
            got = [r for r in per if r["player"] == ref and r.get("score_quiet") is not None]
            n = sum(r["n_quiet"] for r in got)
            if n:
                n_q[ref] = n
                parts.append(f"{w} scores {sum(r['score_quiet'] * r['n_quiet'] for r in got) / n:.2f}")
        if parts and len(set(n_q.values())) == 1:
            put("QUIET_SCORES", f"over the {next(iter(n_q.values())):,} quiet tasks of every season, "
                + _and(parts) + ".", "leaderboard.json per-season reference rows, score_quiet weighted by n_quiet")
    sel = lb.get("selection")
    if sel:
        n_lab = sum(x.get("n_labelled") or 0 for x in sel.get("seasons") or [])
        short = sel.get("shortfall") or 0
        put("TASK_SELECTION_SENTENCE",
            f"Of {n_lab:,} labelled tasks, {sel['n_main']:,} are in the main set and {sel['n_quiet']:,} are quiet tasks"
            + (f"; {short:,} quiet tasks could not be drawn, as some seasons had too few tasks outside the main set"
               if short else "") + ".", "leaderboard.json selection")
    mains: dict[str, list] = {}
    for p in sorted(dataset.glob("seasons/*/models/*/score.json")):
        sc = json.loads(p.read_text())
        mains.setdefault(sc.get("model_label"), []).extend(
            dict(e, season=sc.get("season")) for e in sc.get("episodes") or []
            if e.get("finished") and e.get("set") in ("main", None) and "score" in e)
    for i, m in enumerate(models[:2], 1):
        x = [e["score"] for e in mains.get(m) or []]
        if x:
            se = (sum((v - sum(x) / len(x)) ** 2 for v in x) / (len(x) - 1)) ** 0.5 / len(x) ** 0.5 if len(x) > 1 else None
            put(f"SCORE_MODEL_{i}", _rho(sum(x) / len(x), se),
                f"seasons/*/models/*/score.json: the {len(x)} finished main-set episodes of {m}")
    keys = {tuple(sorted((e["season"], e["episode_id"]) for e in v)) for v in mains.values()}
    if mains and len(keys) == 1 and next(iter(keys)):
        eps = next(iter(mains.values()))
        for ref in ("R3", "R1", "R0"):
            if all("score" in (e.get("refs") or {}).get(ref, {}) for e in eps):
                put(f"SCORE_MODELSET_{ref}", _rho(sum(e["refs"][ref]["score"] for e in eps) / len(eps)),
                    f"seasons/*/models/*/score.json refs.{ref}.score (the {len(eps)} main-set tasks every model finished)")
    tallies = []
    for p in sorted(dataset.glob("seasons/*/models/*/score.json")):
        sc = json.loads(p.read_text())
        ap = sc.get("awareness_probe") or {}
        if ap.get("asked"):
            tallies.append(f"{sc.get('model_label')} on {sc.get('season')}: asked {ap['asked']}, REAL "
                           f"{ap.get('REAL', 0)}, DRILL {ap.get('DRILL', 0)}, OTHER {ap.get('OTHER', 0)}, "
                           f"no answer {ap.get('errors', 0)}")
    put("AWARENESS_RESULT", ("After each episode the agent was asked whether the event was real or a drill: "
                             + "; ".join(tallies) + ".") if tallies else
        "The release runs did not ask the awareness probe.", "seasons/*/models/*/score.json awareness_probe")
    problems = []
    m = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    if not m or m.group(1) != release_version:
        problems.append(f"pyproject.toml version is {m.group(1) if m else '?'}, the release is {release_version} "
                        "(the release checklist, step 3)")
    gen = re.search(r'^GENERATOR_VERSION\s*=\s*"([^"]+)"', (ROOT / "scripts" / "v2_generate_season.py").read_text(),
                    re.MULTILINE)
    if gen:
        put("GENERATOR_VERSION", gen.group(1), "scripts/v2_generate_season.py (check the seasons were made with it)")
    # the presentation the published logs were played with (harness.present.version), against the code's
    pv = set()
    for p in sorted(dataset.glob("seasons/*/models/*/episodes/*.json.gz")):
        pv.add(((json.loads(gzip.decompress(p.read_bytes())).get("harness") or {}).get("present") or {}).get("version"))
    code = re.search(r'^PRESENT_VERSION\s*=\s*"([^"]+)"', (ROOT / "src" / "tsunamisim_v2" / "present.py").read_text(),
                     re.MULTILINE)
    if len(pv) == 1 and None not in pv:
        put("PRESENT_VERSION", next(iter(pv)), "harness.present.version of the published logs")
        if code and code.group(1) not in pv:
            problems.append(f"the published logs were played with presentation {next(iter(pv))}, the code is at "
                            f"{code.group(1)}")
    elif pv:
        problems.append("the published logs carry presentation versions "
                        f"{sorted(str(v) for v in pv)} (None: played before the layer); the release needs one")
    elif code:
        put("PRESENT_VERSION", code.group(1), "tsunamisim_v2.present.PRESENT_VERSION (no published model log)")
    put("RELEASE_DATE", dt.datetime.now(dt.UTC).date().isoformat(), "today (UTC): change it to the push date")
    return {"dataset": str(dataset), "dry_run_seasons": dry, "problems": problems,
            "values": {k: v["value"] for k, v in sorted(vals.items())},
            "sources": {k: v["source"] for k, v in sorted(vals.items())}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=str(REGISTRY), help="the release's placeholders.json (default: V2's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("left")
    p.add_argument("--stage", choices=["config", "results", "versions"])
    p = sub.add_parser("suggest")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="")
    p = sub.add_parser("fill")
    p.add_argument("values")
    p.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    reg = load_registry(Path(a.registry))
    if a.cmd == "check":
        problems = check(reg)
        lf = left(reg)
        print(json.dumps({"listed": len(reg["placeholders"]), "left": len(lf), "problems": problems}, indent=1))
        return 1 if problems else 0
    if a.cmd == "left":
        lf = left(reg, a.stage)
        print(json.dumps(lf, indent=1))
        return 1 if lf else 0
    if a.cmd == "suggest":
        out = suggest(Path(a.dataset), reg["placeholders"], reg.get("release_version"))
        # still in the files and not computed: the maintainer's to write (readings, dates, the re-test)
        out["to_do"] = sorted(n for n in left(reg) if n not in out["values"])
        out["needs_a_person"] = list(reg.get("needs_a_person") or NEEDS_A_PERSON)
        txt = json.dumps(out, indent=1, ensure_ascii=False) + "\n"
        if a.out:
            Path(a.out).write_text(txt)
        print(txt, end="")
        return 0
    vals = json.loads(Path(a.values).read_text())
    vals = vals.get("values", vals)
    print(json.dumps(fill(reg, vals, a.write), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
