"""Tsunami bulletins: parse real NWS tsunami products and map PTWC's real levels onto forecast zones.

Two jobs, both standard library only:

1. Build-time parsing of NWS AFOS text products (PTWC = PHEB, NTWC = PAAQ) as archived by the Iowa Environmental
   Mesonet: splitting, issue times, the stated earthquake origin time, VTEC, headlines, and the threat levels PTWC
   issued (``parse_ptwc_product``), producing ``operator_raw.json`` (see scripts/fetch_bulletins.py).
2. ``operator_levels(raw, zones)``: turn ``operator_raw.json`` into the contract's ``operator.json`` (reference R5),
   i.e. per product the level of every zone it mentions.

Level scale (contract section 6): 0 none, 1 advisory (0.3-1 m), 2 warning (1-3 m), 3 major (> 3 m).

Rules (documented in docs/data-events.md):

- Hawaii (TSUHWX / TIBHWX): VTEC first. Active TS.W -> 2 (3 if the text forecasts heights over 3 m), TS.Y -> 1,
  TS.A -> 0 with watch true; all VTEC lines cancelled/expired -> 0. Without VTEC (information statements) the text
  decides: warning -> 2, advisory -> 1, watch -> 0 (watch), information / cancellation / ended -> 0.
- PTWS threat messages (TSUPAC since late 2014): "MORE/GREATER THAN 3 METERS" -> 3, "1 TO 3 METERS" -> 2,
  "0.3 TO 1 METERS" -> 1, "LESS THAN 0.3 METERS" -> 0, each followed by a country list. The first, magnitude-only
  message says "HAZARDOUS TSUNAMI WAVES ... ARE POSSIBLE ... ALONG (SOME|THE) COASTS OF <list>" without a height
  category: mapped to 2 and flagged ``unquantified``. "THE TSUNAMI THREAT HAS NOW (LARGELY) PASSED" / "THERE IS NO
  LONGER A TSUNAMI THREAT" / "NO TSUNAMI AMPLITUDES ABOVE 0.3 METERS FOR ANY COAST" set every country an earlier PTWS
  message of the event mentioned to 0 (``apply_threat_passed``).
- Legacy PTWC bulletins (TSUPAC before the October 2014 product change), kind "ptws-legacy": "TSUNAMI WARNING IS
  (IN EFFECT|REMAINS IN EFFECT) FOR <a / b / c>" -> 2, "TSUNAMI WATCH ..." -> 1, information bulletin -> nothing.
  Each legacy bulletin states the complete warning and watch lists, so a country listed earlier and absent now is
  set to 0; a cancellation sets every earlier country (or the listed ones) to 0.
- US territories (TSUGUM / TIBGUM for Guam and CNMI, TSUPPG / TIBPPG for American Samoa): VTEC like Hawaii, mapped to
  countries GUAM + NORTHERN MARIANAS or AMERICAN SAMOA. For zones in those territories the domestic products take
  precedence over PTWS country lists when the event has any domestic product for that territory.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

# --------------------------------------------------------------------------------------------------------------------
# AFOS text handling
# --------------------------------------------------------------------------------------------------------------------

WMO_RE = re.compile(r"^(?P<ttaaii>[A-Z]{4}\d{2}) (?P<cccc>[A-Z]{4}) (?P<ddhhmm>\d{6})(?: [A-Z]{3})?\s*$")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}

# UTC offsets in hours for time-zone names used by PTWC and NTWC products.
TZ_OFFSETS = {
    "UTC": 0, "Z": 0, "GMT": 0,
    "HST": -10, "HAST": -10, "HAWAII STANDARD TIME": -10, "HAWAII-ALEUTIAN STANDARD TIME": -10,
    "CHST": 10, "CHAMORRO STANDARD TIME": 10,
    "SST": -11, "SAMOA STANDARD TIME": -11,
    "AKDT": -8, "ALASKA DAYLIGHT TIME": -8, "AKST": -9, "ALASKA STANDARD TIME": -9,
    "PDT": -7, "PACIFIC DAYLIGHT TIME": -7, "PST": -8, "PACIFIC STANDARD TIME": -8,
    "MDT": -6, "MST": -7, "CDT": -5, "CST": -6, "EDT": -4, "EST": -5, "AST": -4, "ATLANTIC STANDARD TIME": -4,
}


def split_afos(raw: str) -> list[dict]:
    """Split an AFOS text (one or more products) into products.

    Returns ``[{"wmo": "WEPA40 PHEB 292334", "wmo_time": "292334", "pil": "TSUPAC", "body": text}]`` where ``body``
    starts at the WMO header line (the AFOS sequence-number line is dropped), with control characters removed,
    trailing spaces stripped and line endings normalised.
    """
    text = _CTRL_RE.sub("", raw.replace("\r\n", "\n").replace("\r", "\n"))
    lines = [ln.rstrip() for ln in text.split("\n")]
    starts = [i for i, ln in enumerate(lines) if WMO_RE.match(ln)]
    out = []
    for k, i in enumerate(starts):
        j = starts[k + 1] if k + 1 < len(starts) else len(lines)
        block = lines[i:j]
        # drop a trailing AFOS sequence number that belongs to the next product
        while block and (not block[-1].strip() or re.fullmatch(r"\d{3}", block[-1].strip())):
            block.pop()
        m = WMO_RE.match(block[0])
        pil = block[1].strip() if len(block) > 1 and re.fullmatch(r"[A-Z0-9]{4,6}", block[1].strip()) else ""
        out.append({
            "wmo": f"{m['ttaaii']} {m['cccc']} {m['ddhhmm']}",
            "wmo_time": m["ddhhmm"],
            "pil": pil,
            "body": "\n".join(block) + "\n",
        })
    return out


def issue_time_from(prod: dict, entered_epoch: float) -> float:
    """Issue time (epoch s): the WMO header's DDHHMM resolved against the archive's entry time.

    Falls back to the archive's entry time if the header day is more than a day away from it.
    """
    dd, hh, mm = (int(prod["wmo_time"][i:i + 2]) for i in (0, 2, 4)) if prod.get("wmo_time") else (None,) * 3
    if dd is None:
        return float(entered_epoch)
    ent = datetime.fromtimestamp(entered_epoch, tz=UTC)
    best = None
    for dmonth in (-1, 0, 1):
        y, mth = ent.year, ent.month + dmonth
        if mth == 0:
            y, mth = y - 1, 12
        elif mth == 13:
            y, mth = y + 1, 1
        try:
            cand = datetime(y, mth, dd, hh, mm, tzinfo=UTC)
        except ValueError:
            continue
        if best is None or abs((cand - ent).total_seconds()) < abs((best - ent).total_seconds()):
            best = cand
    if best is None or abs((best - ent).total_seconds()) > 86400:
        return float(entered_epoch)
    return best.timestamp()


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.upper()).strip()


def _tz_offset(tz: str | None) -> int | None:
    if tz is None:
        return None
    return TZ_OFFSETS.get(re.sub(r"\s+", " ", tz.strip().upper()))


def _hhmm(s: str, ampm: str | None) -> tuple[int, int] | None:
    s = s.zfill(4)
    h, m = int(s[:2]), int(s[2:])
    if ampm:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ampm == "PM" else 0)
    if h > 23 or m > 59:
        return None
    return h, m


def _resolve(year: int | None, month: int, day: int, h: int, m: int, off: int, ref_epoch: float | None) -> float | None:
    years = [year] if year else []
    if not years:
        ref_year = datetime.fromtimestamp(ref_epoch or 0, tz=UTC).year
        years = [ref_year - 1, ref_year, ref_year + 1]
    best = None
    for y in years:
        try:
            t = (datetime(y, month, day, h, m, tzinfo=UTC) - timedelta(hours=off)).timestamp()
        except ValueError:
            continue
        if best is None or (ref_epoch is not None and abs(t - ref_epoch) < abs(best - ref_epoch)):
            best = t
    return best


_TZ_ALT = "|".join(sorted((re.escape(k) for k in TZ_OFFSETS), key=len, reverse=True))
# ORIGIN TIME - 0634Z 27 FEB 2010 | ORIGIN TIME 2325 UTC JUL 29 2025 | ORIGIN TIME - 0125 PM HST 29 JUL 2025 |
# ORIGIN TIME 1525 AKDT JUL 29 2025 | TIME - 2046 AKST MAR 10 2011
_ORIGIN_A = re.compile(
    r"\b(?:ORIGIN )?TIME\s*[-:]?\s*(\d{3,4})\s*(?:(Z)\b|(AM|PM)?\s*(" + _TZ_ALT + r"))\s+"
    r"(?:(\d{1,2})\s+([A-Z]{3})[A-Z]*|([A-Z]{3})[A-Z]*\s+(\d{1,2}))\s+(\d{4})")
# AT 425 PM PACIFIC DAYLIGHT TIME ON JULY 29 | AT 925 AM CHST ON WEDNESDAY JULY 30 2025 | AT 2325 UTC ON TUESDAY ...
_ORIGIN_B = re.compile(
    r"\bAT (\d{3,4})\s*(AM|PM)?\s*(" + _TZ_ALT + r")\s+ON\s+(?:[A-Z]+DAY\s+)?([A-Z]{3})[A-Z]*\.?\s+(\d{1,2})"
    r"(?:,?\s+(\d{4}))?")


def stated_origin(body: str, ref_epoch: float | None = None) -> float | None:
    """Earthquake origin time stated in a product (epoch s), or None if the product states none."""
    t = _norm(body)
    for m in _ORIGIN_A.finditer(t):
        hhmm, z, ampm, tz, d1, mon1, mon2, d2, year = m.groups()
        off = 0 if z else _tz_offset(tz)
        hm = _hhmm(hhmm, ampm)
        mon = MONTHS.get((mon1 or mon2 or "")[:3])
        day = int(d1 or d2)
        if off is None or hm is None or mon is None:
            continue
        r = _resolve(int(year), mon, day, hm[0], hm[1], off, ref_epoch)
        if r is not None:
            return r
    for m in _ORIGIN_B.finditer(t):
        hhmm, ampm, tz, mon, day, year = m.groups()
        off = _tz_offset(tz)
        hm = _hhmm(hhmm, ampm)
        mo = MONTHS.get(mon[:3])
        if off is None or hm is None or mo is None:
            continue
        r = _resolve(int(year) if year else None, mo, int(day), hm[0], hm[1], off, ref_epoch)
        if r is not None:
            return r
    return None


VTEC_RE = re.compile(
    r"/O\.(?P<action>[A-Z]{3})\.(?P<office>[A-Z]{4})\.(?P<phen>[A-Z]{2})\.(?P<sig>[A-Z])\.(?P<etn>\d{4})\."
    r"(?P<start>\d{6}T\d{4}Z)-(?P<end>\d{6}T\d{4}Z)/")


def vtec(body: str) -> list[dict]:
    """All P-VTEC strings in a product."""
    return [m.groupdict() for m in VTEC_RE.finditer(body)]


def message_number(body: str) -> int | None:
    m = re.search(r"(?:MESSAGE|BULLETIN|STATEMENT) NUMBER\s+0*(\d+)", body.upper())
    return int(m.group(1)) if m else None


def headline(body: str) -> str:
    """A one-line headline: the first '...X...' block, else the SUBJECT line, else the product-type line."""
    lines = body.split("\n")
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("...") and not re.fullmatch(r"\.+", s):
            parts = [s]
            j = i + 1
            while not parts[-1].rstrip().endswith("...") and j < len(lines) and lines[j].strip():
                parts.append(lines[j].strip())
                j += 1
            h = " ".join(parts).strip(". ").strip()
            if h and h not in ("SP",):
                return re.sub(r"\s+", " ", h)
    for ln in lines:
        m = re.match(r"\s*SUBJECT\s*-\s*(.+)", ln, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    for ln in lines:
        if re.search(r"(MESSAGE|BULLETIN|STATEMENT) NUMBER", ln, re.IGNORECASE):
            return re.sub(r"\s+", " ", ln.strip())
    return ""


# --------------------------------------------------------------------------------------------------------------------
# Redacting PTWC's own decisions from NTWC bulletins (contract section 3: no product PTWC released is shown)
# --------------------------------------------------------------------------------------------------------------------

PTWC_REDACTION = "[SENTENCE ON PTWC'S OWN PRODUCTS REMOVED FOR THIS EXERCISE]"
PTWC_NAME_RE = re.compile(r"PACIFIC\s+TSUNAMI\s+WARNING\s+CENTER|\bPTWC\b", re.IGNORECASE)
# The sentence's subject is PTWC: it begins with the centre's name (any spelling, optional "THE", "NOAA", "NWS").
_PTWC_SUBJECT_RE = re.compile(
    r"^\W*(?:THE\s+)?(?:NOAA\s+|NWS\s+)?(?:PACIFIC\s+TSUNAMI\s+WARNING\s+CENTER|PTWC)\b(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL)
# ...and the rest of it reports one of PTWC's products or a change to them: a product named by its level or kind
# (warning, watch, advisory, information statement, cancellation, final message, threat message) or an action on one
# (cancelled, continued, extended, expanded, upgraded, downgraded, ended, lifted, rescinded, closing its
# investigation). "WILL ISSUE MESSAGES FOR HAWAII ..." names neither and is kept.
_PTWC_ACTION_RE = re.compile(
    r"\b(?:WARNINGS?|WATCH(?:ES)?|ADVISOR(?:Y|IES)|CANCELL?ATIONS?|FINAL\s+(?:MESSAGE|BULLETIN|STATEMENT)S?"
    r"|INFORMATION\s+(?:STATEMENT|BULLETIN)S?|THREAT\s+MESSAGES?|CANCEL(?:L?ED|L?ING|S)?|CONTINU(?:E|ED|ES|ING)"
    r"|EXTEND(?:ED|ING|S)?|EXPAND(?:ED|ING|S)?|UPGRAD(?:E|ED|ES|ING)|DOWNGRAD(?:E|ED|ES|ING)|END(?:ED|ING|S)?"
    r"|LIFT(?:ED|ING|S)?|RESCIND(?:ED|ING|S)?|CLOS(?:E|ED|ES|ING)\s+(?:ITS|THEIR)\s+INVESTIGATION)\b",
    re.IGNORECASE)
_PARA_SPLIT_RE = re.compile(r"(\n[ \t]*\n)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[^.]\.)(\s+)")   # one period (not an ellipsis) followed by white space


def ptwc_action_sentence(sentence: str) -> bool:
    """True if this sentence (any line breaks) has PTWC as its subject and reports one of PTWC's products."""
    m = _PTWC_SUBJECT_RE.match(" ".join(sentence.split()))
    return bool(m) and bool(_PTWC_ACTION_RE.search(PTWC_NAME_RE.sub(" ", m.group("rest"))))


def bulletin_sentences(text: str) -> list[str]:
    """The sentences of a bulletin: paragraphs split at blank lines, then at a period followed by white space."""
    out = []
    for i, part in enumerate(_PARA_SPLIT_RE.split(text)):
        if i % 2 == 0:
            out.extend(p for p in _SENTENCE_SPLIT_RE.split(part)[::2] if p.strip())
    return out


def redact_ptwc_actions(text: str) -> tuple[str, int]:
    """Replace every sentence of an NTWC bulletin that states one of PTWC's own product decisions (for example "THE
    PACIFIC TSUNAMI WARNING CENTER ... HAS ISSUED A TSUNAMI WARNING FOR AREAS OF THE PACIFIC OUTSIDE ...") with
    PTWC_REDACTION. The agent plays PTWC, so the bulletins it reads must not tell it what PTWC decided (contract
    section 3). Sentences that only point readers to PTWC's messages ("... SHOULD REFER TO THE PACIFIC TSUNAMI WARNING
    CENTER MESSAGES ...", "... UNTIL THE PACIFIC TSUNAMI WARNING CENTER ISSUES A CANCELLATION ...") do not have PTWC as
    their subject and are kept. Everything else, line breaks included, is unchanged. Returns (text, sentences
    removed)."""
    parts = _PARA_SPLIT_RE.split(text)
    n = 0
    for i in range(0, len(parts), 2):
        if not PTWC_NAME_RE.search(parts[i]):
            continue
        pieces = _SENTENCE_SPLIT_RE.split(parts[i])
        for j in range(0, len(pieces), 2):
            p = pieces[j]
            if p.strip() and ptwc_action_sentence(p):
                pieces[j] = p[: len(p) - len(p.lstrip())] + PTWC_REDACTION + p[len(p.rstrip()):]
                n += 1
        parts[i] = "".join(pieces)
    return "".join(parts), n


# --------------------------------------------------------------------------------------------------------------------
# PTWC product parsing
# --------------------------------------------------------------------------------------------------------------------

HAWAII_ISLANDS = {
    "HAWAII": ("ISLAND OF HAWAII", "BIG ISLAND", "HAWAII ISLAND", "HAWAII COUNTY"),
    "MAUI": ("MAUI",),
    "MOLOKAI": ("MOLOKAI",),
    "LANAI": ("LANAI",),
    "KAHOOLAWE": ("KAHOOLAWE",),
    "OAHU": ("OAHU",),
    "KAUAI": ("KAUAI",),
    "NIIHAU": ("NIIHAU",),
}
TERRITORY_COUNTRIES = {"guam": ("GUAM", "NORTHERN MARIANAS"), "samoa": ("AMERICAN SAMOA",)}
SIG_LEVEL = {"W": 2, "Y": 1, "A": 0}
_PASSED_RE = re.compile(
    r"THREAT (?:FROM THIS EARTHQUAKE )?HAS (?:NOW )?(?:LARGELY |MOSTLY )?PASSED"
    r"|THERE IS NO LONGER A TSUNAMI THREAT"
    r"|NO TSUNAMI AMPLITUDES ABOVE 0\.3 METERS FOR ANY COAST")
_OVER3_RE = re.compile(
    r"(?:MORE|GREATER) THAN (?:3|THREE) METERS|(?:MORE|GREATER) THAN (?:10|TEN) FEET"
    r"|(?:UP TO|AS HIGH AS|EXCEEDING) (\d+(?:\.\d+)?) (FEET|FT|METERS|M)\b")


def kind_of(pil: str, body: str) -> str:
    p = pil.upper()
    if p.endswith("HWX"):
        return "hawaii"
    if p.endswith("GUM"):
        return "guam"
    if p.endswith("PPG"):
        return "samoa"
    if p.endswith("PAC"):
        t = _norm(body)
        if "TSUNAMI BULLETIN NUMBER" in t or "TSUNAMI INFORMATION BULLETIN" in t or "PACIFIC TSUNAMI WARNING CENTER/NOAA/NWS" in t:
            return "ptws-legacy"
        return "ptws"
    return "other"


def _vtec_state(body: str, office: str = "PHEB") -> tuple[int | None, bool, list[dict]]:
    """(level, watch, vtec) from TS VTEC lines: level None if the product has no TS VTEC."""
    v = [x for x in vtec(body) if x["phen"] == "TS" and x["office"] == office]
    if not v:
        return None, False, v
    active = {x["sig"] for x in v if x["action"] not in ("CAN", "EXP")}
    if not active:
        return 0, False, v
    if "W" in active:
        return 2, False, v
    if "Y" in active:
        return 1, False, v
    return 0, True, v


def _text_alert_state(body: str) -> tuple[int, bool]:
    """Domestic product level from text alone (used when there is no VTEC)."""
    t = _norm(body)
    if re.search(r"INFORMATION STATEMENT", t) and not re.search(r"TSUNAMI (WARNING|ADVISORY|WATCH) (IS|CONTINUES|REMAINS)", t):
        return 0, False
    ended = re.search(r"(CANCEL+ED|IS ENDED|HAS ENDED|NO LONGER IN EFFECT|IS NOW OVER)", t)
    for name, lvl, watch in (("WARNING", 2, False), ("ADVISORY", 1, False), ("WATCH", 0, True)):
        if re.search(rf"TSUNAMI {name} (IS ISSUED|IS NOW IN EFFECT|IS IN EFFECT|CONTINUES|REMAINS)", t):
            return lvl, watch
    if ended:
        return 0, False
    return 0, False


def _forecasts_over_3m(body: str) -> bool:
    """True if a sentence forecasts heights over 3 m (not an observation)."""
    for sent in re.split(r"(?<=\.)\s", _norm(body)):
        if not re.search(r"FORECAST|EXPECTED|POSSIBLE|COULD|MAY REACH", sent):
            continue
        if re.search(r"OBSERVED|MEASURED|RECORDED|REPORTED", sent):
            continue
        for m in _OVER3_RE.finditer(sent):
            if m.group(1) is None:
                return True
            val = float(m.group(1))
            unit = m.group(2)
            metres = val * 0.3048 if unit in ("FEET", "FT") else val
            if metres > 3.0:
                return True
    return False


def _islands(body: str) -> list[str] | str:
    """Islands named in the in-effect statement, or 'statewide'."""
    t = _norm(body)
    stmts = re.findall(r"TSUNAMI (?:WARNING|ADVISORY|WATCH)[^.]{0,40}? FOR ([^.]{0,200})\.", t)
    if not stmts or any("STATE OF HAWAII" in s or "ALL ISLANDS" in s for s in stmts):
        return "statewide"
    found = []
    for s in stmts:
        for isl, names in HAWAII_ISLANDS.items():
            if any(re.search(rf"\b{re.escape(n)}\b", s) for n in names) and isl not in found:
                found.append(isl)
    return found or "statewide"


# Country names as PTWC writes them in PTWS messages and legacy bulletins (canonical forms, see canon_country).
KNOWN_COUNTRIES = frozenset("""
AMERICAN SAMOA|ANTARCTICA|AUSTRALIA|BRUNEI|CANADA|CHILE|CHINA|CHUUK|COLOMBIA|COOK ISLANDS|COSTA RICA|DPR OF KOREA|ECUADOR|
EL SALVADOR|FIJI|FRENCH POLYNESIA|GUAM|GUATEMALA|HAWAII|HONDURAS|HOWLAND AND BAKER|INDONESIA|JAPAN|JARVIS ISLAND|
JOHNSTON ATOLL|KERMADEC ISLANDS|KIRIBATI|KOSRAE|MALAYSIA|MARCUS ISLAND|MARSHALL ISLANDS|MEXICO|MICRONESIA|
MIDWAY ISLAND|NAURU|NEW CALEDONIA|NEW ZEALAND|NICARAGUA|NIUE|NORTHERN MARIANAS|NORTHWESTERN HAWAIIAN ISLANDS|PALAU|
PALMYRA ISLAND|PANAMA|PAPUA NEW GUINEA|PERU|PHILIPPINES|PITCAIRN ISLANDS|POHNPEI|REPUBLIC OF KOREA|RUSSIA|SAMOA|
SINGAPORE|SOLOMON ISLANDS|TAIWAN|THAILAND|TIMOR-LESTE|TOKELAU|TONGA|TUVALU|UNITED STATES|VANUATU|VIETNAM|
WAKE ISLAND|WALLIS AND FUTUNA|YAP""".replace("\n", "").split("|"))


# Names PTWC ran together without even a space. Santa Cruz Islands 2013 bulletins 6 and 8 list "CHUUKJARVIS ISLAND";
# their forecast-point tables list CHUUK and JARVIS ISLAND separately.
_RUN_TOGETHER = {"CHUUKJARVIS ISLAND": ["CHUUK", "JARVIS ISLAND"]}


def _segment(name: str) -> list[str]:
    """Split a name that PTWC ran together without a separator (e.g. 'COLOMBIA COSTA RICA') into known names."""
    if canon_country(name) in KNOWN_COUNTRIES:
        return [name]
    if name in _RUN_TOGETHER:
        return list(_RUN_TOGETHER[name])
    words = name.split()
    n = len(words)
    best: list[list[str] | None] = [None] * (n + 1)
    best[0] = []
    for i in range(n):
        if best[i] is None:
            continue
        for j in range(i + 1, n + 1):
            cand = " ".join(words[i:j])
            if canon_country(cand) in KNOWN_COUNTRIES and (best[j] is None or len(best[j]) > len(best[i]) + 1):
                best[j] = best[i] + [cand]
    return best[n] if best[n] and len(best[n]) > 1 else [name]


def _split_countries(s: str) -> list[str]:
    s = _norm(s).rstrip(". ")
    s = re.sub(r"\.{2,}", ",", s)
    parts = re.split(r"\s*(?:,|/)\s*|\s+AND\s+(?=[A-Z])", s)
    out = []
    for p in parts:
        p = re.sub(r"^AND\s+", "", p.strip(" .,;")).strip()
        if p and not re.search(r"\d", p) and len(p) <= 60:
            out.append(p)
    # Re-join names PTWC writes with an inner AND (e.g. "HOWLAND AND BAKER", "WALLIS AND FUTUNA").
    joined: list[str] = []
    for p in out:
        if joined and (joined[-1], p) in (("HOWLAND", "BAKER"), ("WALLIS", "FUTUNA")):
            joined[-1] = f"{joined[-1]} AND {p}"
        else:
            joined.append(p)
    final: list[str] = []
    for p in joined:
        final.extend(_segment(p))
    return final


_CAT_PATTERNS = (
    (re.compile(r"(?:MORE|GREATER) THAN 3 METERS"), 3, None),
    (re.compile(r"\b1 TO 3 METERS"), 2, None),
    (re.compile(r"0\.3 TO 1 METERS?"), 1, None),
    (re.compile(r"LESS THAN 0\.3 METERS"), 0, None),
    (re.compile(r"HAZARDOUS TSUNAMI WAVES.*POSSIBLE"), 2, "unquantified"),
)


def _ptws_threat(body: str) -> tuple[dict[str, int], list[str], bool]:
    """(countries -> level, flags, passed) for a modern PTWS threat message."""
    m = re.search(r"TSUNAMI THREAT FORECAST[^\n]*\n-+\n(.*?)\n(?=[A-Z][A-Z /-]+\n-{5,})", body, re.DOTALL)
    section = m.group(1) if m else ""
    countries: dict[str, int] = {}
    flags: list[str] = []
    for bullet in re.split(r"\n\s*\*\s+", "\n" + section):
        b = _norm(bullet)
        if not b:
            continue
        for rx, lvl, flag in _CAT_PATTERNS:
            if rx.search(b):
                cm = re.search(r"COASTS? OF (.+)$", b)
                if not cm:
                    break
                for c in _split_countries(cm.group(1)):
                    countries[c] = max(countries.get(c, -1), lvl)
                if flag and flag not in flags:
                    flags.append(flag)
                break
    passed = bool(_PASSED_RE.search(_norm(section or body)))
    return countries, flags, passed


_LEGACY_PROSE = re.compile(
    r"(THIS BULLETIN|FOR ALL OTHER|AN EARTHQUAKE|A TSUNAMI|THE TSUNAMI|BULLETINS|MEASUREMENTS|ESTIMATED|EVALUATION"
    r"|\.\.\.|ORIGIN TIME|IT IS NOT KNOWN)")


def _legacy_lists(body: str) -> tuple[dict[str, int], bool, list[str] | None]:
    """(countries -> level, cancellation, cancelled_for) for a legacy PTWC bulletin."""
    lines = body.split("\n")
    countries: dict[str, int] = {}
    cancelled_for: list[str] | None = None

    def grab(i: int, tail: str) -> list[str]:
        items = tail.strip()
        if not items or items.startswith("..."):
            items = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            while j < len(lines) and lines[j].strip() and not _LEGACY_PROSE.match(lines[j].strip()):
                # a line that does not end with "/" continues the same name on the next line
                sep = " / " if (not items or items.rstrip().endswith("/")) else " "
                items += sep + lines[j].strip()
                j += 1
        return _split_countries(items.strip(" ./")) if items else []

    for i, ln in enumerate(lines):
        u = ln.upper()
        m = re.search(r"TSUNAMI (WARNING|WATCH) (?:IS|REMAINS) (?:NOW )?IN EFFECT FOR\s*(.*)$", u)
        if m:
            lvl = 2 if m.group(1) == "WARNING" else 1
            tail = m.group(2).rstrip(" .")
            for c in grab(i, tail.rstrip(".")):
                countries[c] = max(countries.get(c, -1), lvl)
            continue
        m = re.search(r"(?:IS NOW CANCEL+ED|IS CANCEL+ED) FOR\s*(.*)$", u)
        if m:
            tail = m.group(1).strip(" .")
            if tail.startswith(("ALL COUNTRIES", "ALL AREAS")):
                cancelled_for = []
            else:
                cancelled_for = (cancelled_for or []) + grab(i, tail)
    t = _norm(body)
    cancellation = bool(re.search(r"\.\.\. ?TSUNAMI (WARNING |WATCH |WARNING AND WATCH )?CANCEL+ATION", t)) or (
        cancelled_for == [])
    return countries, cancellation, cancelled_for


def parse_ptwc_product(body: str, pil: str = "", wmo: str = "") -> dict:
    """Parse one PTWC product into the operator_raw.json record (issue time and ids are added by the caller)."""
    kind = kind_of(pil, body)
    rec: dict = {
        "pil": pil,
        "wmo": wmo,
        "kind": kind,
        "message_number": message_number(body),
        "headline": headline(body),
        "hawaii": None,
        "territory": None,
        "countries": {},
        "flags": [],
        "passed": False,
        "cancellation": False,
        "info": False,
        "vtec": [],
    }
    t = _norm(body)
    if kind in ("hawaii", "guam", "samoa"):
        level, watch, v = _vtec_state(body)
        rec["vtec"] = [f"{x['action']}.{x['phen']}.{x['sig']}.{x['etn']}" for x in v]
        if level is None:
            level, watch = _text_alert_state(body)
            rec["flags"].append("no-vtec")
            rec["info"] = "INFORMATION STATEMENT" in t
        else:
            txt_level, txt_watch = _text_alert_state(body)
            if (txt_level, txt_watch) != (level, watch):
                rec["flags"].append(f"text-level-{txt_level}{'-watch' if txt_watch else ''}")
        if level == 2 and _forecasts_over_3m(body):
            level = 3
            rec["flags"].append("over-3m")
        rec["cancellation"] = bool(v) and all(x["action"] in ("CAN", "EXP") for x in v)
        if kind == "hawaii":
            rec["hawaii"] = {"level": level, "islands": _islands(body), "watch": watch}
        else:
            rec["territory"] = {"level": level, "watch": watch}
            rec["countries"] = {c: level for c in TERRITORY_COUNTRIES[kind]}
    elif kind == "ptws":
        if "INFORMATION STATEMENT" in t and "TSUNAMI THREAT FORECAST" not in t:
            rec["info"] = True
        countries, flags, passed = _ptws_threat(body)
        rec["countries"], rec["flags"], rec["passed"] = countries, flags, passed
        rec["cancellation"] = passed and "FINAL" in rec["headline"].upper()
    elif kind == "ptws-legacy":
        if "TSUNAMI INFORMATION BULLETIN" in t:
            rec["info"] = True
        countries, cancellation, cancelled_for = _legacy_lists(body)
        rec["countries"] = countries
        rec["cancellation"] = cancellation
        if cancelled_for:
            for c in cancelled_for:
                rec["countries"].setdefault(c, 0)
            rec["flags"].append("cancelled-for-listed")
    return rec


def apply_threat_passed(products: list[dict]) -> None:
    """In place, over one event's PTWC products sorted by issue time, add the levels later messages imply.

    - Modern PTWS: a message that says the threat has passed sets every country an earlier PTWS message mentioned to 0.
    - Legacy PTWS: every bulletin restates the full warning/watch lists, so a country listed in an earlier legacy
      bulletin and absent now is set to 0; a cancellation sets all earlier countries to 0.
    Implied entries are listed in ``implied_zero``.
    """
    seen_modern: set[str] = set()
    seen_legacy: set[str] = set()
    for p in products:
        implied: list[str] = []
        if p["kind"] == "ptws":
            if p.get("passed"):
                for c in sorted(seen_modern):
                    if c not in p["countries"]:
                        p["countries"][c] = 0
                        implied.append(c)
            seen_modern.update(p["countries"])
        elif p["kind"] == "ptws-legacy" and not p.get("info"):
            for c in sorted(seen_legacy):
                if c not in p["countries"]:
                    p["countries"][c] = 0
                    implied.append(c)
            seen_legacy.update(p["countries"])
        if implied:
            p["implied_zero"] = implied


# --------------------------------------------------------------------------------------------------------------------
# Zone mapping (reference R5)
# --------------------------------------------------------------------------------------------------------------------

COUNTRY_ALIASES = {
    "CNMI": "NORTHERN MARIANAS",
    "NORTHERN MARIANA ISLANDS": "NORTHERN MARIANAS",
    "NORTHERN MARIANA IS": "NORTHERN MARIANAS",
    "N MARIANAS": "NORTHERN MARIANAS",
    "MARIANAS": "NORTHERN MARIANAS",
    "AMER SAMOA": "AMERICAN SAMOA",
    "FR POLYNESIA": "FRENCH POLYNESIA",
    "N ZEALAND": "NEW ZEALAND",
    "PNG": "PAPUA NEW GUINEA",
    "PAPUA NEW GUINE": "PAPUA NEW GUINEA",
    "SOLOMON IS": "SOLOMON ISLANDS",
    "SOLOMONS": "SOLOMON ISLANDS",
    "RUSSIAN FEDERATION": "RUSSIA",
    "MARSHALL IS": "MARSHALL ISLANDS",
    "COOK IS": "COOK ISLANDS",
    "KERMADEC IS": "KERMADEC ISLANDS",
    "PITCAIRN IS": "PITCAIRN ISLANDS",
    "PITCAIRN": "PITCAIRN ISLANDS",
    "WAKE IS": "WAKE ISLAND",
    "MIDWAY IS": "MIDWAY ISLAND",
    "MARCUS IS": "MARCUS ISLAND",
    "MINAMITORISHIMA": "MARCUS ISLAND",      # legacy bulletins (2013) use the Japanese name of Marcus Island
    "MINAMI-TORISHIMA": "MARCUS ISLAND",
    "JOHNSTON IS": "JOHNSTON ATOLL",
    "JOHNSTON ISLAND": "JOHNSTON ATOLL",
    "JARVIS IS": "JARVIS ISLAND",
    "PALMYRA IS": "PALMYRA ISLAND",
    "HOWLAND-BAKER": "HOWLAND AND BAKER",
    "HOWLAND BAKER": "HOWLAND AND BAKER",
    "WALLIS-FUTUNA": "WALLIS AND FUTUNA",
    "NEW CALEDONIA (FRANCE)": "NEW CALEDONIA",
    "REP OF KOREA": "REPUBLIC OF KOREA",
    "SOUTH KOREA": "REPUBLIC OF KOREA",
    "NORTH KOREA": "DPR OF KOREA",
    "DPR KOREA": "DPR OF KOREA",
    "FEDERATED STATES OF MICRONESIA": "MICRONESIA",
    "FSM": "MICRONESIA",
    "NW HAWAIIAN ISLANDS": "NORTHWESTERN HAWAIIAN ISLANDS",
    "NW HAWAIIAN IS": "NORTHWESTERN HAWAIIAN ISLANDS",
    "BELAU": "PALAU",
    "CHINESE TAIPEI": "TAIWAN",
    "HOWLAND-BAKER IS": "HOWLAND AND BAKER",
}


def canon_country(name: str | None) -> str:
    """Canonical upper-case country key, tolerant of PTWC's spelling variants."""
    if not name:
        return ""
    s = name.upper().strip()
    for pre in ("USA-", "US-", "U.S.-"):
        s = s.removeprefix(pre)
    s = re.sub(r"[.]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;")
    return COUNTRY_ALIASES.get(s, s)


def _zone_island(zone: dict) -> str | None:
    if zone.get("island"):
        return str(zone["island"]).upper().replace("BIG ISLAND", "HAWAII")
    hay = " ".join(str(zone.get(k, "")) for k in ("name", "zone_id")).upper()
    for isl, names in HAWAII_ISLANDS.items():
        if isl == "HAWAII":
            if re.search(r"HAWAII ISLAND|ISLAND OF HAWAII|BIG ISLAND|HAWAII COUNTY|\bHILO\b|KONA|KAWAIHAE", hay):
                return "HAWAII"
            continue
        if any(re.search(rf"\b{n}\b", hay) for n in names):
            return isl
    return None


def operator_levels(raw: dict, zones: list[dict]) -> dict:
    """Map operator_raw.json (PTWC's parsed products) to zone levels: the contract's operator.json.

    Hawaii products set zones with region "hawaii" (all of them, or the named islands). Country levels set zones whose
    ``country`` or ``ptwc_coast`` matches (case-insensitive, spelling variants tolerated). For zones in Guam/CNMI or
    American Samoa, the territory's domestic products take precedence over PTWS country lists if the event has any.
    Products that set no zone are dropped.
    """
    prods = sorted(raw.get("products", []), key=lambda p: (p["issued_utc"], p.get("pil", "")))
    domestic = {c for p in prods if p.get("kind") in TERRITORY_COUNTRIES for c in TERRITORY_COUNTRIES[p["kind"]]}
    hawaii_zones = [z for z in zones if str(z.get("region", "")).lower() == "hawaii"]
    intl_zones = [z for z in zones if str(z.get("region", "")).lower() != "hawaii"]
    zone_keys = {z["zone_id"]: {canon_country(z.get("country")), canon_country(z.get("ptwc_coast"))} - {""}
                 for z in intl_zones}
    out = []
    for p in prods:
        levels: dict[str, int] = {}
        kind = p.get("kind")
        if kind == "hawaii":
            h = p.get("hawaii") or {}
            if h.get("level") is not None:
                isl = h.get("islands", "statewide")
                for z in hawaii_zones:
                    if isl == "statewide" or _zone_island(z) in set(isl):
                        levels[z["zone_id"]] = int(h["level"])
        else:
            pc = {canon_country(c): int(lv) for c, lv in (p.get("countries") or {}).items()}
            for z in intl_zones:
                keys = zone_keys[z["zone_id"]]
                if kind in ("ptws", "ptws-legacy") and keys & domestic:
                    continue
                hits = [pc[k] for k in keys if k in pc]
                if hits:
                    levels[z["zone_id"]] = max(hits)
        if levels:
            out.append({
                "issued_utc": p["issued_utc"],
                "pil": p.get("pil", ""),
                "kind": "hawaii" if kind == "hawaii" else "ptws",
                "subkind": kind,
                "levels": dict(sorted(levels.items())),
                "headline": p.get("headline", ""),
            })
    return {"products": out}
