"""Protocol HO-2: the test data stay out of calibration, the model side reads no survey outcome, the run needs the
maintainer's go, and the table extractor works on a synthetic workbook with the published layout (fake numbers)."""

import builtins
import io
import zipfile
from pathlib import Path

import pytest

from tsunamisim_v3 import behaviour as B
from tsunamisim_v3 import calibrate as C
from tsunamisim_v3 import ho2 as H

ROOT = Path(__file__).resolve().parents[1]


def test_calibration_refuses_ho2_material():
    for p in (H.TABLES, H.REPORT, H.SCENARIO, ROOT / "data/v3/heldout/ho2/anything.json"):
        with pytest.raises(PermissionError):
            C.read_json(p)


def test_ho2_test_files_match_their_pins():
    assert H._sha(H.TABLES) == H.TABLES_SHA256
    assert H._sha(H.REPORT) == H.REPORT_SHA256


def test_v3b1_calibration_never_opens_test_material(monkeypatch):
    opened = []
    real_open = builtins.open
    real_read_text, real_read_bytes = Path.read_text, Path.read_bytes

    def spy_open(f, *a, **k):
        opened.append(str(f))
        return real_open(f, *a, **k)

    def spy_text(self, *a, **k):
        opened.append(str(self))
        return real_read_text(self, *a, **k)

    def spy_bytes(self, *a, **k):
        opened.append(str(self))
        return real_read_bytes(self, *a, **k)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(Path, "read_text", spy_text)
    monkeypatch.setattr(Path, "read_bytes", spy_bytes)
    start = B.Params.from_json(C.read_json(B.PARAMS_PATH)["params"])
    p, rep = C.calibrate(n=3000, maxiter=10, model="v3b-1", queue="point", start=start)
    assert opened
    assert all("heldout" not in s and "ho2" not in s and "kamchatka2025" not in s for s in opened), opened
    assert p.order_rule == "municipal-1" and p.order_receipt[2] <= p.reach[2]
    assert "sampling_gate" in rep


def test_model_side_reads_no_survey_outcome(monkeypatch):
    opened = []
    real_read_text, real_read_bytes = Path.read_text, Path.read_bytes
    real_zip = zipfile.ZipFile

    def spy_text(self, *a, **k):
        opened.append(str(self))
        return real_read_text(self, *a, **k)

    def spy_bytes(self, *a, **k):
        opened.append(str(self))
        return real_read_bytes(self, *a, **k)

    def spy_zip(f, *a, **k):
        opened.append(str(f))
        return real_zip(f, *a, **k)

    monkeypatch.setattr(Path, "read_text", spy_text)
    monkeypatch.setattr(Path, "read_bytes", spy_bytes)
    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    st = H.model_stats(B.load_params(B.PARAMS_PATH), n_per_zone=3000, seed=1)
    assert not any("heldout" in s for s in opened), opened
    for k in H.GATE:
        assert 0.0 <= st[k] <= 1.0
    assert st["true_edge_min"] == 12.5


def test_run_refuses_without_go():
    with pytest.raises(PermissionError):
        H.run_protocol("")


def test_run_refuses_any_but_the_frozen_inputs(tmp_path, monkeypatch):
    """The parameters and scenario named in docs/v3/ho2.md are frozen; another file stops the run before the test
    tables are opened."""
    opened = []
    monkeypatch.setattr(H, "extract_observed", lambda *a, **k: opened.append(1))
    other = tmp_path / "params.json"
    other.write_text(B.PARAMS_V3B1_PATH.read_text() + " ")
    with pytest.raises(ValueError, match="frozen"):
        H.run_protocol("go", params_path=other)
    with pytest.raises(ValueError, match="frozen"):
        H.run_protocol("go", expected_params_sha="0" * 64)
    assert not opened
    if B.PARAMS_V3B1_PATH.exists():
        assert H._sha(B.PARAMS_V3B1_PATH) == H.PARAMS_SHA256
    assert H._sha(H.SCENARIO) == H.SCENARIO_SHA256
    assert H.PARAMS_SHA256 in (ROOT / "docs/v3/ho2.md").read_text()


def _xlsx(path: Path, rows: dict[int, dict[str, object]]) -> None:
    """A minimal one-sheet workbook with shared strings."""
    strings: list[str] = []
    sheet_rows = []
    for r in sorted(rows):
        cells = []
        for col, val in sorted(rows[r].items()):
            ref = f"{col}{r}"
            if isinstance(val, str):
                if val not in strings:
                    strings.append(val)
                cells.append(f'<c r="{ref}" t="s"><v>{strings.index(val)}</v></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
        sheet_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sst = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst {ns} count="{len(strings)}">{sst}</sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>')


def _layout(n_ev=100, car=60, bins=(40, 20, 10, 5, 3, 2, 2, 1, 1, 1), forgot=15, cong=30, base=332):
    tt_labels = ["０～１０分", "１１～２０分", "２１～３０分", "３１～４０分", "４１～５０分", "５１～６０分", "６１～１２０分",
                 "１２１～１８０分", "１８１～２４０分", "２４１分以上"]
    cols = "DEFGHIJKLM"
    rows = {
        68: {"A": "問３．あなたは１２月８日に、津波に備えて避難をしましたか。"},
        69: {"C": "回答数", "D": "避難した", "E": "避難しなかった"},
        70: {"A": "　", "C": base, "D": n_ev, "E": base - n_ev},
        71: {"C": 100.0, "D": 100.0 * n_ev / base, "E": 100.0 * (base - n_ev) / base},
        74: {"A": "問３－１．あなたはいつ避難を開始しましたか。"},
        75: {"C": "回答数", "D": "8日23時20分～29分"},
        76: {"A": "　", "C": n_ev, "D": n_ev},
        86: {"A": "問３－３．あなたは、どのような手段で避難しましたか。"},
        87: {"C": "回答数", "D": "徒歩", "E": "自動車", "F": "オートバイ・自転車", "G": "その他"},
        88: {"A": "　", "C": n_ev, "D": n_ev - car - 5, "E": car, "F": 3, "G": 2},
        105: {"A": "問３－４．避難先にたどり着くまでどれぐらいかかりましたか。"},
        106: {"C": "回答数", **dict(zip(cols, tt_labels, strict=True)), "N": "時間は覚えてない"},
        107: {"A": "　", "C": n_ev, **dict(zip(cols, bins, strict=True)), "N": forgot},
        111: {"A": "問３－５．避難の際に渋滞は発生していましたか。"},
        112: {"C": "回答数", "D": "渋滞が発生していた", "E": "渋滞は発生していなかった"},
        113: {"A": "　", "C": n_ev, "D": cong, "E": n_ev - cong},
    }
    return rows


def test_extractor_on_synthetic_layout(tmp_path):
    path = tmp_path / "t.xlsx"
    _xlsx(path, _layout())
    obs = H.extract_observed(path)
    assert obs["S1_evacuated"] == {"count": 100.0, "n": 332.0, "share": 100 / 332}
    assert obs["S2_car_share_of_evacuees"]["share"] == pytest.approx(0.6)
    assert obs["S3_within_10_min"]["count"] == 40 and obs["S3_within_10_min"]["n"] == 85
    assert obs["S4_congestion_of_evacuees"]["share"] == pytest.approx(0.3)


def test_extractor_rejects_a_changed_layout(tmp_path):
    path = tmp_path / "bad.xlsx"
    _xlsx(path, _layout(base=331))
    with pytest.raises(ValueError):
        H.extract_observed(path)
    rows = _layout()
    rows[106]["D"] = "０～１５分"
    _xlsx(path, rows)
    with pytest.raises(ValueError):
        H.extract_observed(path)
