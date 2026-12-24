"""V3 M2: grid squares, tiles, the exposure build's parts, roads that leave a zone, and the pinned build's gates."""
import json
import struct
import zipfile
import zlib

import numpy as np
import pytest

from tsunamisim_v3 import exposure as X
from tsunamisim_v3 import geo, roads


def _png(rgba: np.ndarray, filters: list[int]) -> bytes:
    """A colour-type-6 PNG with the given filter per row (reference encoder for the decoder test)."""
    h, w, _ = rgba.shape
    raw, prev = b"", np.zeros(w * 4, np.int32)
    for r in range(h):
        line = rgba[r].reshape(-1).astype(np.int32)
        f = filters[r % len(filters)]
        out = np.zeros_like(line)
        for i in range(len(line)):
            a = line[i - 4] if i >= 4 else 0
            b = prev[i]
            c = prev[i - 4] if i >= 4 else 0
            if f == 0:
                pr = 0
            elif f == 1:
                pr = a
            elif f == 2:
                pr = b
            elif f == 3:
                pr = (a + b) // 2
            else:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            out[i] = (line[i] - pr) % 256
        raw += bytes([f]) + out.astype(np.uint8).tobytes()
        prev = line

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_png_decoder_handles_every_filter():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (6, 5, 4), dtype=np.uint8)
    assert np.array_equal(geo.decode_png(_png(img, [0, 1, 2, 3, 4])), img)


def test_mesh_codes_round_trip():
    assert geo.mesh_bbox("5841") == pytest.approx((5841 // 100 / 1.5, 141.0, 5841 // 100 / 1.5 + 2 / 3, 142.0))
    lat0, lon0, lat1, lon1 = geo.mesh_bbox("584100004")
    assert lat1 - lat0 == pytest.approx(1 / 240) and lon1 - lon0 == pytest.approx(1 / 160)
    rng = np.random.default_rng(2)
    lat, lon = rng.uniform(31, 45, 500), rng.uniform(129, 146, 500)
    for la, lo, code in zip(lat, lon, roads.mesh_code(lat, lon)):
        a, b, c, d = geo.mesh_bbox(code)
        assert a <= la < c and b <= lo < d


def test_dbf_reader_and_point_in_polygon(tmp_path):
    fields = [("POP20", 6), ("UR20", 1)]
    recs = [("    12", "U"), ("     0", "R")]
    hdr = struct.pack("<BBBBIHH20x", 3, 126, 1, 1, len(recs), 32 + 32 * len(fields) + 1, 1 + sum(n for _, n in fields))
    body = b"".join(name.encode().ljust(11, b"\0") + b"C" + b"\0" * 4 + bytes([n]) + b"\0" * 15 for name, n in fields)
    rows = b"".join(b" " + "".join(v).encode() for v in recs)
    (tmp_path / "t.dbf").write_bytes(hdr + body + b"\r" + rows + b"\x1a")
    assert geo.read_dbf(tmp_path / "t.dbf") == {"POP20": ["12", "0"], "UR20": ["U", "R"]}
    outer = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], float)
    hole = np.array([[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]], float)
    lat, lon = np.array([0.5, 2.0, 5.0]), np.array([0.5, 2.0, 2.0])
    assert geo.points_in_rings(lat, lon, [outer, hole]).tolist() == [True, False, False]


def test_mesh_file_reader(tmp_path):
    text = ("KEY_CODE,HTKSYORI,HTKSAKI,GASSAN,T001141001,T001141002\n,,,,　人口（総数）,男\n"
            "584100001,2,584100003,,14,*\n584100003,1,,584100001,12,7\n")
    p = tmp_path / "m.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("tblT001141H5841.txt", text.encode("cp932"))
    codes, pop, bad = X.read_mesh_zip(p)
    assert codes == ["584100001", "584100003"] and pop.tolist() == [14, 12] and bad == 0


def test_cell_inundation_and_distance(tmp_path):
    code = "584100004"
    lat0, lon0, lat1, lon1 = geo.mesh_bbox(code)
    x, y = geo.global_px((lat0 + lat1) / 2, (lon0 + lon1) / 2, X.TILE_Z)
    tx, ty = int(x // 256), int(y // 256)
    img = np.zeros((256, 256, 4), np.uint8)
    img[:, :128] = (255, 216, 192, 255)  # west half 1-3 m
    tz = tmp_path / "t.zip"
    with zipfile.ZipFile(tz, "w") as z:
        z.writestr(f"12/{tx}/{ty}.png", _png(img, [0]))
        z.writestr("status.tsv", f"12\t{tx}\t{ty}\t200\n")
    lz = tmp_path / "l.zip"
    with zipfile.ZipFile(lz, "w") as z:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                z.writestr(f"12/{tx + dx}/{ty + dy}.land", np.packbits(np.ones(65536, bool)).tobytes())
    tiles = X.Tiles(tz, lz)
    rect = X.cell_pixel_rects([code])
    counts, dists = X.cell_inundation(tiles, rect)
    wet = counts[0, 1:].sum() / counts[0].sum()
    cx = (rect[0, 0] + rect[0, 1]) / 2 - tx * 256
    expect = np.clip((128 - (np.arange(rect[0, 0], rect[0, 1]) - tx * 256)) / (rect[0, 1] - rect[0, 0]), 0, 1).mean()
    assert wet == pytest.approx(expect, abs=1e-9)
    assert counts[0, 4] == counts[0, 1:].sum()
    if cx < 128:
        assert len(dists[0]) == counts[0, 1:].sum() and dists[0].min() > 0


def test_lanes_out_rules():
    assert roads.lanes_out("primary", None, None, True) == 1.0
    assert roads.lanes_out("primary", "4", None, False) == 2.0
    assert roads.lanes_out("secondary", "2", "yes", True) == 2.0
    assert roads.lanes_out("secondary", "2", "yes", False) == 0.0
    assert roads.lanes_out("secondary", None, "-1", False) == 1.0
    assert roads.lanes_out("motorway", None, None, True) == 2.0
    assert roads.lanes_out("motorway", None, None, False) == 0.0


def test_crossings_find_zone_exits():
    ways = [[1, "primary", None, None, [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]],
            [2, "residential", None, "yes", [[5.0, 2.0], [5.0, 0.5]]]]
    cr = roads.crossings(ways, lambda la, lo: la < 1.5, lambda la, lo: np.ones(len(la), bool))
    assert [(c["way"], c["forward"]) for c in cr] == [(1, True), (2, False)]
    assert cr[0]["in"] == [1.0, 0.0] and cr[0]["out"] == [2.0, 0.0]


def test_zone_covariates_shift_the_simulation():
    from tsunamisim_v3 import behaviour as B
    z = B.Zone(name="z", weight=1.0, products=((3.0, 2), (240.0, 1), (1440.0, 0)), shaking=True)
    p = B.load_params(B.PARAMS_PATH)
    with pytest.raises(ValueError):
        B.Zone(name="z", weight=1.0, products=((3.0, 2),), t_clear_factor=0.0)
    obj = {"zones": [{"name": "z", "weight": 1, "products": [[3.0, 2]], "car_shift": 0.5, "dist_shift": -0.2,
                      "t_clear_factor": 2.0}]}
    zz = B.zones_from_json(obj)[0]
    assert (zz.car_shift, zz.dist_shift, zz.t_clear_factor) == (0.5, -0.2, 2.0)
    assert B.simulate([z], p, 2000, 1).evac.sum() > 0


@pytest.mark.skipif(not X.OUT_PATH.exists(), reason="exposure build not present")
def test_pinned_exposure_build():
    obj = X.load()
    g = obj["population_gate"]
    assert g["japan"]["national_mesh_sum"] == X.JAPAN_TOTAL_2020 and g["japan"]["pass_national"]
    assert g["hawaii"]["pass"]
    for name, sha in obj["sources_sha256"].items():
        if isinstance(sha, str):
            assert X._sha(X.SRC / X.FILES[name]) == sha, name
    ref = obj["covariates"][X.JP_REF]
    assert ref == {"car_shift": 0.0, "dist_shift": 0.0, "t_clear_factor": 1.0}
    assert X.zone_covariates("ho2_aomori2025") == ref
    for zid in ("JP-SANRIKU", "JP-KII", "HI-HONOLULU"):
        assert set(obj["covariates"][zid]) == {"car_shift", "dist_shift", "t_clear_factor"}


def test_covariate_formulas():
    regions = {"sanriku2026": {"car_share": 0.75, "distance_km_median": 0.2, "population_in_zone": 1000.0},
               "Z": {"car_share": 0.6, "distance_km_median": 0.1, "population_in_zone": 500.0},
               "HI-ALL": {"car_share": 0.8, "distance_km_median": 0.5, "population_in_zone": 10.0},
               "HI-X": {"car_share": 0.9, "distance_km_median": 0.4, "population_in_zone": 10.0}}
    cap = {"sanriku2026": {"capacity_veh_h": 100.0}, "Z": {"capacity_veh_h": 100.0},
           "HI-ALL": {"capacity_veh_h": 10.0}, "HI-X": {"capacity_veh_h": 5.0}}
    cov = X.covariates(regions, cap)
    assert cov["sanriku2026"] == {"car_shift": 0.0, "dist_shift": 0.0, "t_clear_factor": 1.0}
    assert cov["Z"]["car_shift"] == pytest.approx(np.log(0.6 / 0.4) - np.log(0.75 / 0.25), abs=1e-4)
    assert cov["Z"]["dist_shift"] == pytest.approx(np.log(0.5), abs=1e-4)
    assert cov["Z"]["t_clear_factor"] == pytest.approx(0.5)
    assert cov["HI-X"]["car_shift"] == pytest.approx(np.log(9) - np.log(4), abs=1e-4)
    assert cov["HI-X"]["dist_shift"] == pytest.approx(np.log(0.4 / 0.5), abs=1e-4)
    assert cov["HI-X"]["t_clear_factor"] == pytest.approx(2.0)  # within the US: (10 / 5) / (10 / 10)
    assert "HI-ALL" not in cov
    json.dumps(cov)


def test_calibration_facts_carry_the_pinned_covariates():
    obj = X.load()
    facts = json.loads((X.ROOT / "data/v3/scenarios/v3b1_facts.json").read_text())["scenarios"]
    for scen, region in X.SCENARIO_REGION.items():
        if scen in facts:
            assert {k: facts[scen][k] for k in ("car_shift", "dist_shift", "t_clear_factor")} == \
                obj["covariates"][region], scen


def test_manifest_pins_the_m2_files():
    import hashlib
    root = X.ROOT
    man = json.loads((root / "data/v3/manifest.json").read_text())
    pinned = {e["path"]: e for e in man["files"]}
    m2 = sorted(p for p in X.SRC.rglob("*") if p.is_file())
    assert m2
    for p in [*m2, X.OUT_PATH]:
        rel = str(p.relative_to(root))
        assert rel in pinned, rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == pinned[rel]["sha256"], rel
        assert pinned[rel]["licence"], rel


def test_pinned_v3b1_params_reproduce_their_fit():
    """v3b-1's car shares and congestion come from each scenario's own simulation (its covariates)."""
    from tsunamisim_v3 import behaviour as B
    from tsunamisim_v3 import calibrate as C
    if not B.PARAMS_V3B1_PATH.exists():
        pytest.skip("v3b-1 not calibrated")
    d = json.loads(B.PARAMS_V3B1_PATH.read_text())
    for k, h in d["inputs"].items():
        assert C.sha256(X.ROOT / k) == h, f"{k} changed since calibration"
    p = B.Params.from_json(d["params"])
    scen = C.apply_facts(C.load_cal_scenarios(), C.load_facts())
    mq = d["calibration"]["mode_queue"]
    for k in ("sanriku2026", "shingu2025"):
        res = B.simulate(scen[k], p, n_per_zone=C.FIT_N, seed=C.FIT_SEED)
        q = B.person_report_probs(res, p, [])
        car = float((q["w"] * q["p_car"]).sum() / q["w"].sum())
        cong = float((q["w"] * q["p_car"] * q["p_cong_car"]).sum() / (q["w"] * q["p_car"]).sum())
        assert car == pytest.approx(mq["car_share"]["targets"][k]["model"], abs=1e-4), k
        assert cong == pytest.approx(mq["congestion_car"][k]["model"], abs=1e-4), k
