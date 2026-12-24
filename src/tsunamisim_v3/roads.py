"""Exit road capacity of each zone from OpenStreetMap (V3 M2, version v3e-1).

A road leaves the zone where one of its segments joins a node inside the zone (JP: an inundated pixel of the
hazard-map tiles; Hawaii: inside the tsunami or extreme tsunami evacuation zone) to a node outside it. Each road
(OSM way) counts once per region with its lanes in the outbound direction (oneway roads only if they run outbound),
times a saturation flow per lane by road class [A]. Capacity C is in vehicles per hour; the zone's road load is its
in-zone population per unit of C (exposure.py). The absolute flows cancel in the ratio to the reference region
except through the mix of road classes.

Sources: one-off Overpass extracts (highway classes in HIGHWAYS, the tiles of the zones' boundaries) reduced to the
crossing roads in data/v3/sources/m2/osm_crossings.json (ODbL 1.0, © OpenStreetMap contributors). The US shadow
traffic multiplier (x12.5, uncalibrated) is applied in the queue (behaviour.Params.load_mult), not here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import geo

HIGHWAYS = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
            "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link")
# [A] vehicles per hour per lane: base saturation flows discounted for junctions on ordinary roads.
CAP_PER_LANE = {"motorway": 1800, "trunk": 1500, "primary": 1200, "secondary": 1000, "tertiary": 800,
                "unclassified": 600, "residential": 500, "living_street": 300, "motorway_link": 1200,
                "trunk_link": 1200, "primary_link": 1000, "secondary_link": 800, "tertiary_link": 600}
IMPLIED_ONEWAY = ("motorway", "motorway_link")
DEFAULT_LANES_ONEWAY = {"motorway": 2, "trunk": 2}
# The query sent for each z12 tile (bounds s, w, n, e to 6 decimals), as sent.
OVERPASS_QUERY = ('[out:json][timeout:90];way[highway~"^(motorway|trunk|primary|secondary|tertiary|unclassified|'
                  'residential|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link|living_street)$"]'
                  '({s},{w},{n},{e});convert way ::id=id(),highway=t["highway"],lanes=t["lanes"],oneway=t["oneway"],'
                  '::geom=geom();out geom;')
OVERPASS_INSTANCES = ("https://overpass.openstreetmap.fr/api/interpreter",
                      "https://maps.mail.ru/osm/tools/overpass/api/interpreter")


def mesh_code(lat: np.ndarray, lon: np.ndarray) -> list[str]:
    """9-digit 500 m grid square codes of points."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    eps = 1e-9
    p = np.floor(lat * 1.5 + eps)
    u = np.floor(lon - 100 + eps)
    q = np.floor((lat - p / 1.5) * 12 + eps)
    v = np.floor((lon - 100 - u) * 8 + eps)
    r = np.floor((lat - p / 1.5 - q / 12) * 120 + eps)
    w = np.floor((lon - 100 - u - v / 8) * 80 + eps)
    ml = np.floor((lat - p / 1.5 - q / 12 - r / 120) * 240 + eps)
    mo = np.floor((lon - 100 - u - v / 8 - w / 80) * 160 + eps)
    d = 1 + 2 * ml + mo
    return [f"{int(a):02d}{int(b):02d}{int(c)}{int(e)}{int(f)}{int(g)}{int(h)}"
            for a, b, c, e, f, g, h in zip(p, u, q, v, r, w, d)]


def lanes_out(highway: str, lanes: str | None, oneway: str | None, forward: bool) -> float:
    """Lanes leaving the zone when the way is traversed forward (True) or backward from its inside node."""
    ow = (oneway or "").strip().lower()
    one = ow in ("yes", "true", "1", "-1", "reverse") or (highway in IMPLIED_ONEWAY and ow not in ("no", "false", "0"))
    try:
        n = float(str(lanes).split(";")[0]) if lanes not in (None, "") else None
    except ValueError:
        n = None
    if one:
        if (ow in ("-1", "reverse")) == forward:
            return 0.0
        return n if n else float(DEFAULT_LANES_ONEWAY.get(highway, 1))
    return max(n / 2.0, 1.0) if n else 1.0


def crossings(ways: list, inside, known) -> list[dict]:
    """Segments of `ways` ([id, highway, lanes, oneway, [[lon, lat], ...]]) that join an inside node to an outside
    one. `inside(lat, lon)` and `known(lat, lon)` are vectorised predicates."""
    out = []
    if not ways:
        return out
    lens = [len(w[4]) for w in ways]
    xy = np.array([c for w in ways for c in w[4]], float)
    ins, kn = inside(xy[:, 1], xy[:, 0]), known(xy[:, 1], xy[:, 0])
    k = 0
    for w, n in zip(ways, lens):
        a, b = ins[k:k + n], kn[k:k + n]
        for i in range(n - 1):
            if b[i] and b[i + 1] and a[i] != a[i + 1]:
                j_in, j_out = (i, i + 1) if a[i] else (i + 1, i)
                out.append({"way": int(w[0]), "highway": w[1], "lanes": w[2], "oneway": w[3],
                            "forward": bool(a[i]), "in": [round(float(xy[k + j_in, 1]), 7),
                                                         round(float(xy[k + j_in, 0]), 7)],
                            "out": [round(float(xy[k + j_out, 1]), 7), round(float(xy[k + j_out, 0]), 7)]})
        k += n
    return out


def extract(raw_dir: Path, src: Path, out_path: Path) -> dict:
    """Reduce per-tile Overpass extracts (raw_dir/z_x_y.json: {"osm_base", "ways"}) to the zone-leaving roads."""
    from . import exposure as X
    tiles = X.Tiles(src / X.FILES["tsunami_tiles"], None)
    fetched = tiles.requested
    ways_jp, ways_hi, seen, bases = [], [], set(), []
    for f in sorted(raw_dir.glob("12_*.json")):
        d = json.loads(f.read_text())
        if d.get("osm_base"):
            bases.append(d["osm_base"])
        for w in d["ways"]:
            if w[0] in seen or w[1] not in HIGHWAYS:
                continue
            seen.add(w[0])
            (ways_hi if w[4][0][0] < -150 else ways_jp).append(w)

    def jp_inside(lat, lon):
        x, y = geo.global_px(lat, lon, X.TILE_Z)
        xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        res = np.zeros(len(lat), bool)
        for t in set(zip((xi // 256).tolist(), (yi // 256).tolist())):
            m = (xi // 256 == t[0]) & (yi // 256 == t[1])
            if t in tiles.names:
                res[m] = tiles.cls(*t)[yi[m] % 256, xi[m] % 256] > 0
        return res

    def jp_known(lat, lon):
        x, y = geo.global_px(lat, lon, X.TILE_Z)
        tx, ty = (np.floor(x).astype(np.int64) // 256), (np.floor(y).astype(np.int64) // 256)
        return np.array([(a, b) in fetched for a, b in zip(tx.tolist(), ty.tolist())])

    polys = []
    for key in ("hi_tez", "hi_xtez"):
        for ft in json.loads((src / X.FILES[key]).read_text())["features"]:
            polys += geo.geojson_rings(ft["geometry"])

    def hi_inside(lat, lon):
        return X.in_any_polygon(lat, lon, polys)

    cj = crossings(ways_jp, jp_inside, jp_known)
    ch = crossings(ways_hi, hi_inside, lambda la, lo: np.ones(len(la), bool))
    obj = {"version": "v3e-1", "licence": "ODbL 1.0; © OpenStreetMap contributors",
           "source": "one-off per-tile extracts from the public Overpass API instances below (overpass-api.de did not "
                     "answer); the instance of each tile was not recorded", "instances": list(OVERPASS_INSTANCES),
           "query_template": OVERPASS_QUERY,
           "osm_base_min": min(bases) if bases else None, "osm_base_max": max(bases) if bases else None,
           "tiles": len(list(raw_dir.glob("12_*.json"))), "ways_read": len(seen),
           "crossings": cj + ch}
    out_path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    return obj


def region_capacity(path: Path, cells: dict, blocks: dict, zones: list[dict]) -> dict:
    """{region: {"capacity_veh_h", "crossings"}}: each way counted once per region at its largest outbound lanes."""
    from . import exposure as X
    obj = json.loads(Path(path).read_text())
    cr = obj["crossings"]
    jp = [c for c in cr if c["in"][1] > 0]
    hi = [c for c in cr if c["in"][1] < -150]
    code_idx = {c: i for i, c in enumerate(cells["codes"])}
    jpz = [z["zone_id"] for z in zones if z["country"] == "JAPAN"]
    best: dict[tuple[str, int], float] = {}
    count: dict[str, int] = {}

    def add(region: str, c: dict):
        cap = lanes_out(c["highway"], c["lanes"], c["oneway"], c["forward"]) * CAP_PER_LANE[c["highway"]]
        key = (region, c["way"])
        best[key] = max(best.get(key, 0.0), cap)
        count[region] = count.get(region, 0) + 1

    if jp:
        codes = mesh_code([c["in"][0] for c in jp], [c["in"][1] for c in jp])
        for c, code in zip(jp, codes):
            i = code_idx.get(code)
            if i is None:
                continue
            if cells["zone"][i] >= 0:
                add(jpz[cells["zone"][i]], c)
            pf = cells["pref"][i]
            if pf in X.CALIBRATION["sanriku2026"]["prefs"]:
                add(f"sanriku2026/{pf}", c)
                add("sanriku2026", c)
            if cells["muni"][i] in X.CALIBRATION["shingu2025"]["munis"]:
                add("shingu2025", c)
    if hi:
        hiz = [z for z in zones if z["zone_id"].startswith("HI-")]
        la = np.array([c["in"][0] for c in hi])
        lo = np.array([c["in"][1] for c in hi])
        d = np.stack([geo.haversine_km(la, lo, z["lat"], z["lon"]) for z in hiz])
        k = np.argmin(d, axis=0)
        for j, c in enumerate(hi):
            if d[k[j], j] <= X.EXTENT_KM:
                add(hiz[k[j]]["zone_id"], c)
                add("HI-ALL", c)
    out: dict[str, dict] = {}
    for (region, _), cap in best.items():
        out.setdefault(region, {"capacity_veh_h": 0.0, "crossings": count[region]})
        out[region]["capacity_veh_h"] += cap
    for v in out.values():
        v["capacity_veh_h"] = round(v["capacity_veh_h"], 1)
    return out


def main(argv=None) -> None:
    from . import exposure as X
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extract", type=Path, help="directory of per-tile Overpass extracts")
    ap.add_argument("--src", type=Path, default=X.SRC)
    a = ap.parse_args(argv)
    if a.extract:
        obj = extract(a.extract, a.src, a.src / X.FILES["osm_crossings"])
        print(len(obj["crossings"]), "crossings from", obj["ways_read"], "ways;", obj["osm_base_min"],
              obj["osm_base_max"])


if __name__ == "__main__":
    main()
