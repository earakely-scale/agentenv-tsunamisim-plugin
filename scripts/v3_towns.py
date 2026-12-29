#!/usr/bin/env python3
"""V3 towns (docs/v3/towns.md): build the town inputs, pick rows, and check the gates G1, G2 and G5.

  topo   the town's topography file from its pinned DEM (checked against the pin), shifted to MSL; G1
  pop    people per 1" land cell from Census 2020 blocks and the state's evacuation zones; G5
  crest  each catalogue row's Tier-1 crest and arrival at the town's zone, from the zone's Green's-function store
  g2     a town run's gauge series against the same run without town levels, until the town levels start
  post   a town run's fgmax and fgout: depth, speed, h v, rise rate and first-wet time per 1" cell
  deaths D0 of a town run over the town's people (Jonkman 2008; Koshimura 2009 reported)
  obs    observed heights of one event in the town's box from NCEI's runup records (G4)
  g4     Aida's K and kappa of a hindcast run against those observations
  g3     the 1" run of a row against its 1/3" run: inundated area, depth, D0
  visitors  the town's hotel visitors per 1" cell from OSM lodging and room counts
  draw   the town bank's stratified catalogue rows and G3's row, with a cost projection

Untrusted downloads are read with python -I from their own directories; nothing here writes into them.

Usage:
  python -I scripts/v3_towns.py topo --town hilo --dem RAW/hilo_13_mhw_2011.nc --out runs/v3/towns/hilo
  python -I scripts/v3_towns.py crest --town hilo --store STORE.npz --catalogue CAT.npz --out crest.json
  python -I scripts/v3_towns.py g2 --town-run RUN_DIR --ref-run REF_DIR --out g2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsunamisim_v3 import towns


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def read_dem(path: Path):
    """(lon 0..360 ascending, lat ascending, z [lat, lon] float64) of an NCEI coastal DEM (CF NetCDF, Band1)."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        lat = np.asarray(ds["lat"][:], np.float64)
        lon = np.asarray(ds["lon"][:], np.float64) % 360.0
        z = ds["Band1"][:]
    if lat[0] > lat[-1]:
        lat, z = lat[::-1], z[::-1]
    return lon, lat, z


# ------------------------------------------------------------------------------------------------------------- topo

def cmd_topo(a) -> None:
    from tsunamisim_v2 import tier2

    t = towns.TOWNS[a.town]
    dem = Path(a.dem)
    got = sha256(dem)
    if got != t["dem"]["sha256"]:
        raise SystemExit(f"{dem}: sha256 {got} does not match the pin")
    lon, lat, z = read_dem(dem)
    off = towns.msl_offset(a.town)
    lo, la, zt = towns.town_topo(lon, lat, z, a.town, a.margin)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tt3 = out / f"topo_{a.town}_town.tt3"
    tier2.write_topo_tt3(tt3, lo, la, zt, fmt="%.3f")
    _, _, zr = tier2.read_topo_tt3(tt3)          # G1 on the file as GeoClaw will read it
    zsrc = np.asarray(z, np.float64)
    g1 = towns.g1_stats(lon, lat, zsrc, zr, a.town, off)
    alt = {k: towns.msl_offset(a.town, k) for k in t["datum"]["mhw_minus_msl_m"]}
    rec = {"town": a.town, "dem": {**t["dem"], "sha256_checked": got}, "datum": t["datum"], "offset_used_m": off,
           "offsets_m": alt, "topo_file": tt3.name, "topo_sha256": sha256(tt3), "nodes": [int(lo.size), int(la.size)],
           "spacing_arcsec": float((lo[1] - lo[0]) * 3600.0), "extent": [float(lo[0]), float(lo[-1]), float(la[0]),
                                                                         float(la[-1])],
           "margin_deg": a.margin, "box": list(towns.town_box(a.town)), "g1": g1,
           "land_share_box": float(np.mean(towns.bilinear(lo, la, zt - off, *np.meshgrid(
               *towns.cell_centres(towns.town_box(a.town))))
               > 0.0))}
    dump(out / "topo.json", rec)
    print(json.dumps({k: rec[k] for k in ("topo_file", "nodes", "offset_used_m", "g1")}, indent=1))


def cmd_topo_r1(a) -> None:
    """The second G4 try's run R1 (towns.R1): topography for its 1" extension (the DEM's 1/3" nodes) and its 3" strip
    (every 3rd node: 1"), on MSL, as for the town file."""
    from tsunamisim_v2 import tier2

    t = towns.TOWNS[a.town]
    r1 = towns.R1[a.town]
    dem = Path(a.dem)
    got = sha256(dem)
    if got != t["dem"]["sha256"]:
        raise SystemExit(f"{dem}: sha256 {got} does not match the pin")
    lon, lat, z = read_dem(dem)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"town": a.town, "dem_sha256": got, "offset_used_m": towns.msl_offset(a.town), "files": {}}
    for key, box, step in (("ext1", r1["ext1_box"], 1), ("strip3", r1["strip3_box"], r1["strip_topo_step"])):
        lo, la, zt = towns.box_topo(lon, lat, z, a.town, box, a.margin, step=step)
        p = out / f"topo_{a.town}_r1_{key}.tt3"
        tier2.write_topo_tt3(p, lo, la, zt, fmt="%.3f")
        rec["files"][key] = {"file": p.name, "sha256": sha256(p), "nodes": [int(lo.size), int(la.size)],
                             "spacing_arcsec": float((lo[1] - lo[0]) * 3600.0), "box": list(box), "margin_deg": a.margin,
                             "z_min_m": float(zt.min()), "z_max_m": float(zt.max())}
    dump(out / "topo_r1.json", rec)
    print(json.dumps(rec, indent=1))


def cmd_post_r1(a) -> None:
    """R1's extra fgmax grids (2: the 1" extension, 3: the 3" strip) -> fields_ext.npz and fields_strip.npz: maximum
    depth h, the topography B, the times of h's maximum and of arrival, and the level ([lat, lon] arrays)."""
    from clawpack.geoclaw import fgmax_tools

    run = Path(a.run)
    out = run / "_output"
    for fgno, name in ((2, "fields_ext.npz"), (3, "fields_strip.npz")):
        fg = fgmax_tools.FGmaxGrid()
        fg.read_fgmax_grids_data(fgno, data_file=str(out / "fgmax_grids.data"))
        fg.read_output(fgno=fgno, outdir=str(out), verbose=False, indexing="xy")
        f = {k: np.ma.filled(np.ma.asarray(getattr(fg, k), dtype=np.float64), np.nan)
             for k in ("h", "h_time", "arrival_time", "B", "level")}
        np.savez_compressed(run / name, lon=np.asarray(fg.X)[0, :], lat=np.asarray(fg.Y)[:, 0], **f)
        print(name, f["h"].shape, "levels", np.nanmin(f["level"]), np.nanmax(f["level"]))


def cmd_c3series(a) -> None:
    """The surface on the town box's 1" cells 15-25 m deep (measure C3 of the second G4 try), every fgout frame ->
    c3series.npz (lon, lat, B of those cells; t; eta [frame, cell], NaN where dry). Off the 2011 survey points: the
    shallowest of these cells is 15 m deep."""
    from clawpack.geoclaw import fgout_tools

    run = Path(a.run)
    out = run / "_output"
    f = np.load(run / "fields.npz")
    B = f["B"]
    sel = np.isfinite(B) & (B >= -25.0) & (B <= -15.0)
    jj, ii = np.nonzero(sel)
    fo = fgout_tools.FGoutGrid(1, str(out), "binary32")
    fo.read_fgout_grids_data(1, data_file="fgout_grids.data")
    ts, E = [], []
    for k in range(1, int(fo.nout) + 1):
        fr = fo.read_frame(k)
        hk = np.asarray(fr.h, np.float32)
        if hk.shape == (int(fo.nx), int(fo.ny)) and fo.nx != fo.ny:
            hk = hk.T
        hk = hk[jj, ii]
        E.append(np.where(hk > 0, hk + B[jj, ii], np.nan))
        ts.append(float(fr.t))
    np.savez_compressed(run / "c3series.npz", lon=f["lon"][ii], lat=f["lat"][jj], B=B[jj, ii], t=np.asarray(ts),
                        eta=np.stack(E).astype(np.float32))
    print("c3series", len(ts), "frames,", ii.size, "cells")


# ------------------------------------------------------------------------------------------------------------- pop

HAWAII_COUNTY_POP_2020 = 200629       # Census 2020 (P.L. 94-171), Hawaii County, Hawaii (FIPS 15001)


def cmd_pop(a) -> None:
    """Residents per 1" land cell of the town's box from Census 2020 blocks (each block's POP20 spread evenly over
    its land cells: DEM above MHW at the cell centre), allocated on the box plus a margin so blocks crossing the box
    edge are split by their land; the standard and extreme evacuation zones per cell; G5."""
    from tsunamisim_v3 import geo

    t = towns.TOWNS[a.town]
    box = towns.town_box(a.town)
    dem = Path(a.dem)
    if sha256(dem) != t["dem"]["sha256"]:
        raise SystemExit(f"{dem}: sha256 does not match the pin")
    lon, lat, z = read_dem(dem)
    m = round(a.margin * 3600) / 3600.0
    ext = (box[0] - m, box[1] + m, box[2] - m, box[3] + m)
    xc, yc = towns.cell_centres(ext, 1.0)
    X, Y = np.meshgrid(xc, yc)
    lo, la, zz = towns.crop(lon, lat, np.asarray(z, np.float64), ext, 0.01)
    zc = towns.bilinear(lo, la, zz, X, Y)
    land = zc > 0.0
    tig = Path(a.tiger)
    shp = geo.read_shp_polygons(next(tig.glob("*.shp")))
    dbf = geo.read_dbf(next(tig.glob("*.dbf")), ["GEOID20", "COUNTYFP20", "POP20", "INTPTLAT20", "INTPTLON20"])
    if len(shp) != len(dbf["GEOID20"]):
        raise SystemExit("shapefile and dBASE record counts differ")
    county_read = sum(int(p) for p, c in zip(dbf["POP20"], dbf["COUNTYFP20"]) if c == "001")
    inside_b, cross_b = [], []
    for k, rings in enumerate(shp):
        if not rings:
            continue
        rr = [np.column_stack([r[:, 0] % 360.0, r[:, 1]]) for r in rings]
        x0 = min(r[:, 0].min() for r in rr)
        x1 = max(r[:, 0].max() for r in rr)
        y0 = min(r[:, 1].min() for r in rr)
        y1 = max(r[:, 1].max() for r in rr)
        if x1 < ext[0] or x0 > ext[1] or y1 < ext[2] or y0 > ext[3]:
            continue
        b = {"geoid": dbf["GEOID20"][k], "pop": int(dbf["POP20"][k]), "rings": rr,
             "ilat": float(dbf["INTPTLAT20"][k]), "ilon": float(dbf["INTPTLON20"][k]) % 360.0}
        whole = x0 >= ext[0] and x1 <= ext[1] and y0 >= ext[2] and y1 <= ext[3]
        (inside_b if whole else cross_b).append(b)
    pin, how_in = towns.allocate_blocks(xc, yc, land, inside_b, geo.points_in_rings)
    pcr, how_cr = towns.allocate_blocks(xc, yc, land, cross_b, geo.points_in_rings)
    g5 = towns.g5_stats(pin, inside_b, HAWAII_COUNTY_POP_2020, county_read)
    res = pin + pcr
    ib = np.nonzero((xc > box[0]) & (xc < box[1]))[0]
    jb = np.nonzero((yc > box[2]) & (yc < box[3]))[0]
    sub = np.ix_(jb, ib)
    zones = {}
    for name, path in (("standard", a.zone_std), ("extreme", a.zone_ext)):
        g = json.loads(Path(path).read_text())
        rings = [np.column_stack([r[:, 0] % 360.0, r[:, 1]]) for f in g["features"]
                 for poly in geo.geojson_rings(f["geometry"]) for r in poly]
        E = towns.ring_edges(rings, box)
        zones[name] = towns.points_in_edges(X[sub], Y[sub], E).reshape(len(jb), len(ib))
    r_box = res[sub]
    # the box's cells crossed by a block that also reaches past the margin (its people there are approximate)
    cross_in_box = 0.0
    if cross_b:
        cross_in_box = float(pcr[sub].sum())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "cells.npz", lon=xc[ib], lat=yc[jb], z_mhw=zc[sub], land=land[sub],
                        residents=r_box, zone_standard=zones["standard"], zone_extreme=zones["extreme"])
    std, ext_ = zones["standard"], zones["extreme"]
    rec = {"town": a.town, "box": list(box), "margin_deg": m, "cells": [len(ib), len(jb)],
           "land_cells": int(land[sub].sum()), "blocks_inside_margin": len(inside_b),
           "blocks_crossing_margin": len(cross_b), "allocation": {
               "inside": {h: how_in.count(h) for h in set(how_in)}, "crossing": {h: how_cr.count(h) for h in set(how_cr)}},
           "residents_box": float(r_box.sum()), "residents_box_from_crossing_blocks": cross_in_box,
           "residents_standard_zone": float(r_box[std].sum()), "residents_extreme_zone": float(r_box[ext_].sum()),
           "residents_both_zone_flags": float(r_box[std & ext_].sum()),
           "cells_standard_zone": int(std.sum()), "cells_extreme_zone": int(ext_.sum()),
           "cells_both": int((std & ext_).sum()), "g5": g5,
           "sources": {"tiger_zip_sha256": a.tiger_sha256, "zone_standard_sha256": sha256(Path(a.zone_std)),
                       "zone_extreme_sha256": sha256(Path(a.zone_ext))}}
    dump(out / "pop.json", rec)
    print(json.dumps({k: rec[k] for k in ("residents_box", "residents_standard_zone", "residents_extreme_zone",
                                          "residents_both_zone_flags", "blocks_inside_margin",
                                          "blocks_crossing_margin", "residents_box_from_crossing_blocks", "g5")},
                     indent=1))


# ------------------------------------------------------------------------------------------------------------- crest

def cmd_crest(a) -> None:
    """Tier-1 crest Z and the 0.1 m arrival T_z at the town's zone for catalogue rows: the zone's unperturbed series
    (the store's instantaneous superposition, as the catalogue's truth uses with no kinematics) times the zone
    gauge's site factor, through V1's truth record (catalogue.truth_record) at the zone's ETA; eps = 0. The series'
    peak |x| bounds Z, so the truth record (and its ETA, the slow part) is computed only where peak >= --min-peak."""
    from tsunamisim_v2 import catalogue as C
    from tsunamisim_v2 import greens, oracle, prior

    t = towns.TOWNS[a.town]
    cat = oracle.read_catalogue(a.catalogue)
    store = greens.GreensStore(a.store)
    zones = C.zone_table(store.ids)
    z = next(zz for zz in zones if zz["zone_id"] == t["zone"])
    table = prior.load_site_table(prior.load_params(a.params), cat.meta.get("site_grid", "pacific_4m"))
    fg = prior.site_factor(table, z["gauge"]) if z.get("gauge") else 1.0
    kind, row = z["kind"], z["row"]
    dt = float(store.t_s[1] - store.t_s[0])
    n = len(cat.mw)
    G = store.G[kind][:, row, :].astype(np.float64)            # (n_src, n_t): this zone's Green's functions
    peak, t01 = np.zeros(n), np.full(n, np.nan)
    for k in range(n):
        u, s = cat.scenario_slip(k)
        x = (np.asarray(s, np.float64) @ G[np.asarray(u, int)]) * fg
        peak[k] = float(np.max(np.abs(x)))
        i = np.nonzero(np.abs(x) >= 0.1)[0]
        t01[k] = dt * i[0] if i.size else np.nan
    Z, H2, T_z, eta = (np.full(n, np.nan) for _ in range(4))
    todo = np.nonzero(peak >= a.min_peak)[0]
    for k in todo:
        u, s = cat.scenario_slip(int(k))
        x = (np.asarray(s, np.float64) @ G[np.asarray(u, int)]) * fg
        e = float(C.zone_etas(float(cat.hypo[k, 0]), float(cat.hypo[k, 1]), float(cat.mw[k]), [z])[0])
        r = C.truth_record(x, e, dt)
        Z[k], H2[k], T_z[k], eta[k] = r["Z"], r["H2"], r["T_z"], e
    np.savez_compressed(a.out, index=cat.index, mw=cat.mw, hypo=cat.hypo, peak=peak, t01_s=t01, Z=Z, H2=H2,
                        T_z=T_z, eta=eta, site_factor=fg)
    ok = np.isfinite(Z)
    print(json.dumps({"rows": n, "zone": t["zone"], "kind": kind, "site_factor": fg, "truth_rows": int(ok.sum()),
                      "peak>=0.3": int((peak >= 0.3).sum()), "Z 1-3": int(((Z >= 1) & (Z < 3)).sum()),
                      "Z>=3": int((Z >= 3).sum())}, indent=1))


# ------------------------------------------------------------------------------------------------------------- g2

def cmd_g2(a) -> None:
    """G2: every gauge's series in the town run against the reference run (same data, no town region), row by row,
    for t < t_start (the town region's start): they must be identical. Also reports where they first differ."""
    from tsunamisim_v2 import tier2

    run, ref = Path(a.town_run), Path(a.ref_run)
    case = json.loads((run / "case.json").read_text())
    t_start = float(case["town"]["t_start_s"])
    rows = []
    n_ident, n_cmp = 0, 0
    for p in sorted((run / "_output").glob("gauge*.txt")):
        q = ref / "_output" / p.name
        if not q.exists():
            rows.append({"gauge": p.name, "missing_in_ref": True})
            continue
        lv1, t1, h1, e1 = tier2.read_gauge_txt(p)
        lv2, t2, h2, e2 = tier2.read_gauge_txt(q)
        m1, m2 = t1 < t_start, t2 < t_start
        same = (m1.sum() == m2.sum()) and np.array_equal(t1[m1], t2[m2]) and np.array_equal(h1[m1], h2[m2]) \
            and np.array_equal(e1[m1], e2[m2]) and np.array_equal(lv1[m1], lv2[m2])
        n_cmp += 1
        n_ident += bool(same)
        k = min(t1.size, t2.size)
        diff = np.nonzero((t1[:k] != t2[:k]) | (e1[:k] != e2[:k]) | (h1[:k] != h2[:k]))[0]
        rows.append({"gauge": p.name, "identical_before_start": bool(same), "rows_before_start": int(m1.sum()),
                     "first_diff_t_s": float(t1[diff[0]]) if diff.size else None,
                     "max_level_town_run": int(lv1.max()) if lv1.size else None})
    first = [r["first_diff_t_s"] for r in rows if r.get("first_diff_t_s") is not None]
    res = {"t_start_s": t_start, "gauges": n_cmp, "identical_before_start": n_ident,
           "pass": n_ident == n_cmp and n_cmp > 0, "earliest_first_diff_t_s": min(first) if first else None,
           "rows": rows}
    dump(Path(a.out), res)
    print(json.dumps({k: res[k] for k in ("t_start_s", "gauges", "identical_before_start", "pass",
                                          "earliest_first_diff_t_s")}))


# ------------------------------------------------------------------------------------------------------------- post

def cmd_post(a) -> None:
    """A town run's fgmax and fgout (needs Clawpack) -> fields.npz on the town's fgmax cells ([lat, lon] arrays; 1",
    or 1/3" in G3's run): maximum depth h, speed s, h s, h s^2 and the times of h's maximum and of arrival; the
    topography B GeoClaw used (MSL); the rise rate w over the 30 minutes before the maximum depth, from fgout on the 1"
    cells (in G3's run each 1/3" cell takes its 1" cell's w); and fgout's frame times."""
    from clawpack.geoclaw import fgmax_tools, fgout_tools

    run = Path(a.run)
    out = run / "_output"
    case = json.loads((run / "case.json").read_text())
    town = case["town"]
    fg = fgmax_tools.FGmaxGrid()
    fg.read_fgmax_grids_data(1, data_file=str(out / "fgmax_grids.data"))
    fg.read_output(fgno=1, outdir=str(out), verbose=False, indexing="xy")

    def arr(v):
        return np.ma.filled(np.ma.asarray(v, dtype=np.float64), np.nan)

    f = {k: arr(getattr(fg, k)) for k in ("h", "s", "hs", "hss", "h_time", "arrival_time", "B", "level")}
    ny, nx = f["h"].shape
    xs = arr(fg.X)[0, :]
    ys = arr(fg.Y)[:, 0]
    fo = fgout_tools.FGoutGrid(1, str(out), "binary32")
    fo.read_fgout_grids_data(1, data_file="fgout_grids.data")   # joined to outdir by Clawpack
    ts, H = [], []
    for k in range(1, int(fo.nout) + 1):
        fr = fo.read_frame(k)
        hk = np.asarray(fr.h, np.float32)
        fnx, fny = int(fo.nx), int(fo.ny)
        H.append(hk.T if hk.shape == (fnx, fny) and fnx != fny else hk)    # [lat, lon] like fgmax
        ts.append(float(fr.t))
    H = np.stack(H)
    ts = np.asarray(ts)
    th = np.where(np.isfinite(f["h_time"]), f["h_time"], ts[0])
    r = ny // H.shape[1]                      # 3 in G3's 1/3" run: fgout stays on the 1" cells
    if r * H.shape[1] != ny or r * H.shape[2] != nx:
        raise SystemExit("fgmax and fgout grids do not nest")
    c = r // 2                                # the 1" cell centre is the centre of its middle sub-cell
    w = towns.rise_rate(ts, H, th[c::r, c::r], np.nan_to_num(f["h"])[c::r, c::r])
    w = np.repeat(np.repeat(w, r, axis=0), r, axis=1)    # each sub-cell takes its 1" cell's rise rate
    np.savez_compressed(run / "fields.npz", lon=xs, lat=ys, w=w, t_frames=ts, **f)
    land_wet = np.nan_to_num(f["h"]) > 0
    rec = {"case": case["name"], "town": town["name"], "cells": [int(nx), int(ny)], "frames": int(ts.size),
           "t_frames_s": [float(ts[0]), float(ts[-1])], "fgmax_level_min": float(np.nanmin(f["level"])),
           "fgmax_level_max": float(np.nanmax(f["level"])), "cells_h_pos": int(land_wet.sum()),
           "h_max_m": float(np.nanmax(f["h"])), "s_max_ms": float(np.nanmax(f["s"]))}
    dump(run / "fields.json", rec)
    print(json.dumps(rec))


# ------------------------------------------------------------------------------------------------------------- deaths

def cmd_deaths(a) -> None:
    """D0 of a town run (fields.npz) over the town's people (cells.npz): people present = residents x 1.1 (V1's
    24-hour mean) plus visitors if placed; Jonkman 2008 (scored) and Koshimura 2009 (reported). Also the flood on land
    and G1's check of the topography GeoClaw used (fgmax B) against the DEM's own 1" cell averages."""
    t = towns.TOWNS[a.town]
    f = np.load(a.fields)
    c = np.load(a.cells)
    if f["h"].shape != c["residents"].shape or not (np.allclose(f["lon"], c["lon"]) and np.allclose(f["lat"], c["lat"])):
        raise SystemExit("fields and cells are not on the same 1\" cells")
    people = c["residents"] * a.resident_factor + (c["visitors"] * a.visitor_factor if "visitors" in c.files else 0.0)
    land = c["land"]
    h = np.nan_to_num(f["h"])
    s = np.nan_to_num(f["s"])
    hv = np.nan_to_num(f["hs"])
    w = np.nan_to_num(f["w"])
    hl = np.where(land, h, 0.0)
    fj = towns.jonkman(hl, s, w, hv=hv)
    fk = towns.koshimura(hl)
    br = towns.jonkman_branch(hl, s, w, hv=hv)
    off = towns.msl_offset(a.town)
    cell_km2 = (np.radians(1 / 3600) * 6371.0) ** 2 * np.cos(np.radians(c["lat"]))[:, None]
    wet = land & (hl > 0)
    zone_any = c["zone_standard"] | c["zone_extreme"]
    b_diff = np.abs((f["B"] - off) - c["z_mhw"])
    rec = {"town": a.town, "fields": Path(a.fields).name, "resident_factor": a.resident_factor,
           "visitors_placed": "visitors" in c.files, "visitor_factor": a.visitor_factor,
           "visitors": float(c["visitors"].sum()) if "visitors" in c.files else 0.0, "people": float(people.sum()),
           "people_wet_cells": float(people[wet].sum()), "inundated_land_km2": float((cell_km2 * wet).sum()),
           "inundated_land_outside_zones_km2": float((cell_km2 * (wet & ~zone_any)).sum()),
           "max_depth_land_m": float(hl.max()), "max_speed_wet_land_ms": float(s[wet].max()) if wet.any() else 0.0,
           "D0_jonkman": towns.d0(people, fj), "D0_koshimura": towns.d0(people, fk),
           "D0_jonkman_standard_zone": towns.d0(people * c["zone_standard"], fj),
           "D0_jonkman_extreme_zone": towns.d0(people * c["zone_extreme"], fj),
           "D0_jonkman_outside_zones": towns.d0(people * ~zone_any, fj),
           "cells_by_branch": {n: int(((br == k) & land).sum()) for k, n in
                               ((1, "remaining"), (2, "rapid_rise"), (3, "breach"))},
           "people_by_branch": {n: float(people[(br == k) & land].sum()) for k, n in
                                ((1, "remaining"), (2, "rapid_rise"), (3, "breach"))},
           "g1_model_topo_vs_dem_1s": {"median_abs_m": float(np.median(b_diff)),
                                       "land_median_abs_m": float(np.median(b_diff[land])),
                                       "p90_abs_m": float(np.percentile(b_diff, 90)), "max_abs_m": float(b_diff.max())},
           "datum_offset_m": off, "zone": t["zone"]}
    dump(Path(a.out), rec)
    print(json.dumps(rec, indent=1))


# ------------------------------------------------------------------------------------------------- G4 hindcasts

NCEI_LICENCE = ("NOAA NCEI/WDS Global Historical Tsunami Database (doi:10.7289/V5PN93H7): U.S. Government work, "
                "public domain")


def cmd_obs(a) -> None:
    """Observed heights for gate G4 from NCEI's runup records of one event (paged JSON from the HazEL API, saved in
    their own folder): survey records (type 5) with a height inside the town's box, de-duplicated
    (towns.dedupe_observations). The tide-gauge records are kept apart, reported only."""
    raw = Path(a.raw)
    pages = sorted(raw.glob(f"ru_{a.event}_p*.json"))
    rows = [r for f in pages for r in json.loads(f.read_text()).get("items", [])]
    w, e, s_, n = towns.town_box(a.town)
    inbox = [r for r in rows if r.get("latitude") is not None and r.get("longitude") is not None
             and w <= float(r["longitude"]) % 360.0 <= e and s_ <= float(r["latitude"]) <= n]
    survey = [r for r in inbox if r.get("runupHt") is not None and int(r.get("typeMeasurementId") or 0) == 5]
    gauge = [r for r in inbox if r.get("runupHt") is not None and int(r.get("typeMeasurementId") or 0) == 2]
    obs = towns.dedupe_observations(survey)
    rec = {"town": a.town, "ncei_tsunami_event_id": int(a.event), "licence": NCEI_LICENCE,
           "api": "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=<id>&page=<n>",
           "pages": [{"name": f.name, "sha256": sha256(f)} for f in pages], "records_total": len(rows),
           "records_in_box": len(inbox), "records_survey_with_height": len(survey),
           "rule": {"types": "5 (post-tsunami survey) with a height; type 2 (tide gauge) reported only",
                    "dedupe_m": towns.G4["dedupe_m"], "dedupe": "same place name and height within dedupe_m: one "
                    "observation at the records' mean position"},
           "observations": obs,
           "tide_gauge_records": [{"id": int(r["id"]), "name": r["locationName"], "height_m": float(r["runupHt"]),
                                   "lat": float(r["latitude"]), "lon": float(r["longitude"])} for r in gauge]}
    dump(Path(a.out), rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "pages"}, indent=1))


def cmd_g4(a) -> None:
    """Aida's K and kappa of one hindcast run (fields.npz) against its observations (obs): the model height is the
    largest maximum surface elevation (h + B, MSL) over cells ever wet near the point (towns.model_height)."""
    f = np.load(a.fields)
    o = json.loads(Path(a.obs).read_text())
    h = np.nan_to_num(f["h"])
    eta = np.where(h > 0, h + f["B"], np.nan)
    rows = []
    for ob in o["observations"]:
        m, r = towns.model_height(ob["lat"], ob["lon"], f["lat"], f["lon"], eta, h > 0)
        rows.append({**ob, "model_m": m, "radius_m": r, "ratio": None if m is None or m <= 0 else ob["height_m"] / m})
    ok = [x for x in rows if x["ratio"] is not None]
    k, kappa = towns.aida([x["height_m"] for x in ok], [x["model_m"] for x in ok]) if ok else (None, None)
    g = towns.G4
    rec = {"event": a.event, "fields": Path(a.fields).name, "fields_sha256": sha256(Path(a.fields)),
           "obs": Path(a.obs).name, "n_obs": len(rows), "n_used": len(ok), "n_dry_in_model": len(rows) - len(ok),
           "K": k, "kappa": kappa, "pass_mark": {"K": [g["k_lo"], g["k_hi"]], "kappa_max": g["kappa_max"]},
           "pass": None if k is None else bool(g["k_lo"] <= k <= g["k_hi"] and kappa <= g["kappa_max"]),
           "datum_note": "model at MSL with no tide; NCEI survey heights are as reported by the survey",
           "rows": rows}
    dump(Path(a.out), rec)
    print(json.dumps({k_: v for k_, v in rec.items() if k_ != "rows"}, indent=1))


# ------------------------------------------------------------------------------------------------- G3 convergence

def _flood(f, land: np.ndarray, people: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Inundated land (km²) over ``land``, D0 by Jonkman (depth counted on ``land`` only), and the wet land mask."""
    lat = np.asarray(f["lat"], np.float64)
    d = float(abs(lat[1] - lat[0]))
    h = np.where(land, np.nan_to_num(f["h"]), 0.0)
    wet = land & (h > 0)
    cell_km2 = (np.radians(d) * 6371.0) ** 2 * np.cos(np.radians(lat))[:, None]
    fj = towns.jonkman(h, np.nan_to_num(f["s"]), np.nan_to_num(f["w"]), hv=np.nan_to_num(f["hs"]))
    return float((cell_km2 * wet).sum()), towns.d0(people, fj), wet


def cmd_g3(a) -> None:
    """Gate G3: the 1" run against the 1/3" run of the same row. The 1" run uses the scored rule (``deaths``): land
    and people on the town's 1" cells. In the 1/3" run each 1" cell's people are spread evenly over its sub-cells
    that are land by that run's own topography (above MHW; towns.split_people, a cell with none keeps them on its
    middle sub-cell). Depths are compared at the 1" cell centres (the middle sub-cells) over land wet in both."""
    off = towns.msl_offset(a.town)
    f1, f3, c = np.load(a.fields_1s), np.load(a.fields_third), np.load(a.cells)
    if f1["h"].shape != c["residents"].shape or not np.allclose(f1["lat"], c["lat"]):
        raise SystemExit("the 1\" fields and the cells differ")
    people = c["residents"] * a.resident_factor + (c["visitors"] * a.visitor_factor if "visitors" in c.files else 0.0)
    r = f3["h"].shape[0] // f1["h"].shape[0]
    if r != 3 or f3["h"].shape != (3 * f1["h"].shape[0], 3 * f1["h"].shape[1]):
        raise SystemExit("the 1/3\" fields do not nest in the 1\" fields")
    area1, d01, wet1 = _flood(f1, c["land"], people)
    land3 = (np.nan_to_num(f3["B"], nan=-1e9) - off) > 0
    people3, nfall = towns.split_people(people, land3, r)
    area3, d03, wet3 = _flood(f3, land3 | (people3 > 0), people3)
    k = r // 2
    both = wet1 & wet3[k::r, k::r]
    res = towns.g3_compare(area1, area3, np.nan_to_num(f1["h"])[both], np.nan_to_num(f3["h"])[k::r, k::r][both],
                           d01, d03)
    rec = {"town": a.town, "fields_1s": Path(a.fields_1s).name, "fields_1s_sha256": sha256(Path(a.fields_1s)),
           "fields_third": Path(a.fields_third).name, "fields_third_sha256": sha256(Path(a.fields_third)),
           "visitors_placed": "visitors" in c.files, "resident_factor": a.resident_factor,
           "visitor_factor": a.visitor_factor,
           "people_cells_fallback": nfall, **res}
    dump(Path(a.out), rec)
    print(json.dumps(rec, indent=1))

# ------------------------------------------------------------------------------------------------- hotel visitors

def cmd_visitors(a) -> None:
    """The town's hotel visitors per 1" cell (towns.place_visitors) from OSM lodging features (an Overpass JSON saved
    in its own folder; ODbL 1.0), added to the cells file as ``visitors``."""
    src = Path(a.osm)
    d = json.loads(src.read_text())
    props, seen = [], set()
    for e in d.get("elements", []):
        t = e.get("tags", {})
        la = e.get("lat", (e.get("center") or {}).get("lat"))
        lo = e.get("lon", (e.get("center") or {}).get("lon"))
        name = t.get("name")
        if la is None or lo is None or not name or name in seen:
            continue
        seen.add(name)
        props.append({"name": name, "osm": f"{e['type']}/{e['id']}", "tourism": t.get("tourism"),
                      "lat": float(la), "lon": float(lo), "rooms": t.get("rooms")})
    c = dict(np.load(a.cells))
    vis, rows = towns.place_visitors(props, c["lat"], c["lon"], c["land"], c["zone_standard"], a.town)
    c["visitors"] = vis
    np.savez_compressed(a.out_cells, **c)
    v = towns.VISITORS[a.town]
    rec = {"town": a.town, "total": v["total"], "factor": v["factor"], "radius_m": v["radius_m"],
           "default_rooms": v["default_rooms"], "osm_file_sha256": sha256(src),
           "osm_licence": "OpenStreetMap contributors, ODbL 1.0 (the visitors layer is a derived database)",
           "rooms_source": "OSM rooms tag; else DLNR (2014) Tourism Market Study, Banyan Drive, Hilo, Table 19 "
                           "(Munekiyo & Hiraga for the State of Hawaii DLNR; room counts used as facts); else the default",
           "properties_named": len(props), "properties_in_standard_zone": len(rows),
           "rooms_total": sum(r["rooms"] for r in rows), "visitors_placed": float(vis.sum()),
           "visitors_extreme_band": float(vis[c["zone_extreme"] & ~c["zone_standard"]].sum()),
           "cells_with_visitors": int((vis > 0).sum()),
           "properties": [{k: r[k] for k in ("name", "osm", "tourism", "rooms", "rooms_source", "visitors", "cells")}
                          for r in rows]}
    dump(Path(a.out), rec)
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------------------------------------- the town bank draw

BASIS = {"aleutians_zone": "aleutians_zone", "cascadia_zone": "cascadia_zone", "japan_trench_r18": "japan_trench_r18",
         "kuril_kamchatka_r14": "kuril_kamchatka_r14", "peru_chile_r14": "peru_chile_r14"}


def _basis_of(cat_name: str) -> str:
    return next(b for k, b in BASIS.items() if f"oracle_catalogue_{k}_" in cat_name)


def cmd_draw(a) -> None:
    """The town bank's rows (towns.draw_rows) from the crest tables of the season catalogues, with each row's run
    length (ETA + 6 h), its expected cost (towns.est_core_h, an estimate) and G3's row (the drawn row with the largest
    Tier-1 crest)."""
    frame, srcs = [], []
    for spec in a.crest:
        cat, path = spec.split("=", 1)
        z = np.load(path)
        srcs.append({"catalogue": cat, "crest_file": Path(path).name, "crest_sha256": sha256(Path(path)),
                     "rows": int(z["index"].size), "site_factor": float(z["site_factor"])})
        for k in range(z["index"].size):
            frame.append({"catalogue": cat, "basis": _basis_of(cat), "row": int(z["index"][k]),
                          "mw": float(z["mw"][k]), "hypo": [float(x) for x in z["hypo"][k]],
                          "peak": float(z["peak"][k]), "Z": float(z["Z"][k]), "eta_s": float(z["eta"][k])})
    rows = towns.draw_rows(frame)
    from tsunamisim_v2 import catalogue as C
    for r in rows:
        if not np.isfinite(r["eta_s"]):          # below the screen: the ETA was not computed by crest
            zt = next(zz for zz in C.zone_table(C.receiver_ids(_receivers())) if zz["zone_id"] == towns.TOWNS[a.town]["zone"])
            r["eta_s"] = float(C.zone_etas(r["hypo"][0], r["hypo"][1], r["mw"], [zt])[0])
        r["hours"] = float(np.ceil((r["eta_s"] / 3600.0 + towns.DRAW["after_h"]) * 10.0 - 1e-9) / 10.0)
        r["est_core_h"] = towns.est_core_h(r["hours"])
        if not np.isfinite(r["Z"]):              # below the screen: Z was not computed (null in the JSON, not NaN)
            r["Z"] = None
    fit = [r for r in rows if r["stratum"] != "below_screen"]
    g3 = max(fit, key=lambda r: r["Z"])
    usd = towns.COST["usd_per_core_h"]
    bank_ch = sum(r["est_core_h"] for r in rows)
    g3_ch = towns.est_core_h(g3["hours"], third=True)
    per = {}
    for r in rows:
        q = per.setdefault(r["stratum"], {})
        q[r["basis"]] = q.get(r["basis"], 0) + 1
    rec = {"town": a.town, "seed": towns.DRAW["seed"], "strata": towns.DRAW["strata"], "frame_rows": len(frame),
           "frame_by_stratum": {s[0]: sum(1 for r in frame if np.isfinite(r[s[1]]) and s[2] <= r[s[1]] < s[3])
                                for s in towns.DRAW["strata"]},
           "sources": srcs, "rule": "catalogue rows only (no season episode list is read); strata in order, uniform "
           "without replacement, numpy PCG64(seed), frame sorted by (catalogue, row)",
           "drawn_by_stratum_and_basis": per, "g3_row": {k: g3[k] for k in ("catalogue", "basis", "row", "mw", "Z", "hours")},
           "projection": {"model": towns.COST, "bank_core_h": round(bank_ch, 1), "bank_usd": round(bank_ch * usd, 2),
                          "g3_core_h": g3_ch, "g3_usd": round(g3_ch * usd, 2),
                          "note": "estimates from the scratch run's measured rate (shared box: an upper figure)"},
           "rows": rows}
    dump(Path(a.out), rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "rows"}, indent=1))


def _receivers() -> list[dict]:
    return json.loads((ROOT / "data" / "v2" / "greens" / "receivers_pacific_4m.json").read_text())["receivers"]   # as the pilot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("topo")
    p.add_argument("--town", default="hilo")
    p.add_argument("--dem", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--margin", type=float, default=0.02)
    p = sub.add_parser("topo-r1")
    p.add_argument("--town", default="hilo")
    p.add_argument("--dem", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--margin", type=float, default=0.02)
    p = sub.add_parser("post-r1")
    p.add_argument("--run", required=True, help="an R1 town run's case folder")
    p = sub.add_parser("c3series")
    p.add_argument("--run", required=True, help="a town run's case folder (after post)")
    p = sub.add_parser("pop")
    p.add_argument("--town", default="hilo")
    p.add_argument("--dem", required=True)
    p.add_argument("--tiger", required=True, help="folder with the state's tl_2020_SS_tabblock20 .shp and .dbf")
    p.add_argument("--tiger-sha256", default="", help="the TIGER zip's sha256, recorded")
    p.add_argument("--zone-std", required=True)
    p.add_argument("--zone-ext", required=True)
    p.add_argument("--margin", type=float, default=0.03)
    p.add_argument("--out", required=True)
    p = sub.add_parser("crest")
    p.add_argument("--town", default="hilo")
    p.add_argument("--store", required=True)
    p.add_argument("--catalogue", required=True)
    p.add_argument("--params", default="aleutians_zone", help="prior params naming the site-factor table")
    p.add_argument("--min-peak", type=float, default=0.3)
    p.add_argument("--out", required=True)
    p = sub.add_parser("post")
    p.add_argument("--run", required=True, help="the town run's case folder")
    p = sub.add_parser("deaths")
    p.add_argument("--town", default="hilo")
    p.add_argument("--fields", required=True)
    p.add_argument("--cells", required=True)
    p.add_argument("--resident-factor", type=float, default=1.1)
    p.add_argument("--visitor-factor", type=float, default=1.1, help="V1's E2 applies 1.1 to visitors too")
    p.add_argument("--out", required=True)
    p = sub.add_parser("g2")
    p.add_argument("--town-run", required=True)
    p.add_argument("--ref-run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("obs")
    p.add_argument("--town", default="hilo")
    p.add_argument("--raw", required=True, help="folder of NCEI runup pages ru_<event>_p<n>.json")
    p.add_argument("--event", required=True, help="NCEI tsunami event id (2011 Tohoku 5413, 1960 Chile 1902)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("g4")
    p.add_argument("--event", required=True)
    p.add_argument("--fields", required=True)
    p.add_argument("--obs", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("g3")
    p.add_argument("--town", default="hilo")
    p.add_argument("--fields-1s", required=True)
    p.add_argument("--fields-third", required=True)
    p.add_argument("--cells", required=True)
    p.add_argument("--resident-factor", type=float, default=1.1)
    p.add_argument("--visitor-factor", type=float, default=1.1, help="V1's E2 applies 1.1 to visitors too")
    p.add_argument("--out", required=True)
    p = sub.add_parser("visitors")
    p.add_argument("--town", default="hilo")
    p.add_argument("--osm", required=True, help="Overpass JSON of the box's lodging (tourism=*) features")
    p.add_argument("--cells", required=True)
    p.add_argument("--out-cells", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("draw")
    p.add_argument("--town", default="hilo")
    p.add_argument("--crest", action="append", required=True, help="CATALOGUE_FILE=CREST.npz, once per catalogue")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"topo-r1": cmd_topo_r1, "post-r1": cmd_post_r1, "c3series": cmd_c3series, "draw": cmd_draw, "visitors": cmd_visitors, "g3": cmd_g3, "obs": cmd_obs, "g4": cmd_g4, "topo": cmd_topo, "pop": cmd_pop, "crest": cmd_crest, "g2": cmd_g2, "post": cmd_post, "deaths": cmd_deaths}[a.cmd](a)


if __name__ == "__main__":
    main()
