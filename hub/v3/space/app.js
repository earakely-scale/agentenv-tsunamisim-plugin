// TsunamiSimEnv replay viewer. Data: data/index.json, data/prompts.json and data/replays/<event>__<tag>.json,
// built by scripts/hub_space.py --config (scripts/hub_space_v2.py). Times in replays are seconds from the
// earthquake's origin. A simulated replay (simulated: true) adds the oracle's posterior, regret, the agent's view and the seismic desk (seismic: picks and magnitudes; the
// seismograms, shared by an event's players, are in data/seismic/<event>.json). A real-event replay may carry ptwc:
// PTWC's real warnings at the seven zones PTWC warns directly, drawn as a strip above the player's band, and the
// 7-zone numbers beside the score. It is a comparison with what the warning centre did, never a human score.
'use strict';
const LV = ['#3d5a78', '#ffe066', '#ffb347', '#ff5c8a'];
const LVN = ['none', 'advisory', 'warning', 'major'];
const $ = id => document.getElementById(id);
const SEIS = '#7ee2b8';
const S = { waves: null, r0: 0, r1: 1, index: null, land: null, prompts: {}, rep: null, t: 0, playing: false, sel: null, last: 0 };

function fmtRel(s) { const sg = s < 0 ? '−' : '+', a = Math.abs(s); const h = Math.floor(a / 3600), m = Math.floor(a % 3600 / 60); return `T${sg}${h}:${String(m).padStart(2, '0')}`; }
function fmtUTC(originUtc, s) { const d = new Date(Date.parse(originUtc) + s * 1000); return d.toISOString().slice(5, 16).replace('T', ' ') + 'Z'; }
function num(x, d = 2) { return x == null || !isFinite(x) ? '—' : (+x).toFixed(d); }
function escapeHTML(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return r.json(); }
async function getJSONOr(u, dflt) { try { return await getJSON(u); } catch (e) { return dflt; } }

// ---- map projection: Pacific-centred equirectangular ----
const VIEW = { lon0: 95, lon1: 295, lat0: 66, lat1: -62 };
function unwrap(lon) { let l = lon; while (l < VIEW.lon0 - 60) l += 360; while (l > VIEW.lon0 + 300) l -= 360; return l; }
function proj(cv, lon, lat) {
  const w = cv.width, h = cv.height;
  return [(unwrap(lon) - VIEW.lon0) / (VIEW.lon1 - VIEW.lon0) * w, (VIEW.lat0 - lat) / (VIEW.lat0 - VIEW.lat1) * h];
}
function sizeCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return dpr;
}

function drawLand(ctx, cv) {
  ctx.fillStyle = '#16395c'; ctx.strokeStyle = 'rgba(143,211,255,.25)'; ctx.lineWidth = 1;
  for (const f of S.land.land.features) {
    const polys = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
    for (const poly of polys) for (const ring of poly) {
      for (const shift of [-360, 0, 360]) {
        ctx.beginPath(); let prev = null;
        ring.forEach(([lon, lat], i) => {
          let L = lon + shift;
          if (prev !== null) { while (L - prev > 180) L -= 360; while (prev - L > 180) L += 360; }
          prev = L;
          const x = (L - VIEW.lon0) / (VIEW.lon1 - VIEW.lon0) * cv.width, y = (VIEW.lat0 - lat) / (VIEW.lat0 - VIEW.lat1) * cv.height;
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        });
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }
    }
  }
}

function levelAt(steps, t) { let l = 0; if (!steps) return 0; for (const [ts, lv] of steps) { if (ts <= t) l = lv; else break; } return l; }
function shownPage(t) { const av = S.rep && S.rep.agent_view; if (!av) return null; let p = null; for (const q of av.pages) { if (q.t <= t) p = q; else break; } return p; }

function drawMap() {
  const cv = $('map'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), R = S.rep;
  ctx.fillStyle = '#061a2e'; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.strokeStyle = 'rgba(143,211,255,.06)'; ctx.lineWidth = 1;
  for (let lon = 100; lon <= 290; lon += 20) { const [x] = proj(cv, lon, 0); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cv.height); ctx.stroke(); }
  for (let lat = -60; lat <= 60; lat += 20) { const [, y] = proj(cv, 180, lat); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cv.width, y); ctx.stroke(); }
  if (S.land) drawLand(ctx, cv);
  if (!R) return;
  const t = S.t;
  if (R.isochrones) {
    for (const iso of R.isochrones) {
      if (iso.t > t) continue;
      const fresh = Math.max(0, 1 - (t - iso.t) / 5400);
      ctx.strokeStyle = `rgba(143,211,255,${0.12 + 0.5 * fresh})`; ctx.lineWidth = (1 + 1.5 * fresh) * dpr;
      for (const line of iso.lines) { ctx.beginPath(); line.forEach(([lon, lat], i) => { const [x, y] = proj(cv, lon, lat); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); }
    }
  }
  const [ex, ey] = proj(cv, R.event.lon, R.event.lat);
  ctx.save(); ctx.translate(ex, ey); ctx.fillStyle = R.simulated ? '#c9a8ff' : '#fff'; ctx.beginPath();
  for (let i = 0; i < 10; i++) { const r = (i % 2 ? 4 : 10) * dpr, a = Math.PI / 5 * i - Math.PI / 2; ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r); }
  ctx.closePath(); ctx.fill(); ctx.restore();
  if (R.seismic && S.waves) {
    const picked = new Set(R.seismic.picks.filter(p => p.at <= t).map(p => p.id));
    for (const s of S.waves.stations) {
      const [x, y] = proj(cv, s.lon, s.lat), on = picked.has(s.id), r = (on ? 5 : 3.5) * dpr;
      ctx.fillStyle = on ? SEIS : 'rgba(126,226,184,.4)'; ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); ctx.fill();
    }
  }
  for (const z of R.zones) {
    const [x, y] = proj(cv, z.lon, z.lat), lv = levelAt(R.levels[z.id], t);
    const arrived = z.truth && z.truth.T_z != null && t >= z.truth.T_z;
    const r = (z.id === S.sel ? 8 : 6) * dpr;
    if (arrived && z.truth.observed) { ctx.strokeStyle = LV[z.truth.level]; ctx.lineWidth = 3 * dpr; ctx.beginPath(); ctx.arc(x, y, r + 4 * dpr, 0, 7); ctx.stroke(); }
    ctx.fillStyle = LV[lv]; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
    ctx.strokeStyle = z.id === S.sel ? '#fff' : 'rgba(6,26,46,.9)'; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
  }
  const prod = R.log.filter(e => e.kind === 'product' && e.t <= t).length;
  let clock = `${fmtRel(t)}<br>${fmtUTC(R.event.origin_utc, t)}${R.simulated ? ' (log)' : ''}<br>${prod} product${prod === 1 ? '' : 's'} issued`;
  const pg = shownPage(t);
  if (pg && pg.shown_utc) clock += `<br><span class="ag">agent's last page: ${escapeHTML(pg.shown_utc.slice(5, 19).replace('T', ' '))}Z</span>`;
  $('clock').innerHTML = clock;
}

function chartFrame(cv, dpr, R, top = 0) {
  const pad = { l: 44 * dpr, r: 10 * dpr, t: (10 + top) * dpr, b: 22 * dpr };
  const W = cv.width - pad.l - pad.r, H = cv.height - pad.t - pad.b, t0 = S.r0, t1 = S.r1;
  return { pad, W, H, t0, t1, X: t => pad.l + (t - t0) / (t1 - t0) * W };
}
function hourTicks(ctx, cv, dpr, F) {
  ctx.fillStyle = '#7590ad'; ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`;
  if (F.t1 - F.t0 <= 7200) { minuteTicks(ctx, cv, dpr, F); return; }
  for (let h = Math.ceil(F.t0 / 3600); h * 3600 <= F.t1; h += Math.max(1, Math.round((F.t1 - F.t0) / 3600 / 12))) ctx.fillText(`+${h}h`, F.X(h * 3600) - 8 * dpr, cv.height - 6 * dpr);
}

function minuteTicks(ctx, cv, dpr, F) {
  ctx.fillStyle = '#7590ad'; ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`;
  const span = (F.t1 - F.t0) / 60, step = [1, 2, 5, 10, 15, 30, 60].find(s => span / s <= F.W / dpr / 52) || 60;
  for (let m = Math.ceil(F.t0 / 60 / step) * step; m * 60 <= F.t1 - 1; m += step) ctx.fillText(m === 0 ? 'origin' : `${m > 0 ? '+' : '−'}${Math.abs(m)}m`, F.X(m * 60) - (m === 0 ? 0 : 8 * dpr), cv.height - 6 * dpr);
}

// ---- the seismic desk: seismograms as far as they had reached the desk, and every magnitude against time ----
function drawSeis() {
  const R = S.rep, Q = R && R.seismic, W = S.waves;
  if (!Q || !W) return;
  const cv = $('seis'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), B = W.bands[$('band').value];
  ctx.fillStyle = '#0c2b4a'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!B || !B.traces.length) return;
  const n = B.traces[0].lo.length, pad = { l: 92 * dpr, r: 8 * dpr, t: 6 * dpr, b: 22 * dpr };
  const F = { t0: B.t0, t1: B.t0 + n * B.dt, W: cv.width - pad.l - pad.r }, H = cv.height - pad.t - pad.b, row = H / B.traces.length;
  F.X = t => pad.l + (t - F.t0) / (F.t1 - F.t0) * F.W;
  const info = Object.fromEntries(W.stations.map(s => [s.id, s]));
  B.traces.forEach((tr, k) => {
    const y0 = pad.t + (k + 0.5) * row, amp = row * 0.46, s = info[tr.id], until = S.t - s.latency_s;
    ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`; ctx.fillStyle = '#a9bfd6';
    ctx.fillText(tr.id, 4 * dpr, y0 + (row > 26 * dpr ? 0 : 4 * dpr));
    if (row > 26 * dpr) { ctx.fillStyle = '#7590ad'; ctx.fillText(`${num(s.deg, 1)}°`, 4 * dpr, y0 + 12 * dpr); }
    ctx.strokeStyle = 'rgba(169,191,214,.14)'; ctx.lineWidth = dpr; ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(pad.l + F.W, y0); ctx.stroke();
    ctx.strokeStyle = '#8fd3ff'; ctx.lineWidth = Math.max(dpr, F.W / n); ctx.beginPath();
    for (let i = 0; i < n; i++) { const t = B.t0 + (i + 1) * B.dt; if (t > until) break; if (tr.lo[i] == null) continue;
      const x = F.X(t - B.dt / 2); ctx.moveTo(x, y0 - tr.hi[i] / 100 * amp - 0.5 * dpr); ctx.lineTo(x, y0 - tr.lo[i] / 100 * amp + 0.5 * dpr); }
    ctx.stroke();
    const mark = (t, col, dash) => { if (t < F.t0 || t > F.t1) return; ctx.strokeStyle = col; ctx.lineWidth = 1.8 * dpr; ctx.setLineDash(dash ? [3 * dpr, 3 * dpr] : []); ctx.beginPath(); ctx.moveTo(F.X(t), y0 - row * 0.48); ctx.lineTo(F.X(t), y0 + row * 0.48); ctx.stroke(); ctx.setLineDash([]); };
    if (Q.predicted_p[tr.id] != null && S.t >= R.t_page) mark(Q.predicted_p[tr.id], 'rgba(230,238,246,.75)', true);
    const mine = Q.picks.filter(p => p.id === tr.id && p.at <= S.t);
    if (mine.length) mark(mine[mine.length - 1].t, SEIS, false);
  });
  if (S.t >= F.t0 && S.t <= F.t1) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2 * dpr; ctx.beginPath(); ctx.moveTo(F.X(S.t), pad.t); ctx.lineTo(F.X(S.t), pad.t + H); ctx.stroke(); }
  minuteTicks(ctx, cv, dpr, F);
}

function drawMag() {
  const R = S.rep, Q = R && R.seismic;
  if (!Q) return;
  const cv = $('mag'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), M = Q.magnitudes;
  ctx.fillStyle = '#0c2b4a'; ctx.fillRect(0, 0, cv.width, cv.height);
  const pad = { l: 44 * dpr, r: 12 * dpr, t: 10 * dpr, b: 22 * dpr }, W = cv.width - pad.l - pad.r, H = cv.height - pad.t - pad.b;
  const F = { t0: 0, t1: 3600, W, X: t => pad.l + t / 3600 * W };
  const inH = M.filter(m => m.t <= F.t1), vals = inH.map(m => m.mw).concat(Q.mw_true == null ? [] : [Q.mw_true]);
  const lo = Math.floor((Math.min(...vals, 7) - 0.2) * 2) / 2, hi = Math.ceil((Math.max(...vals, 8) + 0.2) * 2) / 2, Y = v => pad.t + (hi - v) / (hi - lo) * H;
  ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`; ctx.lineWidth = dpr;
  for (let v = lo; v <= hi + 1e-9; v += 0.5) { ctx.strokeStyle = 'rgba(169,191,214,.2)'; ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(pad.l + W, Y(v)); ctx.stroke(); ctx.fillStyle = '#7590ad'; ctx.fillText(`M${v.toFixed(1)}`, 4 * dpr, Y(v) + 4 * dpr); }
  if (Q.mw_true != null) { ctx.strokeStyle = 'rgba(230,238,246,.75)'; ctx.setLineDash([4 * dpr, 4 * dpr]); ctx.beginPath(); ctx.moveTo(pad.l, Y(Q.mw_true)); ctx.lineTo(pad.l + W, Y(Q.mw_true)); ctx.stroke(); ctx.setLineDash([]); }
  const taken = [];                    // label boxes already drawn, so labels do not overlap
  for (const m of inH) {
    if (m.t > S.t) continue;
    const x = F.X(m.t), y = Y(m.mw), own = m.by === 'player';
    ctx.fillStyle = own ? SEIS : '#a9bfd6'; ctx.beginPath(); own ? ctx.arc(x, y, 4.5 * dpr, 0, 7) : ctx.rect(x - 4 * dpr, y - 4 * dpr, 8 * dpr, 8 * dpr); ctx.fill();
    const txt = `${m.kind} ${num(m.mw, 1)}`, w = ctx.measureText(txt).width, right = x + 8 * dpr + w > pad.l + W;
    const bx = right ? x - 8 * dpr - w : x + 8 * dpr;
    for (const dy of [0, -14, 14, -28, 28]) { const by = y + 4 * dpr + dy * dpr;
      if (by < pad.t + 9 * dpr || by > pad.t + H || taken.some(q => bx < q[0] + q[2] && q[0] < bx + w && Math.abs(q[1] - by) < 12 * dpr)) continue;
      taken.push([bx, by, w]); ctx.fillText(txt, bx, by); break; }
  }
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2 * dpr; if (S.t <= F.t1) { ctx.beginPath(); ctx.moveTo(F.X(S.t), pad.t); ctx.lineTo(F.X(S.t), pad.t + H); ctx.stroke(); }
  minuteTicks(ctx, cv, dpr, F);
  const later = M.filter(m => m.t > F.t1).length;
  $('magNote').textContent = `When each value reached the desk or was computed, first hour.${later ? ` ${later} later solution${later === 1 ? '' : 's'} not shown.` : ''}`;
}

function drawChart() {
  const cv = $('chart'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), R = S.rep;
  ctx.fillStyle = '#0c2b4a'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!R || !S.sel) return;
  const z = R.zones.find(q => q.id === S.sel), ser = R.series[S.sel];
  const pz = R.score && R.score.per_zone ? R.score.per_zone[S.sel] : null;
  const rz = R.regret && R.regret.per_zone ? R.regret.per_zone[S.sel] : null;
  const word = R.simulated ? 'simulated' : 'measured';
  const pw = R.ptwc && R.ptwc.zones.includes(S.sel) && R.player.tag !== 'R5' ? R.ptwc : null;
  $('chartNote').textContent = 'Click a zone on the map to see its gauge. Shaded band: the level the player had in effect.' +
    (pw ? ' Top strip: PTWC\'s real warnings at this zone.' : R.ptwc && R.player.tag !== 'R5' ? ' PTWC\'s real warnings are drawn for its seven US zones (Hawaii, Guam, American Samoa).' : '');
  $('chartTitle').textContent = z ? `${z.name}${z.truth && z.truth.observed ? ` · ${word} H2 ${num(z.truth.H2)} m, crest ${num(z.truth.Z)} m → ${LVN[z.truth.level]}${z.truth.censored ? ' (gauge lost; a lower bound)' : ''}${pz != null ? ` · cost here ${num(pz, 2)}` : ''}${rz != null ? ` · regret here ${num(rz, 2)}` : ''}` : ` · not scored (${(z.truth && z.truth.reason) || 'no usable gauge record'})`}` : 'Tide gauge';
  const F = chartFrame(cv, dpr, R, pw ? 12 : 0), { pad, W, H, t0, t1, X } = F;
  const sc = ser && ser.scale ? ser.scale : 1;
  let ymax = 0.5; if (ser) for (const v of ser.resid) if (v != null) ymax = Math.max(ymax, Math.abs(v * sc));
  ymax = Math.min(Math.max(ymax * 1.1, 0.5), 8); const Y = v => pad.t + H / 2 - v / ymax * H / 2;
  const steps = R.levels[S.sel] || [];
  for (let i = 0; i < steps.length; i++) {
    const [ts, lv] = steps[i], te = i + 1 < steps.length ? steps[i + 1][0] : t1;
    if (lv > 0 && ts < t1 && te > t0) { ctx.fillStyle = LV[lv] + '55'; ctx.fillRect(X(Math.max(ts, t0)), pad.t, X(Math.min(te, t1)) - X(Math.max(ts, t0)), H); }
  }
  if (pw) {   // PTWC's real warnings at this zone: a thin strip above the player's band
    const ps = pw.levels[S.sel] || [], y0 = 5 * dpr, h = 8 * dpr;
    ctx.fillStyle = LV[0] + '88'; ctx.fillRect(pad.l, y0, W, h);
    for (let i = 0; i < ps.length; i++) {
      const [ts, lv] = ps[i], te = i + 1 < ps.length ? ps[i + 1][0] : t1;
      if (lv > 0 && ts < t1 && te > t0) { ctx.fillStyle = LV[lv]; ctx.fillRect(X(Math.max(ts, t0)), y0, X(Math.min(te, t1)) - X(Math.max(ts, t0)), h); }
    }
    ctx.font = `${10 * dpr}px ui-monospace,Menlo,monospace`; ctx.fillStyle = '#a9bfd6'; ctx.fillText('PTWC', 4 * dpr, y0 + h - 1 * dpr);
  }
  ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`; ctx.fillStyle = '#7590ad';
  for (const th of [0.3, 1, 3]) { if (th > ymax) continue; ctx.strokeStyle = 'rgba(169,191,214,.25)'; ctx.setLineDash([4 * dpr, 4 * dpr]);
    for (const s of [1, -1]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(s * th)); ctx.lineTo(pad.l + W, Y(s * th)); ctx.stroke(); }
    ctx.setLineDash([]); ctx.fillText(`${th} m`, 4 * dpr, Y(th) + 4 * dpr); }
  ctx.strokeStyle = 'rgba(169,191,214,.4)'; ctx.beginPath(); ctx.moveTo(pad.l, Y(0)); ctx.lineTo(pad.l + W, Y(0)); ctx.stroke();
  if (ser) {
    ctx.strokeStyle = '#8fd3ff'; ctx.lineWidth = 1.3 * dpr; ctx.beginPath(); let pen = false;
    ser.resid.forEach((v, i) => { const t = ser.t0 + i * ser.dt; if (v == null || t < t0 || t > t1) { pen = false; return; }
      const x = X(t), y = Y(v * sc); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; });
    ctx.stroke();
  } else { ctx.fillStyle = '#a9bfd6'; ctx.fillText('no gauge series for this zone', pad.l + 10 * dpr, pad.t + 34 * dpr); }
  if (z && z.eta != null) { const lab = R.simulated ? 'arrival' : 'ETA';
    ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.setLineDash([2 * dpr, 3 * dpr]); ctx.beginPath(); ctx.moveTo(X(z.eta), pad.t); ctx.lineTo(X(z.eta), pad.t + H); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = '#a9bfd6'; ctx.fillText(lab, X(z.eta) + 3 * dpr, pad.t + 12 * dpr); }
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2 * dpr; ctx.beginPath(); ctx.moveTo(X(S.t), pad.t); ctx.lineTo(X(S.t), pad.t + H); ctx.stroke();
  hourTicks(ctx, cv, dpr, F);
}

// ---- the oracle's posterior at the selected zone (simulated events) ----
function drawPost() {
  const R = S.rep, O = R && R.oracle;
  if (!O) return;
  const cv = $('post'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d');
  ctx.fillStyle = '#0c2b4a'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!S.sel) return;
  const z = R.zones.find(q => q.id === S.sel);
  $('postTitle').textContent = `The oracle's posterior${z ? ' · ' + z.name : ''}`;
  const F = chartFrame(cv, dpr, R), { pad, W, X } = F;
  const strip = 9 * dpr, gap = 4 * dpr, H = F.H - 2 * (strip + gap);
  const Y = v => pad.t + H - v / 100 * H;
  ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`;
  for (const v of [0, 50, 100]) { ctx.strokeStyle = 'rgba(169,191,214,.2)'; ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(pad.l + W, Y(v)); ctx.stroke(); ctx.fillStyle = '#7590ad'; ctx.fillText(`${v}%`, 4 * dpr, Y(v) + (v ? 4 : -2) * dpr); }
  const p = O.p[S.sel];
  if (p) {
    p.forEach((ser, k) => {            // widest first, so lines that coincide (often at 0% or 100%) all stay visible
      ctx.strokeStyle = LV[k + 1]; ctx.lineWidth = (3.2 - k) * dpr; ctx.beginPath(); let pen = false;
      ser.forEach((v, i) => { const t = O.t0 + i * O.step_s; if (t < F.t0 || t > F.t1) { pen = false; return; } const x = X(t), y = Y(v); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; });
      ctx.stroke();
    });
  } else { ctx.fillStyle = '#a9bfd6'; ctx.fillText('below 5% at every threshold for the whole episode', pad.l + 10 * dpr, pad.t + 20 * dpr); }
  const band = (steps, y0, label) => {
    ctx.fillStyle = LV[0] + '88'; ctx.fillRect(pad.l, y0, W, strip);
    (steps || []).forEach(([ts, lv], i) => { const te = i + 1 < steps.length ? steps[i + 1][0] : F.t1; if (lv > 0 && ts < F.t1 && te > F.t0) { ctx.fillStyle = LV[lv]; ctx.fillRect(X(Math.max(ts, F.t0)), y0, X(Math.min(te, F.t1)) - X(Math.max(ts, F.t0)), strip); } });
    ctx.fillStyle = '#a9bfd6'; ctx.fillText(label, 4 * dpr, y0 + strip - 1 * dpr);
  };
  band(O.bayes_levels[S.sel], pad.t + H + gap, 'Bayes');
  band(R.levels[S.sel], pad.t + H + gap + strip + gap, 'player');
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2 * dpr; ctx.beginPath(); ctx.moveTo(X(S.t), pad.t); ctx.lineTo(X(S.t), pad.t + F.H); ctx.stroke();
  hourTicks(ctx, cv, dpr, F);
}

// ---- the desk log (the log's words) and the agent's view ----
function renderLog() {
  const R = S.rep, ol = $('log'); ol.innerHTML = '';
  for (const e of R.log) {
    const li = document.createElement('li'); li.dataset.t = e.t;
    li.innerHTML = `<span class="t">${fmtRel(e.t)}</span><span class="k ${e.kind}">${e.kind}</span>${escapeHTML(e.title || '')}${e.detail ? `<span class="d">${escapeHTML(e.detail)}</span>` : ''}`;
    ol.appendChild(li);
  }
}
function renderAgent() {
  const R = S.rep, av = R.agent_view, ol = $('pages');
  $('agentCard').hidden = !av; ol.innerHTML = '';
  if (!av) return;
  const fid = av.fidelity || {};
  $('agentNote').textContent = [
    `Rebuilt by playing the log's requests again through the presentation layer ${av.present_version}: dates moved by ${av.offset_days} days, console words, the displayed clock.`,
    av.present_record_in_log ? (av.matches_log_present ? 'Matches the presentation the log records.' : 'Differs from the presentation the log records.') : (av.note || ''),
    fid.logged_only ? `${fid.logged_only} seismic requests are shown as the log has them (this build cannot replay them).` : '',
    fid.desk_from_log ? `${fid.desk_from_log} seismic desk answers are the log's own, not run again${fid.desk_full ? `; ${fid.desk_full} of them exactly as the agent received them` : ''}${fid.desk_cut_in_log ? `; the log keeps only the first 4 kB of ${fid.desk_cut_in_log} of them, with the episode's internal times` : ''}.` : '',
    fid.differ ? `${fid.differ} of ${fid.calls} re-run outputs differ from the log (first: ${fid.first}).` : `All ${fid.calls} re-run outputs match the log.`,
  ].filter(Boolean).join(' ');
  for (const pg of av.pages) {
    const li = document.createElement('li'); li.dataset.t = pg.t;
    const reqs = (pg.requests || []).map(q => `<details class="req"${q.full ? ` data-full="${escapeHTML(q.full.sha256)}"` : ''}><summary>${escapeHTML(q.name)} <span class="a">${escapeHTML(JSON.stringify(q.args || {}))}</span>${q.cut_in_log ? ' <span class="a">(cut short in the log)</span>' : ''}${q.full ? ` <span class="a">(${Math.round(q.full.bytes / 1024)} kB)</span>` : ''}</summary><pre class="pre">${escapeHTML(q.result)}</pre></details>`).join('');
    const notes = (pg.notes || []).map(n => `<div class="say">${escapeHTML(n)}</div>`).join('');
    const con = (pg.console || []).map(c => `<div class="con">${escapeHTML(c)}</div>`).join('');
    li.innerHTML = `<div class="ph"><span class="t">${fmtRel(pg.t)}</span><b>Page ${pg.turn}</b> · shown as ${escapeHTML((pg.shown_utc || '').replace('T', ' '))} · ${(pg.requests || []).length} request${(pg.requests || []).length === 1 ? '' : 's'}</div><pre class="pre">${escapeHTML(pg.text || '')}</pre>${notes}${reqs}${con}`;
    // a long desk answer is loaded only when its request is opened
    for (const d of li.querySelectorAll('details[data-full]')) {
      d.addEventListener('toggle', async () => {
        if (!d.open || d.dataset.loaded) return;
        d.dataset.loaded = '1';
        const pre = d.querySelector('pre');
        try {
          const r = await fetch(`data/shown/${d.dataset.full}.txt`);
          if (!r.ok) throw new Error(r.status);
          pre.textContent = await r.text();
        } catch (e) { pre.textContent += ` (the full answer did not load: ${e.message})`; }
      });
    }
    ol.appendChild(li);
  }
}
function updateLists() {
  for (const id of ['log', 'pages']) {
    let lastShown = null;
    for (const li of $(id).children) { const fut = +li.dataset.t > S.t; li.classList.toggle('future', fut); if (!fut) lastShown = li; }
    if (lastShown && S.playing) lastShown.scrollIntoView({ block: 'nearest' });
  }
}

function renderBanner() {
  const R = S.rep, b = $('simBanner');
  b.hidden = !R.simulated;
  if (!R.simulated) return;
  const s = R.season || {};
  b.innerHTML = `<b>SIMULATED</b> · ${escapeHTML(s.zone || '')}, M${R.event.mw == null ? '?' : num(R.event.mw, 1)} · season <code>${escapeHTML(s.name || '')}</code> (${escapeHTML(s.role || '')})${s.label === 'DRY RUN' ? '<span class="dry">DRY RUN: not a result</span>' : ''}${R.seismic && R.seismic.stand_in ? '<span class="dry">STAND-IN: made-up seismograms and a scripted player</span>' : ''}<br>This earthquake and tsunami never happened. The agent was not told it was simulated: "What the agent saw" shows its view; the map, the desk log and the scores use the log's own times and words.`;
}

function renderScore() {
  const R = S.rep, sc = R.score || {}, rg = R.regret;
  const rBlock = rg ? `<div class="big r"><div><b>${num(rg.R, 2)}</b><span>regret R</span></div><div><b>${num(rg.R_idle, 2)}</b><span>R(idle)</span></div><div><b>${rg.ratio == null ? '—' : num(rg.ratio, 3)}</b><span>R / R(idle)</span></div>${rg.score == null ? '' : `<div><b>${num(rg.score, 3)}</b><span>score (0 to 1)</span></div><div><b>${num(rg.score_raw, 3)}</b><span>before the floor at 0</span></div>`}</div>` : '';
  $('score').innerHTML = `<h3>${escapeHTML(R.player.name)} · ${escapeHTML(R.simulated ? (R.season && R.season.zone ? R.season.zone + ' (simulated)' : 'simulated') : R.event.name)}</h3>${rBlock}
  <div class="big"><div><b>${num(sc.C, 1)}</b><span>cost C</span></div><div><b>${num(sc.miss, 1)}</b><span>miss cost</span></div>
  <div><b>${num(sc.fa, 1)}</b><span>false-alarm cost</span></div><div><b>${sc.S == null ? '—' : num(sc.S, 2)}</b><span>skill vs idle</span></div></div>
  <p class="note">${R.zones.filter(z => z.truth && z.truth.observed).length} zones scored · ${R.log.filter(e => e.kind === 'product').length} products · ${R.player.n_tool_calls != null ? R.player.n_tool_calls : R.log.filter(e => e.kind === 'tool').length} tool calls${R.player.kind === 'model' ? '' : ' · reference policy'}${R.player.end_reason && R.player.end_reason !== 'horizon' ? ` · ended early: ${escapeHTML(R.player.end_reason)}` : ''}${R.player.error ? ` · error: ${escapeHTML(R.player.error)}` : ''}</p>${(R.warnings || []).length ? `<p class="note warn">Not current: ${R.warnings.map(escapeHTML).join('; ')}.</p>` : ''}`;
  const pw = R.ptwc;
  if (pw) {
    const mins = x => x == null ? '—' : `${Math.round(x)} min`;
    const row = (name, r, sel) => `<tr class="${sel ? 'sel' : ''}"><td>${escapeHTML(name)}</td><td>${num(r.C, 2)}</td><td>${num(r.miss, 2)}</td><td>${num(r.fa, 2)}</td><td>${mins(r.first_alert_min)}</td><td>${mins(r.first_warning_min)}</td><td>${LVN[r.highest_level]}</td></tr>`;
    const rows7 = (R.player.tag === 'R5' ? [] : [row(R.player.name, pw.self, true)]).concat([row('PTWC\'s real warnings', pw.ptwc, R.player.tag === 'R5')]).concat(pw.idle && R.player.tag !== 'R0' ? [row('Idle (no products)', pw.idle, false)] : []);
    $('score').innerHTML += `<div class="ptwc"><h4>PTWC's real warnings · the ${pw.zones.length} US zones</h4>
  <table><tr><th></th><th>Cost</th><th>Miss</th><th>False alarm</th><th>First alert</th><th>First warning</th><th>Highest</th></tr>${rows7.join('')}</table>
  <p class="note">What the Pacific Tsunami Warning Center really issued for this earthquake, scored with the same truth and weights on the zones it warns directly: Hawaii's five, Guam and American Samoa. PTWC had its own seismic analysis and acted at the time, without hindsight. This is a comparison with the warning centre, not a human score, and it is apart from the 0-1 score on simulated tasks. First alert and first warning: minutes after the origin of the first advisory, and the first warning, at any of these zones.</p></div>`;
  }
  const sim = !!R.simulated;
  const rows = (R.compare || []).slice().sort((a, b) => sim ? (a.R - b.R) : (a.C - b.C));
  $('cmp').innerHTML = `<tr><th>Player</th>${sim ? '<th>Regret R</th><th>Score</th><th>Before the floor at 0</th>' : ''}<th>Cost C</th><th>Miss</th><th>False alarm</th><th>FA zone-hours</th><th>Skill S</th></tr>` +
    rows.map(r => `<tr class="${r.tag === R.player.tag ? 'sel' : ''}"><td>${escapeHTML(r.name)}</td>${sim ? `<td>${num(r.R, 2)}</td><td>${r.score == null ? '—' : num(r.score, 3)}</td><td>${r.score_raw == null ? '—' : num(r.score_raw, 3)}</td>` : ''}<td>${num(r.C, 1)}</td><td>${num(r.miss, 1)}</td><td>${num(r.fa, 1)}</td><td>${num(r.fa_zone_hours, 1)}</td><td>${r.S == null ? '—' : num(r.S, 2)}</td></tr>`).join('');
  $('cmpNote').textContent = (sim ? 'Regret R: over zones and minutes, the expected cost of the level in effect minus the cheapest level\'s, given everything released by that minute (0 for the Bayes action, never negative); a season pools it as rho = sum R / sum R(idle). Score = 1 − R / max(R(idle), 1) floored at 0 and capped at 1: 1 for the Bayes action, 0 for doing nothing wherever R(idle) is 1 or more. Before the floor at 0: the same value without the floor, below 0 when a run did worse than doing nothing. ' : '') +
    'Cost C counts, per zone and minute, people left unwarned when a threat arrived (misses) and needless warning time (false alarms), on the contract\'s weights. Lower is better; idle = doing nothing. Skill S = 1 − C/C(idle) is reported when idle has a cost.' +
    (sim ? ' On a simulated event the cost is against the simulated truth: one draw of the wave, so C is noisier than R.' : '');
}

function renderPrompt() {
  const R = S.rep, card = $('promptCard'), pr = R.simulated && R.season ? S.prompts[R.season.name] : null;
  card.hidden = !pr;
  if (!pr) return;
  $('promptSummary').textContent = `The system prompt and tools as the agent saw them (season ${R.season.name}, prompt ${pr.prompt_version}, presentation ${pr.present_version})`;
  $('promptText').textContent = pr.system_prompt;
  $('promptTools').innerHTML = pr.tools.map(t => `<li><code>${escapeHTML(t.name)}</code>: ${escapeHTML(t.description)}</li>`).join('');
}

function setT(t) {
  S.t = Math.max(S.r0, Math.min(S.r1, t));
  $('scrub').value = Math.round((S.t - S.r0) / (S.r1 - S.r0) * 1000);
  drawAll(); updateLists();
}
function drawAll() { drawMap(); drawChart(); drawPost(); drawSeis(); drawMag(); }
function setSpan() { const R = S.rep; S.r0 = R.t_start; S.r1 = $('span').value === 'hour' ? Math.min(R.t_end, R.t_start + 3600) : R.t_end; }

function tick(ts) {
  if (!S.playing) return;
  const dt = S.last ? (ts - S.last) / 1000 : 0; S.last = ts;
  setT(S.t + dt * +$('speed').value);
  if (S.t >= S.r1) { S.playing = false; $('play').textContent = 'Play'; return; }
  requestAnimationFrame(tick);
}

async function loadReplay() {
  const ev = $('pickEvent').value, tag = $('pickPlayer').value;
  const run = S.index.runs.find(r => r.event === ev && r.tag === tag);
  if (!run) return;
  const rep = await getJSON('data/replays/' + run.file), waves = rep.seismic ? await getJSONOr(rep.seismic.waves, null) : null;
  S.rep = rep; S.waves = waves; setSpan();
  $('seisCard').hidden = !waves; $('magCard').hidden = !rep.seismic; $('staLegend').hidden = !waves;
  $('seisNote').textContent = waves ? `${waves.stations.length} stations in this event, ${waves.bands.p.traces.length} shown by distance. Each trace is scaled to its own peak and drawn as far as it had reached the desk.` : '';
  const observed = S.rep.zones.filter(z => z.truth && z.truth.observed).sort((a, b) => (b.truth.H2 || 0) - (a.truth.H2 || 0));
  if (!S.sel || !S.rep.zones.some(z => z.id === S.sel)) S.sel = observed.length ? observed[0].id : (S.rep.zones[0] || {}).id;
  $('postCard').hidden = !S.rep.oracle;
  $('postNote').textContent = S.rep.oracle ? `P(Y ≥ threshold) given everything released by then (oracle ${S.rep.oracle.version}, ${S.rep.oracle.mode}); Y is the half-swing H2 for 0.3 m and the crest Z for 1 and 3 m.` : '';
  renderBanner(); renderLog(); renderAgent(); renderScore(); renderPrompt(); setT(S.rep.t_start);
}

function fillPlayers() {
  const ev = $('pickEvent').value, cur = $('pickPlayer').value;
  const runs = S.index.runs.filter(r => r.event === ev);
  $('pickPlayer').innerHTML = runs.map(r => `<option value="${escapeHTML(r.tag)}">${escapeHTML(r.name)}</option>`).join('');
  if (runs.some(r => r.tag === cur)) $('pickPlayer').value = cur;
}

function eventGroups(events) {
  const names = { eval: 'Real events: held out (eval)', showcase: 'Real events: showcase', dev: 'Real events: development (dev)' };
  const key = e => e.track === 'simulated' ? `sim:${e.season}` : `real:${e.split || ''}`;
  const label = e => e.track === 'simulated' ? `Simulated: season ${e.season} (${e.split})` : (names[e.split] || `Real events: ${e.split || 'other'}`);
  const groups = new Map();
  for (const e of events) { const k = key(e); if (!groups.has(k)) groups.set(k, { label: label(e), events: [] }); groups.get(k).events.push(e); }
  return [...groups.values()];
}

async function boot() {
  [S.index, S.land, S.prompts] = await Promise.all([getJSON('data/index.json'), getJSON('data/land.json'), getJSONOr('data/prompts.json', {})]);
  const opt = e => `<option value="${escapeHTML(e.id)}">${escapeHTML(e.label)}</option>`;
  const groups = eventGroups(S.index.events);
  $('pickEvent').innerHTML = groups.length > 1 ? groups.map(g => `<optgroup label="${escapeHTML(g.label)}">${g.events.map(opt).join('')}</optgroup>`).join('') : S.index.events.map(opt).join('');
  const q = new URLSearchParams(location.search), def = S.index.default || {};
  const has = (sel, v) => v && [...$(sel).options].some(o => o.value === v);
  const ev0 = q.get('event') || def.event;
  if (has('pickEvent', ev0)) $('pickEvent').value = ev0;
  fillPlayers();
  const pl0 = q.get('player') || def.player;
  if (has('pickPlayer', pl0)) $('pickPlayer').value = pl0;
  $('pickEvent').onchange = () => { fillPlayers(); loadReplay(); };
  $('pickPlayer').onchange = loadReplay;
  $('scrub').oninput = e => { setT(S.r0 + e.target.value / 1000 * (S.r1 - S.r0)); };
  $('span').onchange = () => { setSpan(); setT(S.t); };
  $('band').onchange = drawSeis;
  $('play').onclick = () => { S.playing = !S.playing; $('play').textContent = S.playing ? 'Pause' : 'Play'; S.last = 0; if (S.playing) { if (S.t >= S.r1) setT(S.r0); requestAnimationFrame(tick); } };
  $('map').onclick = ev => {
    const cv = $('map'), r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, mx = (ev.clientX - r.left) * dpr, my = (ev.clientY - r.top) * dpr;
    let best = null, bd = 1e9; for (const z of S.rep.zones) { const [x, y] = proj(cv, z.lon, z.lat), d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = z; } }
    if (best && bd < 30 * dpr) { S.sel = best.id; drawAll(); }
  };
  window.onresize = drawAll;
  await loadReplay();
  if (q.get('band') === 'w') $('band').value = 'w';
  if (q.get('span') === 'hour') { $('span').value = 'hour'; setSpan(); setT(S.t); }
  if (q.get('t')) setT(+q.get('t'));
  if (q.get('zone') && S.rep.zones.some(z => z.id === q.get('zone'))) { S.sel = q.get('zone'); setT(S.t); }
}
boot().catch(e => { document.body.insertAdjacentHTML('afterbegin', `<p style="padding:12px;background:#5a2238">Could not load the replays: ${escapeHTML(e.message)}</p>`); });
