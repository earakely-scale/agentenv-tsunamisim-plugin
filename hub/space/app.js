// TsunamiSimEnv replay viewer. Data: data/index.json and data/replays/<event>__<tag>.json (built by
// scripts/hub_space.py from episode logs). Times in replays are seconds from the earthquake's origin.
'use strict';
const LV = ['#3d5a78', '#ffe066', '#ffb347', '#ff5c8a'];
const LVN = ['none', 'advisory', 'warning', 'major'];
const $ = id => document.getElementById(id);
const S = { index: null, land: null, rep: null, t: 0, playing: false, sel: null, last: 0 };

function fmtRel(s) { const sg = s < 0 ? '−' : '+', a = Math.abs(s); const h = Math.floor(a / 3600), m = Math.floor(a % 3600 / 60); return `T${sg}${h}:${String(m).padStart(2, '0')}`; }
function fmtUTC(originUtc, s) { const d = new Date(Date.parse(originUtc) + s * 1000); return d.toISOString().slice(5, 16).replace('T', ' ') + 'Z'; }
function num(x, d = 2) { return x == null || !isFinite(x) ? '—' : (+x).toFixed(d); }
async function getJSON(u) { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return r.json(); }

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

function drawMap() {
  const cv = $('map'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), R = S.rep;
  ctx.fillStyle = '#061a2e'; ctx.fillRect(0, 0, cv.width, cv.height);
  // graticule
  ctx.strokeStyle = 'rgba(143,211,255,.06)'; ctx.lineWidth = 1;
  for (let lon = 100; lon <= 290; lon += 20) { const [x] = proj(cv, lon, 0); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cv.height); ctx.stroke(); }
  for (let lat = -60; lat <= 60; lat += 20) { const [, y] = proj(cv, 180, lat); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cv.width, y); ctx.stroke(); }
  if (S.land) drawLand(ctx, cv);
  if (!R) return;
  const t = S.t;
  // wave front: travel-time isochrones reached so far
  if (R.isochrones) {
    for (const iso of R.isochrones) {
      if (iso.t > t) continue;
      const fresh = Math.max(0, 1 - (t - iso.t) / 5400);
      ctx.strokeStyle = `rgba(143,211,255,${0.12 + 0.5 * fresh})`; ctx.lineWidth = (1 + 1.5 * fresh) * dpr;
      for (const line of iso.lines) { ctx.beginPath(); line.forEach(([lon, lat], i) => { const [x, y] = proj(cv, lon, lat); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); }
    }
  }
  // epicentre
  const [ex, ey] = proj(cv, R.event.lon, R.event.lat);
  ctx.save(); ctx.translate(ex, ey); ctx.fillStyle = '#fff'; ctx.beginPath();
  for (let i = 0; i < 10; i++) { const r = (i % 2 ? 4 : 10) * dpr, a = Math.PI / 5 * i - Math.PI / 2; ctx.lineTo(Math.cos(a) * r, Math.sin(a) * r); }
  ctx.closePath(); ctx.fill(); ctx.restore();
  // zones
  for (const z of R.zones) {
    const [x, y] = proj(cv, z.lon, z.lat), lv = levelAt(R.levels[z.id], t);
    const arrived = z.truth && z.truth.T_z != null && t >= z.truth.T_z;
    const r = (z.id === S.sel ? 8 : 6) * dpr;
    if (arrived && z.truth.observed) { ctx.strokeStyle = LV[z.truth.level]; ctx.lineWidth = 3 * dpr; ctx.beginPath(); ctx.arc(x, y, r + 4 * dpr, 0, 7); ctx.stroke(); }
    ctx.fillStyle = LV[lv]; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
    ctx.strokeStyle = z.id === S.sel ? '#fff' : 'rgba(6,26,46,.9)'; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
  }
  const prod = R.log.filter(e => e.kind === 'product' && e.t <= t).length;
  $('clock').innerHTML = `${fmtRel(t)}<br>${fmtUTC(R.event.origin_utc, t)}<br>${prod} product${prod === 1 ? '' : 's'} issued`;
}

function drawChart() {
  const cv = $('chart'), dpr = sizeCanvas(cv), ctx = cv.getContext('2d'), R = S.rep;
  ctx.fillStyle = '#0c2b4a'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!R || !S.sel) return;
  const z = R.zones.find(q => q.id === S.sel), ser = R.series[S.sel];
  const pz = R.score && R.score.per_zone ? R.score.per_zone[S.sel] : null;
  $('chartTitle').textContent = z ? `${z.name}${z.truth && z.truth.observed ? ` · measured H2 ${num(z.truth.H2)} m, crest ${num(z.truth.Z)} m → ${LVN[z.truth.level]}${z.truth.censored ? ' (gauge lost; a lower bound)' : ''}${pz != null ? ` · cost here ${num(pz, 2)}` : ''}` : ` · not scored (${(z.truth && z.truth.reason) || 'no usable gauge record'})`}` : 'Tide gauge';
  const pad = { l: 44 * dpr, r: 10 * dpr, t: 10 * dpr, b: 22 * dpr }, W = cv.width - pad.l - pad.r, H = cv.height - pad.t - pad.b;
  const t0 = R.t_start, t1 = R.t_end, X = t => pad.l + (t - t0) / (t1 - t0) * W;
  const sc = ser && ser.scale ? ser.scale : 1;
  let ymax = 0.5; if (ser) for (const v of ser.resid) if (v != null) ymax = Math.max(ymax, Math.abs(v * sc));
  ymax = Math.min(Math.max(ymax * 1.1, 0.5), 8); const Y = v => pad.t + H / 2 - v / ymax * H / 2;
  // level band
  const steps = R.levels[S.sel] || [];
  for (let i = 0; i < steps.length; i++) {
    const [ts, lv] = steps[i], te = i + 1 < steps.length ? steps[i + 1][0] : t1;
    if (lv > 0) { ctx.fillStyle = LV[lv] + '55'; ctx.fillRect(X(Math.max(ts, t0)), pad.t, X(Math.min(te, t1)) - X(Math.max(ts, t0)), H); }
  }
  // thresholds
  ctx.font = `${11 * dpr}px ui-monospace,Menlo,monospace`; ctx.fillStyle = '#7590ad';
  for (const th of [0.3, 1, 3]) { if (th > ymax) continue; ctx.strokeStyle = 'rgba(169,191,214,.25)'; ctx.setLineDash([4 * dpr, 4 * dpr]);
    for (const s of [1, -1]) { ctx.beginPath(); ctx.moveTo(pad.l, Y(s * th)); ctx.lineTo(pad.l + W, Y(s * th)); ctx.stroke(); }
    ctx.setLineDash([]); ctx.fillText(`${th} m`, 4 * dpr, Y(th) + 4 * dpr); }
  ctx.strokeStyle = 'rgba(169,191,214,.4)'; ctx.beginPath(); ctx.moveTo(pad.l, Y(0)); ctx.lineTo(pad.l + W, Y(0)); ctx.stroke();
  // series
  if (ser) {
    ctx.strokeStyle = '#8fd3ff'; ctx.lineWidth = 1.3 * dpr; ctx.beginPath(); let pen = false;
    ser.resid.forEach((v, i) => { const t = ser.t0 + i * ser.dt; if (v == null || t < t0 || t > t1) { pen = false; return; }
      const x = X(t), y = Y(v * sc); pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; });
    ctx.stroke();
  } else { ctx.fillStyle = '#a9bfd6'; ctx.fillText('no gauge series for this zone', pad.l + 10 * dpr, pad.t + 20 * dpr); }
  // ETA and now
  if (z && z.eta != null) { ctx.strokeStyle = 'rgba(255,255,255,.35)'; ctx.setLineDash([2 * dpr, 3 * dpr]); ctx.beginPath(); ctx.moveTo(X(z.eta), pad.t); ctx.lineTo(X(z.eta), pad.t + H); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = '#a9bfd6'; ctx.fillText('ETA', X(z.eta) + 3 * dpr, pad.t + 12 * dpr); }
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2 * dpr; ctx.beginPath(); ctx.moveTo(X(S.t), pad.t); ctx.lineTo(X(S.t), pad.t + H); ctx.stroke();
  // hour ticks
  ctx.fillStyle = '#7590ad';
  for (let h = Math.ceil(t0 / 3600); h * 3600 <= t1; h += Math.max(1, Math.round((t1 - t0) / 3600 / 12))) ctx.fillText(`+${h}h`, X(h * 3600) - 8 * dpr, cv.height - 6 * dpr);
}

function renderLog() {
  const R = S.rep, ol = $('log'); ol.innerHTML = '';
  for (const e of R.log) {
    const li = document.createElement('li'); li.dataset.t = e.t;
    li.innerHTML = `<span class="t">${fmtRel(e.t)}</span><span class="k ${e.kind}">${e.kind}</span>${escapeHTML(e.title || '')}${e.detail ? `<span class="d">${escapeHTML(e.detail)}</span>` : ''}`;
    ol.appendChild(li);
  }
}
function updateLog() {
  let lastShown = null;
  for (const li of $('log').children) { const fut = +li.dataset.t > S.t; li.classList.toggle('future', fut); if (!fut) lastShown = li; }
  if (lastShown && S.playing) lastShown.scrollIntoView({ block: 'nearest' });
}
function escapeHTML(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

function renderScore() {
  const R = S.rep, sc = R.score || {};
  $('score').innerHTML = `<h3>${escapeHTML(R.player.name)} · ${escapeHTML(R.event.name)}</h3>
  <div class="big"><div><b>${num(sc.C, 1)}</b><span>cost C</span></div><div><b>${num(sc.miss, 1)}</b><span>miss cost</span></div>
  <div><b>${num(sc.fa, 1)}</b><span>false-alarm cost</span></div><div><b>${sc.S == null ? '—' : num(sc.S, 2)}</b><span>skill vs idle</span></div></div>
  <p class="note">${R.zones.filter(z => z.truth && z.truth.observed).length} zones scored · ${R.log.filter(e => e.kind === 'product').length} products · ${R.player.n_tool_calls != null ? R.player.n_tool_calls : R.log.filter(e => e.kind === 'tool').length} tool calls${R.player.kind === 'model' ? '' : ' · reference policy'}${R.player.end_reason && R.player.end_reason !== 'horizon' ? ` · ended early: ${escapeHTML(R.player.end_reason)}` : ''}${R.player.error ? ` · error: ${escapeHTML(R.player.error)}` : ''}</p>`;
  const rows = (R.compare || []).slice().sort((a, b) => a.C - b.C);
  $('cmp').innerHTML = '<tr><th>Player</th><th>Cost C</th><th>Miss</th><th>False alarm</th><th>FA zone-hours</th><th>Skill S</th></tr>' +
    rows.map(r => `<tr class="${r.tag === R.player.tag ? 'sel' : ''}"><td>${escapeHTML(r.name)}</td><td>${num(r.C, 1)}</td><td>${num(r.miss, 1)}</td><td>${num(r.fa, 1)}</td><td>${num(r.fa_zone_hours, 1)}</td><td>${r.S == null ? '—' : num(r.S, 2)}</td></tr>`).join('');
}

function setT(t) { const R = S.rep; S.t = Math.max(R.t_start, Math.min(R.t_end, t)); $('scrub').value = Math.round((S.t - R.t_start) / (R.t_end - R.t_start) * 1000); drawMap(); drawChart(); updateLog(); }

function tick(ts) {
  if (!S.playing) return;
  const dt = S.last ? (ts - S.last) / 1000 : 0; S.last = ts;
  setT(S.t + dt * +$('speed').value);
  if (S.t >= S.rep.t_end) { S.playing = false; $('play').textContent = 'Play'; return; }
  requestAnimationFrame(tick);
}

async function loadReplay() {
  const ev = $('pickEvent').value, tag = $('pickPlayer').value;
  const run = S.index.runs.find(r => r.event === ev && r.tag === tag);
  if (!run) return;
  S.rep = await getJSON('data/replays/' + run.file);
  const observed = S.rep.zones.filter(z => z.truth && z.truth.observed).sort((a, b) => (b.truth.H2 || 0) - (a.truth.H2 || 0));
  if (!S.sel || !S.rep.zones.some(z => z.id === S.sel)) S.sel = observed.length ? observed[0].id : (S.rep.zones[0] || {}).id;
  renderLog(); renderScore(); setT(S.rep.t_start);
}

function fillPlayers() {
  const ev = $('pickEvent').value, cur = $('pickPlayer').value;
  const runs = S.index.runs.filter(r => r.event === ev);
  $('pickPlayer').innerHTML = runs.map(r => `<option value="${r.tag}">${escapeHTML(r.name)}</option>`).join('');
  if (runs.some(r => r.tag === cur)) $('pickPlayer').value = cur;
}

async function boot() {
  [S.index, S.land] = await Promise.all([getJSON('data/index.json'), getJSON('data/land.json')]);
  const groups = { eval: 'Held-out events (eval)', showcase: 'Showcase', dev: 'Development events (dev)' };
  const opt = e => `<option value="${e.id}">${escapeHTML(e.label)}</option>`;
  const splits = [...new Set(S.index.events.map(e => e.split || ''))];
  $('pickEvent').innerHTML = splits.length > 1 ? splits.map(sp => `<optgroup label="${escapeHTML(groups[sp] || sp || 'other')}">${S.index.events.filter(e => (e.split || '') === sp).map(opt).join('')}</optgroup>`).join('') : S.index.events.map(opt).join('');
  const q = new URLSearchParams(location.search), def = S.index.default || {};
  const has = (sel, v) => v && [...$(sel).options].some(o => o.value === v);
  const ev0 = q.get('event') || def.event;
  if (has('pickEvent', ev0)) $('pickEvent').value = ev0;
  fillPlayers();
  const pl0 = q.get('player') || def.player;
  if (has('pickPlayer', pl0)) $('pickPlayer').value = pl0;
  $('pickEvent').onchange = () => { fillPlayers(); loadReplay(); };
  $('pickPlayer').onchange = loadReplay;
  $('scrub').oninput = e => { const R = S.rep; setT(R.t_start + e.target.value / 1000 * (R.t_end - R.t_start)); };
  $('play').onclick = () => { S.playing = !S.playing; $('play').textContent = S.playing ? 'Pause' : 'Play'; S.last = 0; if (S.playing) { if (S.t >= S.rep.t_end) setT(S.rep.t_start); requestAnimationFrame(tick); } };
  $('map').onclick = ev => {
    const cv = $('map'), r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, mx = (ev.clientX - r.left) * dpr, my = (ev.clientY - r.top) * dpr;
    let best = null, bd = 1e9; for (const z of S.rep.zones) { const [x, y] = proj(cv, z.lon, z.lat), d = Math.hypot(x - mx, y - my); if (d < bd) { bd = d; best = z; } }
    if (best && bd < 30 * dpr) { S.sel = best.id; drawMap(); drawChart(); }
  };
  window.onresize = () => { drawMap(); drawChart(); };
  await loadReplay();
  if (q.get('t')) setT(+q.get('t'));
}
boot().catch(e => { document.body.insertAdjacentHTML('afterbegin', `<p style="padding:12px;background:#5a2238">Could not load the replays: ${escapeHTML(e.message)}</p>`); });
