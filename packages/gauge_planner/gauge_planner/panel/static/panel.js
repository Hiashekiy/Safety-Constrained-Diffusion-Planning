"use strict";

/* Front end for scripts/panel_server.py. No framework and no build step: every
   request is same-origin (/api/...), and the pure helpers below are exported on
   window.PanelLogic so an offline self-test can drive the drawing code. */

// Contract constants, from the docstring of scripts/panel_server.py.
var MAP_SIZE_M = 10.0;
var FRAME_MS = 125;
var POINT_RADIUS = 2;

/* ------------------------------------------------------------------ *
 * Pure helpers (DOM free)
 * ------------------------------------------------------------------ */

function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Base64 occupancy grid -> one byte per cell, row major.
function decodeBlocked(b64) {
  var bin = atob(b64);
  var out = new Uint8Array(bin.length);
  for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// Row-major cell index holding (x_m, y_m); -1 when the point is off the map.
function cellIndexAt(x_m, y_m, width, height, resolution_m) {
  var col = Math.floor(x_m / resolution_m);
  var row = Math.floor(y_m / resolution_m);
  if (col < 0 || row < 0 || col >= width || row >= height) return -1;
  return row * width + col;
}

function isBlockedCell(blocked, width, height, resolution_m, x_m, y_m) {
  var idx = cellIndexAt(x_m, y_m, width, height, resolution_m);
  if (idx < 0) return true;
  return blocked[idx] !== 0;
}

// Canvas pixels -> map metres (map y grows up, the canvas y grows down).
function clickToMetres(px, py, css_w, css_h) {
  return [clamp(px / css_w, 0, 1) * MAP_SIZE_M, (1 - clamp(py / css_h, 0, 1)) * MAP_SIZE_M];
}

function metresToPixels(x_m, y_m, css_size) {
  return [x_m / MAP_SIZE_M * css_size, (1 - y_m / MAP_SIZE_M) * css_size];
}

// The network's [-1, 1] box covers the 10 m map, so u = m / 5 - 1 and the two
// helpers below are exact inverses (a bare m / 5 shifts every point by 5 m).
function unitFromMetres(p) { return [p[0] * 2 / MAP_SIZE_M - 1, p[1] * 2 / MAP_SIZE_M - 1]; }
function metresFromUnit(u) { return [(u[0] + 1) * MAP_SIZE_M / 2, (u[1] + 1) * MAP_SIZE_M / 2]; }

function frameAt(payload, index) {
  if (!payload || !payload.frames || !payload.frames.length) return null;
  return payload.frames[clamp(index, 0, payload.frames.length - 1)];
}

// The backend flags a frame ready for the region overlay only from t <= 80 on.
function drawsRegions(frame) { return !!(frame && frame.regions_ready); }

function everyNth(list, step) {
  if (!list || !list.length) return [];
  var n = Math.max(1, Math.round(step) || 1);
  var out = [];
  for (var i = 0; i < list.length; i += n) out.push(list[i]);
  return out;
}

function stageColor(stage) { return stage === "gauge" ? "#d92b2b" : "#ef8a1a"; }

function formatNumber(v, digits) {
  if (typeof v !== "number" || !isFinite(v)) return "-";
  return v.toFixed(digits);
}

/* ------------------------------------------------------------------ *
 * Canvas layers
 * ------------------------------------------------------------------ */

function drawPolygons(ctx, polygons, css_size) {
  var drawn = 0;
  for (var i = 0; i < polygons.length; i++) {
    var pts = polygons[i].points_m || [];
    if (pts.length < 3) continue;
    ctx.beginPath();
    for (var j = 0; j < pts.length; j++) {
      var p = metresToPixels(pts[j][0], pts[j][1], css_size);
      if (j === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(46, 160, 92, 0.16)";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "rgba(30, 108, 64, 0.85)";
    ctx.stroke();
    drawn++;
  }
  return drawn;
}

function drawEllipses(ctx, ellipses, css_size) {
  var drawn = 0;
  var scale = css_size / MAP_SIZE_M;
  for (var i = 0; i < ellipses.length; i++) {
    var e = ellipses[i];
    if (!e || !e.centre_m) continue;
    var a = Math.abs(e.a_m || 0);
    var b = Math.abs(e.b_m || 0);
    if (a <= 0 || b <= 0) continue;
    var c = metresToPixels(e.centre_m[0], e.centre_m[1], css_size);
    ctx.beginPath();
    // Canvas y points down, so the map-frame axis angle flips sign.
    ctx.ellipse(c[0], c[1], a * scale, b * scale, -(e.theta || 0), 0, Math.PI * 2);
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "rgba(38, 96, 208, 0.75)";
    ctx.stroke();
    drawn++;
  }
  return drawn;
}

// Amplified display: keep the frame's deviation from the final trajectory but
// stretch it, so a converged phase still shows movement. k = 1 is true geometry.
function displayPoint(q, centre, amplify) {
  if (!centre || !amplify || amplify === 1) return [q[0], q[1]];
  return [centre[0] + amplify * (q[0] - centre[0]), centre[1] + amplify * (q[1] - centre[1])];
}

// One dot layer. centre is the final trajectory and amplify the display factor.
// One dot layer. hollow paints the noisy sample as a ring so it never reads as
// a prediction; centre and amplify implement the display-only exaggerator.
function drawDots(ctx, points, centre, amplify, css_size, color, radius, alpha, hollow) {
  if (!points) return 0;
  ctx.save();
  ctx.globalAlpha = alpha === undefined ? 1 : alpha;
  if (hollow) { ctx.strokeStyle = color; ctx.lineWidth = 1.1; } else { ctx.fillStyle = color; }
  var drawn = 0;
  for (var i = 0; i < points.length; i++) {
    var q = points[i];
    if (!q || typeof q[0] !== "number" || typeof q[1] !== "number") continue;
    var shown = displayPoint(q, centre ? centre[i] : null, amplify);
    var p = metresToPixels(shown[0], shown[1], css_size);
    ctx.beginPath();
    ctx.arc(p[0], p[1], radius, 0, Math.PI * 2);
    if (hollow) ctx.stroke(); else ctx.fill();
    drawn++;
  }
  ctx.restore();
  return drawn;
}

// Mean distance between this frame's clean estimate and the final trajectory.
function frameDeviation(frame, finalFrame) {
  if (!frame || !finalFrame || !frame.points_m || !finalFrame.points_m) return null;
  var a = frame.points_m;
  var b = finalFrame.points_m;
  var n = Math.min(a.length, b.length);
  if (!n) return null;
  var total = 0;
  for (var i = 0; i < n; i++) {
    if (!a[i] || !b[i]) return null;
    total += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]);
  }
  return total / n;
}

function strokePolyline(ctx, points, css_size, color) {
  if (!points || points.length < 2) return 0;
  ctx.save();
  ctx.beginPath();
  var n = 0;
  for (var i = 0; i < points.length; i++) {
    var q = points[i];
    if (!q || typeof q[0] !== "number" || typeof q[1] !== "number") continue;
    var p = metresToPixels(q[0], q[1], css_size);
    if (n === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    n++;
  }
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = color;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
  return n;
}

// Gauge centre of each drawn region: the one thing that changes when the centre
// rule changes, so it is worth seeing on its own.
function drawCentres(ctx, polygons, css_size) {
  ctx.save();
  ctx.fillStyle = "#111827";
  var drawn = 0;
  for (var i = 0; i < polygons.length; i++) {
    var c = polygons[i].centre_m;
    if (!c) continue;
    var p = metresToPixels(c[0], c[1], css_size);
    ctx.beginPath();
    ctx.arc(p[0], p[1], 1.8, 0, Math.PI * 2);
    ctx.fill();
    drawn++;
  }
  ctx.restore();
  return drawn;
}

function drawStartMarker(ctx, m, css_size) {
  var p = metresToPixels(m[0], m[1], css_size);
  ctx.beginPath();
  ctx.arc(p[0], p[1], 7, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
  ctx.fill();
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = "#16a34a";
  ctx.stroke();
  ctx.fillStyle = "#15803d";
  ctx.font = "bold 11px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("S", p[0], p[1] + 0.5);
}

function drawGoalMarker(ctx, m, css_size) {
  var p = metresToPixels(m[0], m[1], css_size);
  var outer = 9;
  var inner = 4;
  ctx.beginPath();
  for (var i = 0; i < 10; i++) {
    var ang = -Math.PI / 2 + i * Math.PI / 5;
    var rad = (i % 2 === 0) ? outer : inner;
    var x = p[0] + Math.cos(ang) * rad;
    var y = p[1] + Math.sin(ang) * rad;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = "#7c3aed";
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = "#4c1d95";
  ctx.stroke();
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 9px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("G", p[0], p[1] + 0.5);
}

function drawReplanGoalMarker(ctx, point_m, css_size) {
  var p = metresToPixels(point_m[0], point_m[1], css_size);
  ctx.beginPath();
  ctx.arc(p[0], p[1], 8.0, 0, Math.PI * 2);
  ctx.strokeStyle = "#0891b2";
  ctx.lineWidth = 1.8;
  ctx.stroke();
  ctx.fillStyle = "#0891b2";
  ctx.font = "bold 9px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("G'", p[0], p[1] - 12);
}

function drawTrack(ctx, track, css_size) {
  if (!track) return 0;
  var i;
  if (track.trail && track.trail.length > 1) {
    ctx.beginPath();
    for (i = 0; i < track.trail.length; i++) {
      var q = metresToPixels(track.trail[i][0], track.trail[i][1], css_size);
      if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
    }
    ctx.strokeStyle = '#b91c1c';
    ctx.lineWidth = 2.4;
    ctx.stroke();
  }
  if (track.outside && track.outside.length) {
    for (i = 0; i < track.outside.length; i++) {
      var o = metresToPixels(track.outside[i][0], track.outside[i][1], css_size);
      ctx.beginPath();
      ctx.arc(o[0], o[1], 3.4, 0, Math.PI * 2);
      ctx.fillStyle = '#111827';
      ctx.fill();
    }
  }
  if (track.swaps && track.swaps.length) {
    for (i = 0; i < track.swaps.length; i++) {
      var w = metresToPixels(track.swaps[i][0], track.swaps[i][1], css_size);
      ctx.beginPath();
      ctx.arc(w[0], w[1], 6.0, 0, Math.PI * 2);
      ctx.strokeStyle = '#1d4ed8';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
  }
  if (track.prediction && track.prediction.length > 1) {
    strokePolyline(ctx, track.prediction, css_size, '#f59e0b');
  }
  var stop = track.switch && track.switch.stop;
  if (stop) {
    ctx.save();
    ctx.font = 'bold 12px sans-serif';
    ctx.textBaseline = 'middle';
    var pt = metresToPixels(stop[0], stop[1], css_size);
    ctx.fillStyle = '#7c3aed';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(pt[0], pt[1], 4.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fill();
    ctx.strokeText('停稳点', pt[0] + 6, pt[1] - 12);
    ctx.fillText('停稳点', pt[0] + 6, pt[1] - 12);
    ctx.restore();
  }
  if (track.position) {
    var p = metresToPixels(track.position[0], track.position[1], css_size);
    ctx.beginPath();
    ctx.arc(p[0], p[1], 5.5, 0, Math.PI * 2);
    ctx.fillStyle = '#b91c1c';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  }
  return 1;
}
/* One full paint. Returns the layer counts it actually drew, which the offline
   self-test uses to prove the t > 80 gate. */
function drawScene(st) {
  var ctx = st.ctx;
  var size = st.cssSize;
  var dpr = st.dpr || 1;
  var counts = { points: 0, sample: 0, polygons: 0, ellipses: 0, centres: 0, track: 0 };

  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = "#f5f5ef";
  ctx.fillRect(0, 0, size, size);

  if (st.mapImage) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(st.mapImage, 0, 0, size, size);
  }

  var payload = st.payload;
  var frame = st.frame;
  if (payload && st.showSearch && payload.search) {
    strokePolyline(ctx, payload.search.smoothed_m, size, "#0f766e");
  }
  if (payload && st.showGuide && payload.guide) {
    strokePolyline(ctx, payload.guide.points_m, size, "#7c3aed");
  }
  var liveRegions = (st.track && st.track.regions) ? st.track.regions : null;
  if (liveRegions) {
    if (st.showRegions) counts.polygons = drawPolygons(ctx, everyNth(liveRegions.polygons || [], st.everyN), size);
    if (st.showEllipses) counts.ellipses = drawEllipses(ctx, everyNth(liveRegions.ellipses || [], st.everyN), size);
    if (st.showCentres) counts.centres = drawCentres(ctx, everyNth(liveRegions.polygons || [], st.everyN), size);
  } else if (payload && frame && drawsRegions(frame)) {
    var regions = payload.regions || {};
    if (st.showRegions) counts.polygons = drawPolygons(ctx, everyNth(regions.polygons, st.everyN), size);
    if (st.showEllipses) counts.ellipses = drawEllipses(ctx, everyNth(regions.ellipses, st.everyN), size);
    if (st.showCentres) counts.centres = drawCentres(ctx, everyNth(regions.polygons, st.everyN), size);
  }
  var frames = (payload && payload.frames) || [];
  var finalPoints = frames.length ? frames[frames.length - 1].points_m : null;
  var amplify = st.amplify || 1;
  if (frame && st.showSample) {
    counts.sample = drawDots(ctx, frame.sample_m, finalPoints, amplify, size,
                             stageColor(frame.stage), 2.2, 0.6, true);
  }
  if (frame) {
    counts.points = drawDots(ctx, frame.points_m, finalPoints, amplify, size,
                             stageColor(frame.stage),
                             frame.t === 0 ? POINT_RADIUS * 1.35 : POINT_RADIUS, 1);
  }
  if (st.track) counts.track = drawTrack(ctx, st.track, size);
  if (st.start_m) drawStartMarker(ctx, st.start_m, size);
  if (st.goal_m) drawGoalMarker(ctx, st.goal_m, size);
  if (st.replan_goal_m) drawReplanGoalMarker(ctx, st.replan_goal_m, size);
  ctx.restore();
  return counts;
}

var PanelLogic = window.PanelLogic = {
  MAP_SIZE_M: MAP_SIZE_M,
  decodeBlocked: decodeBlocked,
  cellIndexAt: cellIndexAt,
  isBlockedCell: isBlockedCell,
  clickToMetres: clickToMetres,
  metresToPixels: metresToPixels,
  unitFromMetres: unitFromMetres,
  metresFromUnit: metresFromUnit,
  frameAt: frameAt,
  drawsRegions: drawsRegions,
  everyNth: everyNth,
  stageColor: stageColor,
  formatNumber: formatNumber,
  displayPoint: displayPoint,
  drawCentres: drawCentres,
  drawDots: drawDots,
  drawTrack: drawTrack,
  frameDeviation: frameDeviation,
  drawScene: drawScene
};

/* ------------------------------------------------------------------ *
 * Panel wiring
 * ------------------------------------------------------------------ */

var el = {};
var state = {
  mid: 233,
  randomMapSeed: null,
  mapLoading: false,
  map: null,        // {width, height, resolution_m, blocked, mapImage}
  start_m: null,
  goal_m: null,
  replan_goal_m: null,
  payload: null,
  index: 0,
  playing: false,
  timer: null,
  cssSize: 0,
  dpr: 1,
  healthTimer: null,
  ready: false,
  noiseModes: [],
  live: null,         // {trail, position, prediction, swaps, regions} of a live run
  liveSince: 0,
  liveRegionsVersion: -1,
  liveTimer: null,
  track: null,        // {trail, steps, summary, ...} from /api/track
  trackIndex: 0,
  trackTimer: null,
  trackPlaying: false
};

function setStatus(text, kind) {
  el.statusText.textContent = text;
  el.statusDot.className = "dot " + (kind || "dot-ok");
}

function setNote(text) { el.statusNote.textContent = text || ""; }

async function getJson(url) {
  var res = await fetch(url, { cache: "no-store" });
  var body = await res.json().catch(function () { return null; });
  if (!res.ok) throw new Error((body && body.error) || ("HTTP " + res.status));
  return body;
}

function updateModelConfig() {
  var model = state.models.find(function (item) { return item.model === el.selModel.value; });
  var noise = state.noiseModes.find(function (item) { return item.noise === el.selNoise.value; });
  el.modelConfig.textContent = model
    ? model.guidance_steps + " 步引导 + " + model.constrained_steps + " 步约束"
      + (noise ? " · " + noise.noise_label : "")
    : "";
}

function pollHealth() {
  if (state.healthTimer) clearTimeout(state.healthTimer);
  state.healthTimer = null;
  fetch("/api/health", { cache: "no-store" })
    .then(function (res) { return res.json(); })
    .then(function (h) {
      if (h.error) {
        setStatus("后端错误：" + h.error, "dot-bad");
      } else if (h.ready) {
        state.ready = true;
        setStatus("就绪 (" + h.device + ")", "dot-ok");
        state.models = h.models;
        el.selModel.replaceChildren();
        state.models.forEach(function (model) {
          var option = document.createElement("option");
          option.value = model.model;
          option.textContent = model.model_label + " · " + model.guidance_steps + "+" + model.constrained_steps;
          el.selModel.appendChild(option);
        });
        el.selModel.value = h.model;
        el.selModel.disabled = false;
        if (h.noise_modes) {
          state.noiseModes = h.noise_modes;
          el.selNoise.replaceChildren();
          state.noiseModes.forEach(function (mode) {
            var option = document.createElement("option");
            option.value = mode.noise;
            option.textContent = mode.noise_label;
            el.selNoise.appendChild(option);
          });
          el.selNoise.value = h.noise || "off";
          el.selNoise.disabled = false;
        }
        updateModelConfig();
        if (!state.map) loadMap();
        return;
      } else {
        setStatus("模型加载中…", "dot-wait");
      }
      state.healthTimer = setTimeout(pollHealth, 2000);
    })
    .catch(function (err) {
      setStatus("后端未响应：" + err.message, "dot-bad");
      state.healthTimer = setTimeout(pollHealth, 2000);
    });
}

function loadMap() {
  var mid = parseInt(el.mapId.value, 10);
  if (!isFinite(mid)) { setNote("地图 id 必须是整数"); return; }
  return loadMapFrom("/api/map?mid=" + encodeURIComponent(mid), "正在载入地图 " + mid + "…");
}

function loadRandomMap() {
  return loadMapFrom("/api/random-map", "正在生成随机障碍地图…");
}

async function loadMapFrom(url, pendingNote) {
  if (!state.ready || state.busy || state.mapLoading) return;
  state.mapLoading = true;
  refreshButtons();
  setNote(pendingNote);
  try {
    var data = await getJson(url);
    var blocked = decodeBlocked(data.blocked_b64);
    state.mid = data.mid;
    state.randomMapSeed = data.random_map_seed == null ? null : data.random_map_seed;
    state.map = {
      width: data.width,
      height: data.height,
      resolution_m: data.resolution_m,
      blocked: blocked,
      mapImage: buildMapImage(blocked, data.width, data.height)
    };
    state.start_m = null;
    state.goal_m = null;
    clearResult();
    el.mapSource.textContent = state.randomMapSeed === null
      ? "当前地图：" + data.mid
      : "随机地图 · " + data.obstacle_count + " 组障碍 · 种子 " + state.randomMapSeed;
    if (state.randomMapSeed === null) {
      setNote("地图已载入，可用数据集轨迹 " + data.traj_indices.length + " 条");
    } else {
      setNote("随机地图已生成，请在空白处点击起点和终点");
    }
    draw();
  } catch (err) {
    setNote("地图载入失败：" + err.message);
  } finally {
    state.mapLoading = false;
    refreshButtons();
  }
}

// 100x100 occupancy -> a canvas drawn 1:1 with the map (nearest neighbour upscale).
function buildMapImage(blocked, width, height) {
  var off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  var octx = off.getContext("2d");
  var img = octx.createImageData(width, height);
  for (var row = 0; row < height; row++) {
    var cRow = height - 1 - row;   // the canvas y axis grows down, the map y grows up
    for (var col = 0; col < width; col++) {
      var wall = blocked[row * width + col] !== 0;
      var o = (cRow * width + col) * 4;
      img.data[o] = wall ? 62 : 248;
      img.data[o + 1] = wall ? 68 : 248;
      img.data[o + 2] = wall ? 82 : 242;
      img.data[o + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  return off;
}

async function loadTraj() {
  if (!state.map || state.busy || state.mapLoading || state.randomMapSeed !== null) return;
  var currentMap = state.map;
  var k = parseInt(el.trajK.value, 10);
  if (!isFinite(k)) { setNote("轨迹索引必须是整数"); return; }
  try {
    var data = await getJson("/api/traj?mid=" + encodeURIComponent(state.mid) + "&k=" + encodeURIComponent(k));
    if (state.map !== currentMap || state.mapLoading || state.busy) return;
    state.start_m = metresFromUnit(data.start_unit);
    state.goal_m = metresFromUnit(data.goal_unit);
    clearResult();
    setNote("已载入数据集端点 k=" + data.k + "（共 " + data.total_points + " 点，窗口 " + data.window_points + "）");
    draw();
    refreshButtons();
  } catch (err) {
    setNote("端点载入失败：" + err.message);
  }
}

function onCanvasClick(ev) {
  if (state.busy || state.mapLoading) return;
  if (!state.map) { setNote("请先载入地图"); return; }
  var rect = el.canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return;
  var px = (ev.clientX - rect.left) * (state.cssSize / rect.width);
  var py = (ev.clientY - rect.top) * (state.cssSize / rect.height);
  var m = clickToMetres(px, py, state.cssSize, state.cssSize);
  if (isBlockedCell(state.map.blocked, state.map.width, state.map.height,
                    state.map.resolution_m, m[0], m[1])) {
    setNote("该位置是墙格，已忽略");
    return;
  }
  if (state.live && state.live.running) {
    state.replan_goal_m = m;
    postJson("/api/live/goal", { goal_m: [m[0], m[1]] })
      .then(function () { setNote("已提交新目标，正在重新规划…"); })
      .catch(function (err) { setNote("重规划请求失败：" + err.message); });
    draw();
    return;
  }
  if (el.chkReplanGoal && el.chkReplanGoal.checked) {
    state.replan_goal_m = m;
    setNote("重规划目标已设置：" + m[0].toFixed(2) + ", " + m[1].toFixed(2) + " m");
    draw();
    return;
  }
  if (state.start_m && !state.goal_m) {
    state.goal_m = m;
    setNote("终点已设置");
  } else {
    state.start_m = m;
    state.goal_m = null;
    setNote("起点已设置，请点击终点");
  }
  clearResult();
  draw();
  refreshButtons();
}

function refreshButtons() {
  var ready = !!(state.map && state.start_m && state.goal_m);
  var locked = !state.ready || state.busy || state.mapLoading;
  el.generate.disabled = !ready || locked;
  el.loadMap.disabled = locked;
  el.randomMap.disabled = locked;
  el.loadTraj.disabled = locked || !state.map || state.randomMapSeed !== null;
  el.trajK.disabled = el.loadTraj.disabled;
}

async function generate() {
  if (state.busy || state.mapLoading || !state.map || !state.start_m || !state.goal_m) return;
  state.busy = true;
  refreshButtons();
  el.generate.textContent = "采样中…";
  setNote("正在采样，请稍候…");
  try {
    var res = await fetch("/api/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mid: state.mid,
        random_map_seed: state.randomMapSeed,
        start_unit: unitFromMetres(state.start_m),
        goal_unit: unitFromMetres(state.goal_m),
        seed: null,
        model: el.selModel.value,
        noise: el.selNoise.value,
        alpha: parseFloat(el.selAlpha.value),
        clearance_beta: parseFloat(el.selClearance.value),
        search_inflation: el.chkSearchInflation.checked,
        accumulated_field: el.chkAccumulatedField.checked
      })
    });
    var data = await res.json().catch(function () { return null; });
    if (!res.ok) {
      setNote("采样失败：" + ((data && data.error) || ("HTTP " + res.status)));
      return;
    }
    applyPayload(data);
    setNote("采样完成，共 " + data.frames.length + " 帧");
  } catch (err) {
    setNote("采样请求失败：" + err.message);
  } finally {
    state.busy = false;
    el.generate.textContent = "生成扩散路径";
    refreshButtons();
  }
}

function applyPayload(payload) {
  state.payload = payload;
  state.index = 0;
  stopPlay();
  stopTrackPlay();
  state.track = null;
  state.trackIndex = 0;
  if (el.track) {
    el.track.disabled = false;
    // the sidebar scrolls; bring the tracking button into view after a plan exists
    if (el.track.scrollIntoView) el.track.scrollIntoView({ block: 'nearest' });
    setNote('轨迹已生成，可以点「跟踪演示」看 MPCC 闭环跟踪');
  }
  el.slider.disabled = false;
  el.slider.min = "0";
  el.slider.max = String(Math.max(0, payload.frames.length - 1));
  el.slider.value = String(state.index);
  el.play.disabled = false;
  fillInfo(payload);
  draw();
  updateFrameInfo();
  // The whole point of the panel is the process, not the final frame, so the
  // diffusion plays itself once and stops on the clean trajectory.
  togglePlay();
}

function fillInfo(payload) {
  el.info.textContent = "";
  el.warnings.textContent = "";
  if (!payload) return;
  var rows = [
    ["采样耗时", formatNumber(payload.elapsed_s, 2) + " s"],
    ["总前向步数", payload.frames ? String(payload.frames.length) + " 次" : "-"],
    ["引导 / 约束步数",
      (payload.guidance_steps === null || payload.guidance_steps === undefined ? "-" : String(payload.guidance_steps)) +
      " / " +
      (payload.constrained_steps === null || payload.constrained_steps === undefined ? "-" : String(payload.constrained_steps))],
    ["帧数", String(payload.frames.length)],
    ["种子", payload.seed === null || payload.seed === undefined ? "-" : String(payload.seed)],
    ["终点墙命中", String(payload.final.wall_hits)],
    ["区域内比例", formatNumber(payload.final.inside_fraction, 3)],
    ["g 中位数", formatNumber(payload.final.g_median, 3)],
    ["搜索方式", payload.search.field_cost_weight == null ? "原搜索" : "累计引导代价"],
    ["引导搜索膨胀", payload.search.inflation_cells > 0 ? payload.search.inflation_cells + " 格" : "关闭"],
    ["净空 / 目标距离权重",
      (payload.search.clearance_beta === undefined ? "-" : String(payload.search.clearance_beta)) +
      " / " +
      (payload.search.alpha === undefined ? "-" : String(payload.search.alpha))],
    ["搜索路径长度", formatNumber(payload.search.searched_length_m, 2) + " m"],
    ["引导墙命中", String(payload.guide.wall_hits)],
    ["区域就绪 t", String(payload.regions.ready_t)]
  ];
  if (typeof payload.final.smoothing_applied === "boolean") {
    rows.push(["最终轨迹平滑", payload.final.smoothing_applied ? "局部中值去尖刺" : "保留原轨迹"]);
  }
  for (var i = 0; i < rows.length; i++) {
    var dt = document.createElement("dt");
    dt.textContent = rows[i][0];
    var dd = document.createElement("dd");
    dd.textContent = rows[i][1];
    el.info.appendChild(dt);
    el.info.appendChild(dd);
  }
  var warnings = payload.warnings || [];
  for (var j = 0; j < warnings.length; j++) {
    var li = document.createElement("li");
    li.textContent = warnings[j];
    el.warnings.appendChild(li);
  }
}

function updateFrameInfo() {
  var frame = frameAt(state.payload, state.index);
  if (!frame || !state.payload) {
    el.frameInfo.textContent = "尚未生成";
    return;
  }
  var frames = state.payload.frames;
  var total = frames.length;
  var lambda = (frame.lambda === null || frame.lambda === undefined) ? "-" : formatNumber(frame.lambda, 2);
  var deviation = frameDeviation(frame, frames[total - 1]);
  var amplify = parseInt(el.selZoom.value, 10) || 1;
  el.frameInfo.textContent =
    "帧 " + (state.index + 1) + "/" + total +
    " · t=" + frame.t +
    " · n=" + frame.n +
    " · " + frame.stage +
    " · λ=" + lambda +
    " · gate=" + formatNumber(frame.gate, 2) +
    " · 调度噪声 " + formatNumber(frame.noise_level, 2) +
    (deviation === null ? "" : " · 距最终轨迹 " + formatNumber(deviation, 3) + " m") +
    (amplify === 1 ? "" : " · 偏差放大 ×" + amplify);
}

function flags() {
  return {
    showRegions: el.chkRegions.checked,
    showEllipses: el.chkEllipses.checked,
    showCentres: el.chkCentres.checked,
    showSample: el.chkSample.checked,
    showSearch: el.chkSearch.checked,
    showGuide: el.chkGuide.checked,
    amplify: parseInt(el.selZoom.value, 10) || 1,
    everyN: parseInt(el.selEvery.value, 10) || 1
  };
}

function draw() {
  var ctx = el.canvas.getContext("2d");
  var f = flags();
  drawScene({
    ctx: ctx,
    cssSize: state.cssSize,
    dpr: state.dpr,
    mapImage: state.map ? state.map.mapImage : null,
    payload: state.payload,
    frame: frameAt(state.payload, state.index),
    start_m: state.start_m,
    goal_m: state.goal_m,
    replan_goal_m: state.replan_goal_m,
    showRegions: f.showRegions,
    showEllipses: f.showEllipses,
    showCentres: f.showCentres,
    showSample: f.showSample,
    amplify: f.amplify,
    showSearch: f.showSearch,
    showGuide: f.showGuide,
    everyN: f.everyN,
    track: liveFrame() || trackFrame()
  });
}

function resizeCanvas() {
  var rect = el.canvas.getBoundingClientRect();
  var size = Math.round(rect.width) || 0;
  if (size < 80) return;
  state.cssSize = size;
  state.dpr = Math.min(2, window.devicePixelRatio || 1);
  el.canvas.width = Math.round(size * state.dpr);
  el.canvas.height = Math.round(size * state.dpr);
  draw();
}

function stopTrackPlay() {
  state.trackPlaying = false;
  if (state.trackTimer) { clearInterval(state.trackTimer); state.trackTimer = null; }
  el.track.textContent = '跟踪演示';
}

function trackFrame() {
  if (!state.track) return null;
  var steps = state.track.steps;
  var index = clamp(state.trackIndex, 0, steps.length - 1);
  var step = steps[index];
  var trail = state.track.trail.slice(0, index + 1);
  var outside = [];
  for (var i = 0; i <= index && i < steps.length; i++) {
    var s = steps[i];
    if (typeof s.c === 'number' && s.c < 0) outside.push(s.p);
  }
  var swaps = [];
  for (var j = 0; j <= index && j < steps.length; j++) {
    if (steps[j].w === 1) swaps.push(steps[j].p);
  }
  return { position: step.p, prediction: step.pred || [], trail: trail,
           outside: outside, swaps: swaps, switch: step.switch };
}

function updateTrackInfo() {
  if (!state.track) return;
  var steps = state.track.steps;
  var index = clamp(state.trackIndex, 0, steps.length - 1);
  var step = steps[index];
  var dt = state.track.dt || 0.1;
  var clearance = (typeof step.c === 'number') ? formatNumber(step.c, 3) : '—';
  el.frameInfo.textContent =
    'MPCC 跟踪 ' + (index + 1) + '/' + steps.length +
    ' · 预测硬裕度 ' + clearance + ' m' +
    (typeof step.a === 'number' ? ' · 虚拟推进速度 ' + formatNumber(step.a, 2) + ' m/s' : '') +
    (step.w === 1 ? ' · 换路' : '') +
    (step.mode === 'BRAKING' ? ' · 沿旧轨迹制动' :
      step.mode === 'REPLANNING' ? ' · 已停稳等待重新规划' :
      step.retried ? ' · 停稳后接入 ' + step.reason : ' · ' + step.reason) +
    ' · t=' + formatNumber(index * dt, 2) + ' s' +
    ' · 速度 ' + formatNumber(Math.hypot(step.v[0], step.v[1]), 2) + ' m/s' +
    ' · 进度 ' + formatNumber(step.s, 2) + ' m' +
    ' · 轮廓误差 ' + formatNumber(step.e, 3) + ' m' +
    ' · 预测 ' + (step.pred ? step.pred.length : 0) + ' 点';
}

function stepTrack() {
  if (!state.track) { stopTrackPlay(); return; }
  var last = state.track.steps.length - 1;
  state.trackIndex = Math.min(state.trackIndex + 1, last);
  draw();
  updateTrackInfo();
  if (state.trackIndex >= last) {
    var summary = state.track.summary || {};
    setNote((summary.finished ? '已停稳' : '未完成 ' + summary.reason) + '，轮廓误差 RMS ' + formatNumber(summary.contour_rms_m, 3) +
            ' m，最大 ' + formatNumber(summary.contour_max_m, 3) + ' m，越界 ' +
            (summary.violation_steps || 0) + ' 步，预测最小硬裕度 ' +
            formatNumber(summary.clear_min_m, 3) + ' m，重规划 ' +
            (summary.replans || 0) + ' 次，最大换路跳变 ' +
            formatNumber(summary.swap_jump_max_mps, 3) + ' m/s' +
            ((summary.replan_warnings && summary.replan_warnings.length)
             ? '，重规划告警 ' + summary.replan_warnings.length + ' 条' : '') + '，用时 ' +
            formatNumber(summary.flight_time_s, 1) + ' s，单次求解 ' +
            formatNumber(summary.solve_ms_mean, 2) + ' ms');
    stopTrackPlay();
  }
}

function startTrackPlay() {
  if (!state.track) return;
  stopTrackPlay();
  state.trackIndex = 0;
  state.trackPlaying = true;
  el.track.textContent = '停止跟踪';
  draw();
  updateTrackInfo();
  // one control step per solved sample time, so the replay matches the loop it shows
  state.trackTimer = setInterval(stepTrack, Math.max(20, Math.round((state.track.dt || 0.1) * 1000)));
}

async function requestTrack() {
  if (!state.payload) { setNote('先生成一条轨迹'); return; }
  if (state.busy) return;
  var speed = parseFloat(el.trackSpeed.value) || 0.4;
  var horizon = parseInt(el.trackHorizon.value, 10) || 30;
  var margin = parseFloat(el.trackMargin && el.trackMargin.value);
  if (!isFinite(margin) || margin < 0) margin = 0.0;
  var replan = parseFloat(el.trackReplan && el.trackReplan.value);
  if (!isFinite(replan) || replan < 0) replan = 0.0;
  state.busy = true;
  refreshButtons();
  setNote('正在用 MPCC 跑闭环跟踪…');
  try {
    var data = await getJson('/api/track?speed=' + encodeURIComponent(speed) +
                             '&horizon=' + encodeURIComponent(horizon) +
                             '&margin=' + encodeURIComponent(margin) +
                             '&replan=' + encodeURIComponent(replan) +
                             (state.replan_goal_m
                              ? '&goal=' + encodeURIComponent(state.replan_goal_m[0] + ',' + state.replan_goal_m[1])
                              : ''));
    state.track = data;
    startTrackPlay();
  } catch (err) {
    setNote('跟踪失败：' + err.message);
  } finally {
    state.busy = false;
    refreshButtons();
  }
}
/* ------------------------------------------------------------------ *
 * Real-time session: the server owns the clock, the page polls it.
 * ------------------------------------------------------------------ */
async function postJson(url, body) {
  var res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {})
  });
  var data = await res.json().catch(function () { return null; });
  if (!res.ok) throw new Error((data && data.error) || ("HTTP " + res.status));
  return data;
}

function liveFrame() {
  if (!state.live) return null;
  return {
    trail: state.live.trail,
    position: state.live.position,
    prediction: state.live.prediction,
    switch: state.live.switch,
    swaps: state.live.swaps,
    outside: [],
    regions: state.live.regions
  };
}

function stopLivePolling() {
  if (state.liveTimer) { clearInterval(state.liveTimer); state.liveTimer = null; }
}

async function startLive() {
  if (!state.map) { setNote("请先载入地图"); return; }
  var start = state.start_m;
  var goal = state.replan_goal_m || state.goal_m;
  if (!start || !goal) { setNote("实时仿真需要起点和终点"); return; }
  var speed = parseFloat(el.liveSpeed && el.liveSpeed.value);
  if (!isFinite(speed) || speed <= 0) speed = parseFloat(el.trackSpeed.value) || 0.4;
  var margin = parseFloat(el.trackMargin.value);
  if (!isFinite(margin) || margin < 0) margin = 0.10;
  var horizon = parseInt(el.trackHorizon.value, 10) || 30;
  setNote("实时仿真启动中…");
  try {
    var data = await postJson("/api/live/start", {
      start_m: [start[0], start[1]],
      goal_m: [goal[0], goal[1]],
      speed: speed,
      margin: margin,
      horizon: horizon,
      mid: state.randomMapSeed === null ? state.mid : null,
      random_map_seed: state.randomMapSeed
    });
    state.live = { trail: data.trail || [], position: data.position,
                   prediction: data.prediction || [], swaps: [], regions: data.regions || null,
                   running: true, status: data.status };
    state.liveSince = data.trail_total || 0;
    state.liveRegionsVersion = data.regions_version;
    stopLivePolling();
    state.liveTimer = setInterval(pollLive, 100);
    draw();
  } catch (err) {
    setNote("实时仿真启动失败：" + err.message);
  }
}

async function stopLive() {
  stopLivePolling();
  try { await postJson("/api/live/stop", {}); } catch (err) { /* server may be gone */ }
  if (state.live) state.live.running = false;
  setNote("实时仿真已停止");
  draw();
}

async function pollLive() {
  if (!state.live) return;
  var data;
  try {
    data = await getJson("/api/live?since=" + state.liveSince +
                         "&regions_since=" + state.liveRegionsVersion);
  } catch (err) {
    setNote("实时状态读取失败：" + err.message);
    stopLivePolling();
    return;
  }
  if (data.trail && data.trail.length) state.live.trail = state.live.trail.concat(data.trail);
  state.live.position = data.position;
  state.live.prediction = data.prediction || [];
  state.live.switch = data.switch;
  state.live.swaps = (data.swaps || []).map(function (s) { return s.p; });
  state.live.running = !!data.running;
  state.live.status = data.status;
  state.liveSince = data.trail_total || state.live.trail.length;
  state.liveRegionsVersion = data.regions_version;
  if (data.regions) state.live.regions = data.regions;
  var metrics = data.metrics || {};
  var distance = (data.goal_distance_m === null || data.goal_distance_m === undefined)
    ? "" : " · 距目标 " + formatNumber(data.goal_distance_m, 2) + " m";
  setNote("实时 MPCC：" + data.status + " · 进度 " + formatNumber(data.progress, 2) + " m" +
          distance + " · 换路 " + data.replans + " 次 · 轮廓 RMS " +
          formatNumber(metrics.contour_rms_m, 3) + " m");
  if (el.frameInfo && data.velocity) {
    el.frameInfo.textContent = "实时 · 速度 " +
      formatNumber(Math.hypot(data.velocity[0], data.velocity[1]), 2) + " m/s · 进度 " +
      formatNumber(data.progress, 2) + " m · 距目标 " +
      formatNumber(data.goal_distance_m, 2) + " m · 换路 " + data.replans + " 次";
  }
  draw();
  if (!data.running) stopLivePolling();
}

function setIndex(value) {
  var frame = frameAt(state.payload, value);
  if (!frame) return;
  state.index = clamp(value, 0, state.payload.frames.length - 1);
  el.slider.value = String(state.index);
  draw();
  updateFrameInfo();
}

function stopPlay() {
  state.playing = false;
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  el.play.textContent = "播放";
}

function stepPlay() {
  if (!state.payload) { stopPlay(); return; }
  var last = state.payload.frames.length - 1;
  if (state.index >= last) { stopPlay(); return; }
  setIndex(state.index + 1);
  if (state.index >= last) stopPlay();
}

function togglePlay() {
  if (!state.payload) return;
  if (state.playing) { stopPlay(); return; }
  if (state.index >= state.payload.frames.length - 1) setIndex(0);
  state.playing = true;
  el.play.textContent = "暂停";
  state.timer = setInterval(stepPlay, FRAME_MS);
}

function clearResult() {
  state.payload = null;
  state.index = 0;
  stopPlay();
  stopTrackPlay();
  state.track = null;
  state.trackIndex = 0;
  el.slider.disabled = true;
  el.slider.min = "0";
  el.slider.max = "99";
  el.slider.value = "0";
  el.play.disabled = true;
  el.frameInfo.textContent = "尚未生成";
  fillInfo(null);
}

function onKeyDown(ev) {
  var tag = (ev.target && ev.target.tagName) ? ev.target.tagName : "";
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (ev.key === "ArrowLeft" && state.payload) {
    ev.preventDefault();
    setIndex(state.index - 1);
  } else if (ev.key === "ArrowRight" && state.payload) {
    ev.preventDefault();
    setIndex(state.index + 1);
  } else if (ev.key === " " || ev.code === "Space") {
    ev.preventDefault();
    togglePlay();
  }
}

function initPanel() {
  el.canvas = document.getElementById("map-canvas");
  if (!el.canvas) return;
  el.mapId = document.getElementById("map-id");
  el.trajK = document.getElementById("traj-k");
  el.loadMap = document.getElementById("load-map");
  el.randomMap = document.getElementById("random-map");
  el.mapSource = document.getElementById("map-source");
  el.loadTraj = document.getElementById("load-traj");
  el.generate = document.getElementById("generate");
  el.selClearance = document.getElementById("sel-clearance");
  el.selAlpha = document.getElementById("sel-alpha");
  el.chkSearchInflation = document.getElementById("chk-search-inflation");
  el.chkAccumulatedField = document.getElementById("chk-accumulated-field");
  el.modelConfig = document.getElementById("model-config");
  el.selModel = document.getElementById("sel-model");
  el.selNoise = document.getElementById("sel-noise");
  el.statusText = document.getElementById("status-text");
  el.statusDot = document.getElementById("status-dot");
  el.statusNote = document.getElementById("status-note");
  el.slider = document.getElementById("slider");
  el.play = document.getElementById("play");
  el.frameInfo = document.getElementById("frame-info");
  el.info = document.getElementById("info");
  el.warnings = document.getElementById("warnings");
  el.chkRegions = document.getElementById("chk-regions");
  el.chkEllipses = document.getElementById("chk-ellipses");
  el.chkSample = document.getElementById("chk-sample");
  el.chkCentres = document.getElementById("chk-centres");
  el.selZoom = document.getElementById("sel-zoom");
  el.chkSearch = document.getElementById("chk-search");
  el.chkGuide = document.getElementById("chk-guide");
  el.selEvery = document.getElementById("sel-every");
  el.track = document.getElementById("track");
  el.liveStart = document.getElementById("live-start");
  el.liveSpeed = document.getElementById("live-speed");
  el.liveStop = document.getElementById("live-stop");
  el.trackSpeed = document.getElementById("track-speed");
  el.trackHorizon = document.getElementById("track-horizon");
  el.trackMargin = document.getElementById("track-margin");
  el.trackReplan = document.getElementById("track-replan");
  el.chkReplanGoal = document.getElementById("chk-replan-goal");

  state.busy = false;
  refreshButtons();
  el.loadMap.addEventListener("click", loadMap);
  el.randomMap.addEventListener("click", loadRandomMap);
  el.mapId.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter") { ev.preventDefault(); loadMap(); }
  });
  el.loadTraj.addEventListener("click", loadTraj);
  el.trajK.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter") { ev.preventDefault(); loadTraj(); }
  });
  el.generate.addEventListener("click", generate);
  if (el.liveStart) el.liveStart.addEventListener("click", startLive);
  if (el.liveStop) el.liveStop.addEventListener("click", stopLive);
  if (el.liveSpeed) {
    el.liveSpeed.addEventListener("change", function () {
      var value = parseFloat(el.liveSpeed.value);
      if (!isFinite(value) || value <= 0) return;
      if (!state.live || !state.live.running) return;
      postJson("/api/live/speed", { speed: value })
        .then(function () { setNote("跟踪速度已改为 " + value + " m/s"); })
        .catch(function (err) { setNote("设置速度失败：" + err.message); });
    });
  }
  if (el.track) {
    el.track.addEventListener("click", function () {
      if (state.trackPlaying) { stopTrackPlay(); return; }
      requestTrack();
    });
  }
  el.canvas.addEventListener("click", onCanvasClick);
  el.slider.addEventListener("input", function () { setIndex(parseInt(el.slider.value, 10) || 0); });
  el.play.addEventListener("click", togglePlay);
  ["chk-regions", "chk-ellipses", "chk-centres", "chk-sample", "chk-search", "chk-guide"].forEach(function (id) {
    var node = document.getElementById(id);
    if (node) node.addEventListener("change", draw);
  });
  el.selEvery.addEventListener("change", draw);
  el.selZoom.addEventListener("change", function () { draw(); updateFrameInfo(); });
  el.selModel.addEventListener("change", function () {
    updateModelConfig();
    setNote("模型已切换，重新生成后生效");
  });
  el.selNoise.addEventListener("change", function () {
    updateModelConfig();
    setNote("噪声方式已切换，重新生成后生效");
  });
  el.chkAccumulatedField.addEventListener("change", function () {
    el.selAlpha.disabled = el.chkAccumulatedField.checked;
    setNote("搜索方式已切换，重新生成后生效");
  });
  el.chkSearchInflation.addEventListener("change", function () {
    setNote("引导搜索地图膨胀已" + (el.chkSearchInflation.checked ? "开启" : "关闭") + "，重新生成后生效");
  });
  el.selClearance.addEventListener("change", function () {
    setNote("引导搜索净空权重已改为 " + el.selClearance.value + "，重新生成后生效");
  });
  el.selAlpha.addEventListener("change", function () {
    setNote("目标距离权重已改为 " + el.selAlpha.value + "，重新生成后生效");
  });
  document.addEventListener("keydown", onKeyDown);
  window.addEventListener("resize", resizeCanvas);

  resizeCanvas();
  updateFrameInfo();
  pollHealth();
}

if (typeof document !== "undefined" && document.getElementById) {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initPanel);
  } else {
    initPanel();
  }
}
