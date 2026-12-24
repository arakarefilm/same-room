'use strict';
// Same Room: the player.
// The page carries the baked light of a room (a Blender scene written entirely in code, see /room) as small images.
// Everything that moves is drawn here while you watch: leaf shadows, sun shafts, dust, steam, the sleeping cat's breath,
// the sea, the evening and the handwriting.

const FILM = JSON.parse(document.getElementById('film').textContent);
const SHADER = {/*SHADERS*/};
const W = 1920, H = 1080, PINNED = 1e9;
const clamp = (x, a = 0, b = 1) => Math.min(Math.max(x, a), b);
const smooth = (a, b, x) => { x = clamp((x - a)/(b - a)); return x*x*(3 - 2*x); };
const lerp = (a, b, x) => a + (b - a)*x;

const canvas = document.querySelector('canvas');
const gl = canvas.getContext('webgl2', {alpha: false, antialias: false, depth: false, powerPreference: 'high-performance'});
if (!gl || !gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) {
  document.body.innerHTML = '<p>This film needs WebGL 2. Please open it in a current desktop browser.</p>';
  throw new Error('no WebGL 2');
}
canvas.addEventListener('webglcontextlost', () => location.reload());

// ---------------------------------------------------------------- shaders and targets

const programs = new Map();
function program(name) {
  if (programs.has(name)) return programs.get(name);
  const [vert, frag] = {dust: ['dust.vert', 'dust.frag'], flecks: ['flecks.vert', 'flecks.frag']}[name] || ['screen.vert', name + '.frag'];
  const needs = {sea: '', scene: 'place sunlight', shafts: 'place sunlight', dust: 'place sunlight'}[name] || '';
  const head = `#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;\n#define LOG_GAIN ${FILM.pack.gain.toFixed(1)}\n#define LOG_RANGE ${Math.log(1 + FILM.pack.gain*FILM.pack.peak).toFixed(8)}\n#define NEAR_RANGE ${FILM.pack.near.toFixed(4)}\n`
    + ['common', ...needs.split(' ').filter(Boolean)].map(x => SHADER[x + '.glsl']).join('\n') + '\n';
  const p = gl.createProgram();
  for (const [type, file] of [[gl.VERTEX_SHADER, vert], [gl.FRAGMENT_SHADER, frag]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, head + SHADER[file].replace('/*WAVES*/', FILM.waves).replace('/*PHASES*/', FILM.phases));
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(file + ': ' + gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(name + ': ' + gl.getProgramInfoLog(p));
  const uniforms = {};
  for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const u = gl.getActiveUniform(p, i); uniforms[u.name] = {at: gl.getUniformLocation(p, u.name), type: u.type}; }
  const made = {p, uniforms};
  programs.set(name, made);
  return made;
}

function set({uniforms}, values) {
  let unit = 0;
  for (const name in values) {
    const u = uniforms[name], v = values[name];
    if (!u) continue;
    if (u.type === gl.SAMPLER_2D) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, v || blank); gl.uniform1i(u.at, unit++); }
    else if (u.type === gl.INT) gl.uniform1i(u.at, v);
    else if (u.type === gl.FLOAT) gl.uniform1f(u.at, v);
    else if (u.type === gl.FLOAT_VEC2) gl.uniform2fv(u.at, v);
    else if (u.type === gl.FLOAT_VEC3) gl.uniform3fv(u.at, v);
    else gl.uniform4fv(u.at, v);
  }
}

function texture(w, h, inner, format, type, filter = gl.LINEAR, source = null) {
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t);
  if (source) gl.texImage2D(gl.TEXTURE_2D, 0, inner, format, type, source);
  else gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, format, type, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, filter], [gl.TEXTURE_MAG_FILTER, filter], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  return t;
}
function target(w, h) {
  const t = texture(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT), f = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, f);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  return {t, f, w, h};
}
const blank = texture(1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
const nothing = gl.createVertexArray();

// Runs a full-screen shader into a target (null: the canvas). blend: 'over' or 'add'.
function pass(name, to, values, blend) {
  const p = program(name);
  gl.bindFramebuffer(gl.FRAMEBUFFER, to ? to.f : null);
  gl.viewport(0, 0, to ? to.w : canvas.width, to ? to.h : canvas.height);
  gl.useProgram(p.p); set(p, values); mode(blend);
  gl.bindVertexArray(nothing); gl.drawArrays(gl.TRIANGLES, 0, 3);
}
function mode(blend) {
  if (!blend) return gl.disable(gl.BLEND);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, blend === 'add' ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA);
}

// ---------------------------------------------------------------- picture size: drops by itself on slower machines

const LEVELS = [{scale: 1, shafts: 2, steps: 56}, {scale: 1, shafts: 3, steps: 36}, {scale: .75, shafts: 3, steps: 28}, {scale: .5, shafts: 3, steps: 20}];
let level = -1, screen, hdr, shaftTarget, down = [], up = [];
const sea = [target(760, 228), target(760, 228)];
function resize(n) {
  if (n === level) return;
  level = n;
  for (const x of [hdr, shaftTarget, ...down, ...up]) if (x) { gl.deleteTexture(x.t); gl.deleteFramebuffer(x.f); }
  const w = Math.round(W*LEVELS[n].scale), h = Math.round(H*LEVELS[n].scale);
  canvas.width = w; canvas.height = h; screen = [w, h];
  hdr = target(w, h); shaftTarget = target(Math.round(w/LEVELS[n].shafts), Math.round(h/LEVELS[n].shafts));
  down = []; up = [];
  for (let i = 0, a = w, b = h; i < 7; i++) { a = Math.max(a >> 1, 2); b = Math.max(b >> 1, 2); down.push(target(a, b)); if (i < 6) up.push(target(a, b)); }
}

// ---------------------------------------------------------------- baked light: images become textures shortly before they are needed

const store = new Map();                                 // key -> {t: texture, used: time, busy: promise}
let ticket = 0;
const bytes = key => { const node = document.getElementById(key), s = atob(node.textContent.trim()), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return new Blob([a], {type: node.dataset.type}); };
const bitmap = key => createImageBitmap(bytes(key), {colorSpaceConversion: 'none', premultiplyAlpha: 'none'});
function load(key) {
  let e = store.get(key);
  if (!e) {
    e = {t: null, used: ++ticket};
    store.set(key, e);
    e.busy = bitmap(key).then(b => {
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      e.t = texture(0, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, key.startsWith('near') || key.startsWith('catnear') ? gl.NEAREST : gl.LINEAR, b);
      b.close();
    });
  }
  e.used = ++ticket;
  return e;
}
function sweep() {
  const idle = [...store].filter(([k, e]) => e.t && !FILM.pinned.includes(k) && !/^(ink|shade)/.test(k)).sort((a, b) => a[1].used - b[1].used);
  while (idle.length > 26) { const [k, e] = idle.shift(); gl.deleteTexture(e.t); store.delete(k); }
}
// The two baked moments around room time t, and how far between them we are.
function between(kind, t) {
  const L = FILM.moments[kind];
  let i = 0;
  while (i < L.length - 1 && L[i + 1] <= t + 1e-6) i++;
  const j = Math.min(i + 1, L.length - 1), name = x => `${kind}-${String(L[x]).padStart(3, '0')}`;
  return [name(i), name(j), j === i ? 0 : clamp((t - L[i])/(L[j] - L[i]))];
}

// ---------------------------------------------------------------- the timeline (numbers come from room/timeline.py)

function change(name, t) {                               // 0..1: soft at both ends, steady in between
  const [a, b] = FILM.changes[name], u = clamp((t - a)/(b - a)), e = .16;
  return (u < e ? u*u/(2*e) : u > 1 - e ? 1 - e - (1 - u)**2/(2*e) : u - e/2)/(1 - e);
}
function lights(t) {                                     // daylight 1..0 and below, lamp 0..1
  const [a, b] = FILM.evening, L = FILM.lampOn, [off, gone, black] = FILM.lampOff;
  let day = 1 - clamp((t - a)/(b - a)), lamp = t < L ? 0 : (1 - Math.exp(-(t - L)/.05))*(1 + .012*Math.sin(t*9.1)*Math.sin(t*5.3));
  if (t > off) { lamp *= Math.exp(-(t - off)/.06); day = -.9*clamp((t - gone)/(black - gone)); }
  return [day, lamp];
}
function twitch(t, moments, length = .16, turns = 1) {   // starts at once, dies away
  let v = 0;
  for (const a of moments) { const u = t - a; if (u >= 0 && u < 6*length) v += (1 - Math.exp(-u/(length*.15)))*Math.exp(-u/length)*Math.cos(u/length*2.2*turns); }
  return v;
}
function shot(t) {                                       // which picture is on screen, and how old the room is in it
  let name = FILM.cuts[0][1];
  for (const [a, n] of FILM.cuts) if (a <= t) name = n;
  const u = clamp((t - FILM.years[0])/(FILM.years[1] - FILM.years[0]));
  const room = name === 'take' ? Math.min(t, FILM.last) : name === 'photo' ? FILM.last*(u*u*(3 - 2*u)*.55 + u*.45) : name.includes('first') ? 0 : FILM.last;
  return {name, room, view: name.startsWith('cat') ? 1 : name === 'photo' ? 2 : 0};
}
const onScreen = (x, y, z) => { const d = y + 5.2, [l, r, a, b] = FILM.rays.room; return [(x/d - l)/(r - l), ((z - 1.5)/d - a)/(b - a), 1/d/(r - l)]; };

// Everything a frame needs, by name. Asking for it also starts loading it.
function wants(t, s = shot(t)) {
  const need = {}, pair = (kind, a, b, m) => { const [k0, k1, x] = between(kind, s.room); need[a] = k0; need[b] = k1; need[m] = x; };
  if (s.view === 0) { pair('fill', 'fill0', 'fill1', 'bakeMix'); pair('sun', 'sun0', 'sun1', 'bakeMix'); pair('near', 'near0', 'near1', 'nearMix'); }
  if (s.view === 1) { pair('catfill', 'fill0', 'fill1', 'bakeMix'); pair('catsun', 'sun0', 'sun1', 'bakeMix'); pair('catnear', 'near0', 'near1', 'nearMix'); }
  if (s.view === 2) pair('photo', 'fill0', 'fill1', 'bakeMix');
  const [day, lamp] = s.lights || lights(t);
  if (s.view === 0 && day < 1) need.nightLight = 'night';
  if (s.view === 0 && day < 1) need.sky = 'sky';
  if (lamp > 0) need.lampLight = s.view === 2 ? 'photolamp' : 'lamp';
  return need;
}
const missing = (t, s) => Object.values(wants(t, s)).filter(v => typeof v === 'string').map(load).filter(e => !e.t).map(e => e.busy);

// ---------------------------------------------------------------- handwriting

let language = /^tr/i.test(navigator.language) ? 'tr' : 'en';
const flecks = new Map();
async function prepare(e) {                              // picks the points where a line will come apart: anywhere there is wax
  if (flecks.has(e.ink)) return;
  flecks.set(e.ink, null);
  const b = await bitmap(e.ink), c = new OffscreenCanvas(b.width, b.height), x = c.getContext('2d', {willReadFrequently: true});
  x.drawImage(b, 0, 0);
  const d = x.getImageData(0, 0, b.width, b.height).data, on = [];
  for (let i = 0; i < d.length; i += 4) if (d[i] > 90) on.push(i >> 2);
  const N = 5200, a = new Float32Array(N*3);
  let left = b.width, right = 0;
  for (const i of on) { const u = i % b.width; left = Math.min(left, u); right = Math.max(right, u); }
  for (let i = 0; i < N; i++) { const j = on[Math.floor(Math.random()*on.length)], u = j % b.width; a.set([e.box[0] + u + Math.random(), e.box[1] + Math.floor(j/b.width) + Math.random(), (u - left)/Math.max(right - left, 1)], i*3); }
  const vao = gl.createVertexArray(), buffer = gl.createBuffer(), at = gl.getAttribLocation(program('flecks').p, 'origin');
  gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, a, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 3, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null);
  flecks.set(e.ink, {vao, n: N});
}
function write(e, drawn, gone, fade = 1) {
  const ink = load(e.ink), shade = load(e.shade), q = LEVELS[level].scale;
  if (!ink.t || !shade.t) return;
  const [x, y, w, h] = e.box;                            // only the pixels under the line are touched
  gl.enable(gl.SCISSOR_TEST); gl.scissor(Math.floor(x*q), Math.floor(screen[1] - (y + h)*q), Math.ceil(w*q) + 1, Math.ceil(h*q) + 1);
  pass('pencil', null, {ink: ink.t, shadow: shade.t, box: e.box.map(v => v*q), tint: e.tint, dark: e.dark, grain: e.grain, screen, scale: q, drawn, gone, fade}, 'over');
  gl.disable(gl.SCISSOR_TEST);
}
function handwriting(t, glow) {
  const L = FILM.text[language];
  for (const e of L.lines) {
    if (t > e.t0 - 3 && t < e.t1 + 4) { load(e.ink); load(e.shade); prepare(e); }
    if (t >= e.t0 && t < e.t1 + 1.4) write(e, (t - e.t0)/e.draw, Math.max(t - e.t1, 0));
  }
  for (const e of [...FILM.circles, ...L.labels]) {
    if (t > e.t0 - 6 && t < FILM.circlesEnd) { load(e.ink); load(e.shade); }
    if (t >= e.t0 && t < FILM.circlesEnd) write(e, (t - e.t0)/e.draw, 0);
  }
  for (const e of L.lines) {
    const f = flecks.get(e.ink);
    if (!f || t < e.t1 || t >= e.t1 + 3.6) continue;
    const p = program('flecks');
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, ...screen); gl.useProgram(p.p); mode('add');
    set(p, {since: t - e.t1, gain: glow, scale: LEVELS[level].scale, screen});
    gl.bindVertexArray(f.vao); gl.drawArrays(gl.POINTS, 0, f.n);
  }
}

// ---------------------------------------------------------------- one frame

// t drives everything alive; the age of the room comes from the shot. dim darkens the picture under the title.
function draw(t, dim = 1, s = shot(t)) {
  document.getElementById('line')?.remove();              // the page has arrived
  const need = wants(t, s), room = s.view === 0, cat = s.view === 1, first = 1 - change('cat', s.room), [daylight, lamp] = s.lights || lights(t), view = change('landscape', s.room);
  const v = {t, toSun: FILM.toSun, bird: FILM.birds.map(a => (t - a)/.95).filter((x, i) => t > FILM.birds[i] - .5).concat(9).reduce((a, b) => Math.abs(b - .5) < Math.abs(a - .5) ? b : a), rays: cat ? FILM.rays.cat : FILM.rays.room};
  for (const k in need) v[k] = typeof need[k] === 'string' ? load(need[k]).t : need[k];
  const live = room && daylight > .5 && view < .97, coast = live ? between('coast', s.room) : null;
  if (live) {
    const haze = FILM.haze, i = Math.min(Math.floor(s.room), haze.length - 2);
    pass('sea', sea[0], {t, gain: .0105*(1 - smooth(.06, .50, view)), haze: lerp(haze[i], haze[i + 1], s.room - i)/1000, sea: FILM.sea, size: [760, 228]});
    pass('blur', sea[1], {map: sea[0].t, radius: 4.1});
    v.coast0 = load(coast[0]).t; v.coast1 = load(coast[1]).t; v.coastMix = coast[2];
  }
  if (t < FILM.lampOff[2]) {
    if (room) pass('shafts', shaftTarget, {...v, steps: LEVELS[level].steps});
    const [cx, cy, cs] = onScreen(-1.40, -1.2, .56), [kx, ky, ks] = onScreen(-.42, -.06, 1.765), [tx, ty, ts] = onScreen(-.40, -1.635, .6), n = cat ? 1 : 0;
    pass('scene', hdr, {...v, shafts: shaftTarget.t, water: sea[1].t, view: s.view, live: live ? 1 : 0, daylight, lamp, lampGain: s.view === 2 ? FILM.photoLamp : 1.7,
      breath: s.view === 2 ? 0 : .034*first*Math.sin(2*Math.PI*t/3.6)*(cat ? 1.2 : 1), catHere: s.view === 2 ? 0 : first,
      cat: cat ? [.5, .55, .28, .3] : [cx, cy, .19*cs, .13*cs*16/9], ear: [...FILM.ear[n], twitch(t, FILM.earAt)], tail: [...FILM.tail[n], twitch(t, FILM.tailAt, .55, 2.2)],
      clock: [kx, ky, ks*16/9, 0], pendulum: Math.sin(Math.PI*t), tea: [tx, ty, ts*16/9, 0], steam: s.name === 'last' ? 0 : 1 - change('glass_cup', s.room), hair: 1.2/(ks*screen[0]),
      breeze: room ? 1.6 : 0, shaftGain: .026, sea: FILM.sea, aspect: [16/9, 1]});
    if (room && daylight > .02) {
      const p = program('dust'), g = smooth(0, 1, daylight)**2*.68;
      gl.bindFramebuffer(gl.FRAMEBUFFER, hdr.f); gl.viewport(0, 0, hdr.w, hdr.h); gl.useProgram(p.p); mode('add');
      set(p, {...v, height: screen[1], tint: [g, .80*g, .54*g]});
      gl.bindVertexArray(nothing); gl.drawArrays(gl.POINTS, 0, 1500);
    }
  } else { gl.bindFramebuffer(gl.FRAMEBUFFER, hdr.f); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); }
  for (let i = 0, k = hdr.t; i < 7; i++) { pass('bloom_down', down[i], {map: k, first: i === 0 ? 1 : 0}); k = down[i].t; }
  for (let i = 5, k = down[6].t; i >= 0; i--) { pass('bloom_up', up[i], {map: down[i].t, below: k, spread: .7}); k = up[i].t; }
  pass('finish', null, {hdr: hdr.t, bloom: up[0].t, exposure: 1.05, bloomMix: .05, saturation: 1.1, contrast: 1.13, vignette: .42, grain: .018, t, dim, screen});
  return Math.max(daylight, .35*lamp + .25, .25);
}

// ---------------------------------------------------------------- playing: the sound is the clock

const sound = new Audio();
let playing = false, holding = false, opened = performance.now()/1000, started = 0, base = 0, stamp = 0, voice = null;
const seconds = () => performance.now()/1000;
function speak(at) {                                     // the pencil scratches differ, so each language has its own soundtrack
  if (voice !== language) { voice = language; if (sound.src) URL.revokeObjectURL(sound.src); sound.src = URL.createObjectURL(bytes('sound-' + language)); }
  sound.currentTime = at; base = at; stamp = seconds();
}
function now() {
  if (sound.paused) return sound.currentTime;
  let t = base + seconds() - stamp;
  const off = sound.currentTime - t;
  if (Math.abs(off) > .08) { base = sound.currentTime; stamp = seconds(); t = base; } else base += off*.03;
  return t;
}
function begin() { if (playing) return; playing = true; started = seconds(); document.body.className = 'playing'; document.title = FILM.text[language].title; speak(0); sound.play(); }
function stop() { playing = false; opened = seconds(); document.body.className = ''; sound.pause(); }
function pause() { if (playing) sound.paused ? (stamp = seconds(), base = sound.currentTime, sound.play()) : sound.pause(); }
function jump(d) { if (playing) { sound.currentTime = clamp(sound.currentTime + d, 0, FILM.length - .1); base = sound.currentTime; stamp = seconds(); } }
function full() { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.(); }
function swap() { const at = sound.currentTime, was = !sound.paused; language = language === 'en' ? 'tr' : 'en'; document.title = FILM.text[language].title; if (playing) { speak(at); if (was) sound.play(); } }

canvas.addEventListener('click', () => playing ? pause() : begin());
canvas.addEventListener('dblclick', full);
addEventListener('keydown', e => {
  const f = {' ': () => playing ? pause() : begin(), Enter: begin, f: full, l: swap, m: () => { sound.muted = !sound.muted; }, ArrowRight: () => jump(5), ArrowLeft: () => jump(-5), Escape: () => playing && !document.fullscreenElement && stop()}[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (f) { e.preventDefault(); f(); }
});

let last = 0, slow = 0, fast = 0;
function frame() {
  requestAnimationFrame(frame);
  const at = seconds(), gap = at - last;
  last = at;
  slow = gap > .024 && gap < .25 ? slow + 1 : Math.max(slow - .34, 0);        // a run of late frames: draw a smaller picture
  if (slow > 24 && level < LEVELS.length - 1) { resize(level + 1); slow = 0; }
  if (!playing) return title(at - opened);
  const t = now();
  if (t >= FILM.length - .05) return stop();
  const wait = missing(t);
  if (wait.length) { if (!sound.paused) { holding = true; sound.pause(); } return; }
  if (holding) { holding = false; stamp = seconds(); base = sound.currentTime; sound.play(); }
  for (let d = .5; d <= 3.5; d += .5) if (t + d < FILM.length) missing(t + d);
  handwriting(t, draw(t, lerp(.42, 1, smooth(0, 1.2, at - started))));
  sweep();
}
// Before the film: the room as it will first be seen, alive but dimmed, and the title in the film's own handwriting.
const WAITING = {name: 'first', room: 0, view: 0, lights: [1, 0]};
function title(t) {
  if (missing(0, WAITING).length) { opened = seconds(); return; }
  draw(t, lerp(1, .42, smooth(0, 1.4, t)), WAITING);
  for (const e of FILM.text[language].opening) write(e, (t - e.t0)/e.draw, 0);
}

resize(0);
// For tests and for recording: draws exactly one moment and waits until it is complete.
window.sameRoom = {
  FILM, resize, set language(x) { language = x; }, get language() { return language; }, get level() { return level; },
  async still(t) {
    for (let w; (w = missing(t)).length;) await Promise.all(w);
    const L = FILM.text[language], near = [...L.lines, ...FILM.circles, ...L.labels].filter(e => t > e.t0 - 1 && t < (e.t1 ?? FILM.circlesEnd) + 4);
    await Promise.all(near.flatMap(e => [load(e.ink).busy, load(e.shade).busy, ...(e.t1 ? [prepare(e)] : [])]));
    const c = shot(t).view === 0 ? between('coast', shot(t).room).slice(0, 2).map(k => load(k).busy) : [];
    await Promise.all(c);
    handwriting(t, draw(t));
    gl.finish();
  },
};
if (!/[?&]still/.test(location.search)) requestAnimationFrame(frame);
