// Loads the game's own code from ../index.html into Node, without a page: the same physics the browser runs,
// so a policy trained here drives the same car there. Nothing is copied; the script is read fresh each start.
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');

// a do-nothing object that survives any use the menu and drawing code makes of the page at load time
function stub() {
  const f = function () { return p; };
  const p = new Proxy(f, {
    get(t, k) {
      if (k === Symbol.toPrimitive) return () => 0;
      if (k === 'length') return 0;
      if (k === 'then') return undefined;
      return p;
    },
    set() { return true; },
    apply() { return p; },
    construct() { return p; },
  });
  return p;
}

function loadGame(file) {
  file = file || path.join(__dirname, '..', 'index.html');
  const html = fs.readFileSync(file, 'utf8');
  const parts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  let src = parts.join('\n');
  const BOOT = "if (!location.hash.startsWith('#gallery')) boot();";
  if (!src.includes(BOOT)) throw new Error('index.html changed: boot line not found');
  src = src.replace(BOOT, '');
  src += '\n;globalThis.__game = { buildTrack: (...a) => buildTrack(...a), G, STAGES, STAGE_BY_ID, CARS, CAR_BY_ID, DT, STEP, buildWorld, makeRun, stepRun, botDrive, resetCar, trackPoint, angDiff, clamp, PARS, rlObserve, rlForward, rlAct, boostRule, rlCollide, rlGrid, RL_OBS_N, RL_RACE_N, RL_REPEAT, RL_AHEAD, OB_GONE, pitX: (...a) => pitX(...a), makeWeather: (...a) => makeWeather(...a), wxAt: (...a) => wxAt(...a), rlPitAct: (...a) => rlPitAct(...a), botStrategy: (...a) => botStrategy(...a), pitCall: (...a) => pitCall(...a), tyreWetGrip: (...a) => tyreWetGrip(...a), bestTyreFor: (...a) => bestTyreFor(...a), tyreGrip: (...a) => tyreGrip(...a), RL_CIRC_N, TYRE_CIRCUIT, TYRES, inPitLane: (...a) => inPitLane(...a), surfaceAt: (...a) => surfaceAt(...a), PIT };';
  const S = stub();
  const ctx = {
    console, Math, Date, JSON, Map, Set, WeakMap, Float32Array, Float64Array, Int32Array, Uint8Array, Uint16Array, Int16Array, Uint32Array, Uint8ClampedArray, Int8Array, ArrayBuffer, DataView,
    Promise, Symbol, Proxy, Reflect, Error, TypeError, RangeError, Object, Array, Number, String, Boolean, RegExp, isNaN, isFinite, parseInt, parseFloat, Infinity, NaN, undefined,
    setTimeout: () => 0, clearTimeout: () => { }, setInterval: () => 0, clearInterval: () => { }, requestAnimationFrame: () => 0,
    performance: { now: () => Date.now() }, location: { hash: '', protocol: 'file:', search: '', href: 'file:///index.html' },
    navigator: { userAgent: 'node', maxTouchPoints: 0, getGamepads: () => [] }, localStorage: { getItem: () => null, setItem: () => { }, removeItem: () => { } },
    sessionStorage: { getItem: () => null, setItem: () => { } },
    document: S, window: null, Image: function () { return S; }, AudioContext: undefined, webkitAudioContext: undefined, fetch: () => Promise.reject(new Error('offline')),
    OffscreenCanvas: undefined, devicePixelRatio: 1, matchMedia: () => ({ matches: false, addEventListener() { } }), addEventListener() { }, removeEventListener() { },
    innerWidth: 1280, innerHeight: 720, ResizeObserver: undefined, getComputedStyle: () => S, btoa: (s) => Buffer.from(s, 'binary').toString('base64'), atob: (s) => Buffer.from(s, 'base64').toString('binary'),
    TextEncoder, TextDecoder, structuredClone, queueMicrotask,
  };
  ctx.window = ctx; ctx.globalThis = ctx; ctx.self = ctx;
  vm.createContext(ctx);
  vm.runInContext(src, ctx, { filename: 'index.html' });
  const g = ctx.__game, worlds = {};
  // one map per stage for every car in this process (a map is ~5 MB and takes ~0.2 s to build);
  // cones and boards a car knocked over stand up again when a new run starts on that map
  g.world = (id) => worlds[id] || (worlds[id] = g.buildWorld(g.STAGE_BY_ID[id]));
  g.freshWorld = (id) => { const W = g.world(id), f = W.ofl, gone = g.OB_GONE; for (let i = 0; i < f.length; i++) if (f[i] & gone) f[i] &= ~gone; return W; };
  return g;
}
module.exports = { loadGame };
