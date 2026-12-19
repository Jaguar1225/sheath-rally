// One rally car as a learning environment. The physics is the game's own (game.js loads index.html).
// Decisions are made every REPEAT physics steps (120 Hz / 4 = 30 a second, like a quick human).
//
// What the driver sees (all in the car's own frame, so one policy can drive any stage):
//   speed along and across the car, yaw rate, heading against the road, position across the road, slip, air,
//   boosts in hand and the drift gauge, tyre wear, whether it is on the road, its current steering,
//   and 12 points of the road ahead (where the centre line is and how wide the road is there).
// Actions: [steer -1..1, throttle(+)/brake(-) -1..1, handbrake >0.5, boost >0.5].
// Reward: distance gained along the road, small costs for time, hitting things and leaving the road,
// a bonus for finishing. An episode ends at the finish, when the car makes no progress for 4 s, or at a time limit.
'use strict';
// the observation itself and the action mapping live in index.html (rlObserve, rlAct) so the game's AI driver sees the same thing
const REPEAT = 4;

class RallyEnv {
  constructor(g, opts) {
    this.g = g; this.o = { car: 'kestrel', stages: ['fi1'], randomStart: 0.5, segSeconds: 30, seed: 1 };
    for (const k in opts || {}) if (opts[k] != null) this.o[k] = opts[k];
    this.rng = mulberry(this.o.seed); this.obs = new Float32Array(g.RL_OBS_N);
    this.inp = { steer: 0, thr: 0, brk: 0, hb: false, boost: false };
  }
  world(id) { return this.g.freshWorld(id); }   // shared by every car in this process (game.js)
  // full: from the start line to the finish (evaluation); otherwise maybe from a random point for a short stretch
  reset(full, stageId) {
    const g = this.g, st = stageId || this.o.stages[(this.rng() * this.o.stages.length) | 0];
    const W = this.world(st), tr = W.track;
    this.stage = st; this.W = W;
    this.run = g.makeRun(W, this.o.car, 0); this.run.count = 0; this.run.state = 'run';
    this.full = full || this.rng() >= this.o.randomStart;
    if (!this.full) {
      const fi = tr.startI + this.rng() * (tr.finishI - tr.startI - 150);
      const P = g.trackPoint(tr, fi, 0, {}), c = this.run.car;
      c.x = P.x; c.y = P.y; c.a = P.a; c.fi = fi;
      const v = this.rng() * 120; c.vx = Math.cos(P.a) * v; c.vy = Math.sin(P.a) * v;
    }
    this.limit = this.full ? 120 * 60 * 4 : 120 * this.o.segSeconds;  // physics steps
    this.steps = 0; this.best = this.run.car.fi; this.still = 0; this.hits = 0;
    return this.observe();
  }
  step(a) {
    const g = this.g, run = this.run, car = run.car, inp = this.inp;
    g.rlAct(a, inp); g.boostRule(this.run, inp);   // boost by the game's rule, as the game's AI drivers do
    const fi0 = car.fi, hits0 = run.hits;
    let done = false, finished = false;
    for (let k = 0; k < REPEAT; k++) {
      g.stepRun(run, inp, null); this.steps++;
      if (run.state === 'done') { done = finished = true; break; }
    }
    const gain = car.fi - fi0;
    let r = gain * this.g.STEP / 100 - 0.003;
    if (run.hits > hits0) r -= 0.4 * (run.hits - hits0);
    if (!car.on) r -= 0.01;
    if (car.fi > this.best + 0.5) { this.best = car.fi; this.still = 0; } else this.still += REPEAT;
    let why = '';
    if (finished) { r += 5; why = 'finish'; }
    else if (this.still > 120 * 4) { r -= 2; done = true; why = 'stuck'; }
    else if (this.steps >= this.limit) { done = true; why = this.full ? 'timeout' : 'segment'; }
    return { obs: this.observe(), r, done, info: done ? { why, full: this.full, stage: this.stage, t: finished ? run.finishT : null, hits: run.hits, prog: this.progress() } : null };
  }
  progress() { const tr = this.W.track; return clamp((this.run.car.fi - tr.startI) / (tr.finishI - tr.startI), 0, 1); }
  observe() { return this.g.rlObserve(this.run, this.obs); }
}
function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
module.exports = { RallyEnv, REPEAT };
