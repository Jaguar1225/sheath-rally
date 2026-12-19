// Eight cars on one stage at once. `learners` of them are driven by the policy being trained (one env slot each);
// the rest are rivals: snapshots of earlier versions of the same policy (the league pool) or the rule bot.
// Everyone pushes everyone. Rewards on top of the solo ones (env.js): +0.25 for each place gained (−0.25 lost),
// and at the finish 5 + (8 − place) × 0.6. A race ends when every car is in, 20 s after the winner, or at the time limit;
// half the races start from a grid at a random point of the stage and last 30 s, so the whole stage gets raced.
// Learner slots end together with their race (finished cars wait with zero reward).
'use strict';
const REPEAT = 4;

class RaceEnv {
  constructor(g, opts) {
    this.g = g;
    this.o = { car: 'kestrel', stages: ['fi1'], cars: 8, learners: 4, randomStart: 0.5, segSeconds: 30, seed: 1, botShare: 0.3 };
    for (const k in opts || {}) if (opts[k] != null) this.o[k] = opts[k];
    this.rng = mulberry(this.o.seed); this.pool = [];
    this.inp = []; for (let i = 0; i < this.o.cars; i++) this.inp.push({ steer: 0, thr: 0, brk: 0, hb: false, boost: false });
    // circuits: weather, tyres and the pit join the view (13 more numbers) and the actions (box, tyre)
    this.circ = this.o.stages.some((id) => g.STAGE_BY_ID[id].circuit);
    this.obsN = this.circ ? g.RL_CIRC_N : g.RL_RACE_N;
    this.obs = []; for (let i = 0; i < this.o.learners; i++) this.obs.push(new Float32Array(this.obsN));
    this.ob2 = new Float32Array(g.RL_CIRC_N); this.ob1 = new Float32Array(g.RL_OBS_N);
  }
  world(id) { return this.g.freshWorld(id); }   // shared by every car in this process (game.js)
  setPool(pool) { this.pool = pool || []; }
  // who drives the rival seats: a pool snapshot (newest more often) or the rule bot at a random skill
  rival() {
    if (!this.pool.length || this.rng() < this.o.botShare) return { kind: 'bot', skill: 0.85 + this.rng() * 0.3 };
    const n = this.pool.length, i = Math.min(n - 1, Math.floor(n * Math.sqrt(this.rng())));
    return { kind: 'pol', pol: this.pool[i], id: this.pool[i].id || ('pool' + i) };
  }
  reset(full, stageId) {
    const g = this.g, o = this.o, st = stageId || o.stages[(this.rng() * o.stages.length) | 0];
    const W = this.world(st), tr = W.track;
    this.stage = st; this.W = W;
    this.full = full || this.rng() >= o.randomStart;
    this.runs = []; this.who = [];
    for (let i = 0; i < o.cars; i++) {
      const r = g.makeRun(W, o.car, i % 5); r.count = 0; r.state = 'run'; this.runs.push(r);
    }
    // seats: learners and rivals mixed over the grid
    const seats = [...Array(o.cars).keys()];
    for (let i = seats.length - 1; i > 0; i--) { const j = (this.rng() * (i + 1)) | 0; [seats[i], seats[j]] = [seats[j], seats[i]]; }
    this.learnerRuns = seats.slice(0, o.learners).map((s) => this.runs[s]);
    this.rivals = seats.slice(o.learners).map((s) => ({ run: this.runs[s], who: this.rival(), k: 0 }));
    const fi = this.full ? null : tr.startI + 40 + this.rng() * (tr.finishI - tr.startI - 250);
    g.rlGrid(W, this.runs, fi);
    if (W.track.circuit) {
      // one sky for the whole race; eval races pass a fixed weather seed so evaluations compare
      const tl = g.makeWeather(this.o.wxSeed != null ? this.o.wxSeed : (this.rng() * 4294967296) >>> 0);
      this.runs.forEach((r, s) => { r.wx = tl; r.garage = s % 8; r.field = this.runs; });   // field: the pit assist keeps off the car ahead
      // a race that starts mid-lap (random start) is also mid-race: the clock and lap count move on accordingly
      if (!this.full) { const t0 = this.rng() * 90; this.runs.forEach((r) => { r.t = t0; r.split = Math.floor((r.car.fi - tr.startI) / tr.circuit.L); r.wear = Math.max(0.2, 1 - this.rng() * 0.7); }); }
      this.runs.forEach((r) => { r.tyre = r.tyreNext = g.bestTyreFor(r); r.car.tg = g.tyreGrip(r); });
    }
    this.limit = this.full ? 120 * 60 * 4 : 120 * o.segSeconds;
    this.steps = 0; this.winnerAt = null; this.placeOf = new Map(); this.finishOrder = [];
    this.best = this.learnerRuns.map((r) => r.car.fi); this.still = this.learnerRuns.map(() => 0);
    this.lastPlace = this.learnerRuns.map((r) => this.place(r));
    return this.learnerRuns.map((r, i) => Array.from(g.rlObserve(r, this.obs[i], this.runs)));
  }
  // rivals on a circuit box on the rule bot's strategy, like the learners (their own pit output only with pitRl)
  // (learned box outputs never fired, so pool rivals stayed out on slicks in the rain and every learner won)
  rivalPits(rv, out) { const g = this.g; if (!rv.run.wx) return; if (this.o.pitRl && out && out.length >= 6) g.rlPitAct(rv.run, out); else g.botStrategy(rv.run); }
  place(run) {
    if (this.placeOf.has(run)) return this.placeOf.get(run);
    let p = 1 + this.finishOrder.length;
    for (const r of this.runs) if (r !== run && r.state !== 'done' && r.car.fi > run.car.fi) p++;
    return p;
  }
  step(actions) {
    const g = this.g, L = this.learnerRuns;
    // pit calls for learners: the rule strategy unless asked to learn them (pitRl). Learned box outputs never
    // reached the threshold in evaluation, so learners drove the wet laps on slicks and learned nothing from them.
    L.forEach((r, i) => { g.rlAct(actions[i], this.inp[i]); g.boostRule(r, this.inp[i]); if (r.wx) { if (this.o.pitRl) g.rlPitAct(r, actions[i]); else g.botStrategy(r); } });
    const fi0 = L.map((r) => r.car.fi), hits0 = L.map((r) => r.hits), done0 = L.map((r) => r.state === 'done');
    for (let k = 0; k < REPEAT; k++) {
      if (k === 0) for (const rv of this.rivals) {
        if (rv.run.state === 'done') continue;
        if (rv.who.kind === 'pol') {
          const big = rv.who.pol.obs_n > g.RL_OBS_N, ob = big ? (this._obr || (this._obr = {}))[rv.who.pol.obs_n] || (this._obr[rv.who.pol.obs_n] = new Float32Array(rv.who.pol.obs_n)) : this.ob1;
          const out = g.rlForward(rv.who.pol, g.rlObserve(rv.run, ob, big ? this.runs : null));
          g.rlAct(out, rv.inp || (rv.inp = { steer: 0, thr: 0, brk: 0, hb: false, boost: false })); g.boostRule(rv.run, rv.inp);
          this.rivalPits(rv, out);
        } else this.rivalPits(rv, null);
      }
      L.forEach((r, i) => { if (r.state !== 'done') g.stepRun(r, this.inp[i], null); });
      for (const rv of this.rivals) {
        if (rv.run.state === 'done') continue;
        if (rv.who.kind === 'bot') { rv.inp = rv.inp || { steer: 0, thr: 0, brk: 0, hb: false, boost: false }; g.botDrive(rv.run, rv.who.skill, rv.inp); g.boostRule(rv.run, rv.inp); }
        g.stepRun(rv.run, rv.inp, null);
      }
      g.rlCollide(this.runs);
      for (const r of this.runs) if (r.state === 'done' && !this.placeOf.has(r)) { this.finishOrder.push(r); this.placeOf.set(r, this.finishOrder.length); if (this.winnerAt == null) this.winnerAt = this.steps; }
      this.steps++;
    }
    // rivals that stall get put back on the road
    for (const rv of this.rivals) { const c = rv.run.car; rv.stuck = (c.speed < 4 && rv.run.state === 'run' && !rv.run.boxCall && !(rv.run.pitT > 0)) ? (rv.stuck || 0) + REPEAT : 0; if (rv.stuck > 360) { g.resetCar(rv.run, 0); rv.stuck = 0; } }
    const rew = [];
    L.forEach((r, i) => {
      if (done0[i]) { rew.push(0); return; }
      const c = r.car;
      let x = (c.fi - fi0[i]) * g.STEP / 100 - 0.003;
      if (r.hits > hits0[i]) x -= 0.4 * (r.hits - hits0[i]);
      if (!c.on) x -= 0.01;
      if (r.wx) x += 0.02 * ((c.tg || 1) - 0.9);
      const p = this.place(r);
      x += 0.25 * (this.lastPlace[i] - p); this.lastPlace[i] = p;
      if (r.state === 'done') x += 5 + (this.o.cars - p) * 0.6;
      if (c.fi > this.best[i] + 0.5) { this.best[i] = c.fi; this.still[i] = 0; } else this.still[i] += REPEAT;
      if (r.boxCall || r.pitT > 0) this.still[i] = 0;
      if (this.still[i] > 120 * 4) { g.resetCar(r, 0); this.still[i] = 0; x -= 1; }
      rew.push(x);
    });
    const allIn = this.runs.every((r) => r.state === 'done');
    let why = '';
    if (allIn) why = 'finish';
    else if (this.winnerAt != null && this.steps - this.winnerAt > 120 * 20) why = 'finish';
    else if (this.steps >= this.limit) why = this.full ? 'timeout' : 'segment';
    const obs = L.map((r, i) => Array.from(g.rlObserve(r, this.obs[i], this.runs)));
    if (!why) return { obs, rew, done: false };
    const tr = this.W.track, prog = (r) => clamp((r.car.fi - tr.startI) / (tr.finishI - tr.startI), 0, 1);
    const info = L.map((r) => ({ why: r.state === 'done' ? 'finish' : why, full: this.full, stage: this.stage, t: r.state === 'done' ? r.finishT : null, hits: r.hits, prog: prog(r), place: this.place(r), cars: this.o.cars, pits: r.pits || 0 }));
    return { obs, rew, done: true, info };
  }
}
function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
module.exports = { RaceEnv };
