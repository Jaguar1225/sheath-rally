// A batch of rally environments behind stdin/stdout, one JSON message per line. train.py starts one or more of these.
//   {"cmd":"init","n":8,"car":"kestrel","stages":["fi1"],"seed":1,"randomStart":0.5}  -> {"obs_n":50}
//   {"cmd":"reset"}                         -> {"obs":[[...], ...]}
//   {"cmd":"step","actions":[[s,t,h,b],...]} -> {"obs":[...],"rew":[...],"done":[...],"info":[...]}  finished envs restart by themselves;
//                                              their last observation is in info[i].final_obs
//   {"cmd":"eval","stage":"fi1","policy":{...}}  -> one full run with the given exported policy, {"t":..,"hits":..,"trace":[...]}
'use strict';
const readline = require('readline');
const { loadGame } = require('./game.js');
const { RallyEnv } = require('./env.js');
const { RaceEnv } = require('./race_env.js');

const g = loadGame();
const OBS_N = g.RL_OBS_N, forward = (p, o) => g.rlForward(p, o);
let envs = [], races = null;   // solo: envs, one car each. race: races, `learners` env slots each
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const arr = (o) => Array.from(o, r4);
// step traffic in binary: observations go out as one base64 float32 block ("ob") and actions may come in the same way ("act", with "an"
// numbers per row). Parsing ~36,000 numbers of JSON per step was most of what kept train.py on one core while the workers waited.
const packObs = (rows) => { const n = rows.length ? rows[0].length : 0, f = new Float32Array(rows.length * n); rows.forEach((o, i) => f.set(o, i * n)); return Buffer.from(f.buffer).toString('base64'); };
const unpackAct = (m) => {
  if (!m.act) return m.actions;
  const b = Buffer.from(m.act, 'base64'), f = new Float32Array(b.buffer, b.byteOffset, b.length / 4), rows = [];
  for (let i = 0; i < f.length; i += m.an) rows.push(Array.from(f.subarray(i, i + m.an)));
  return rows;
};

readline.createInterface({ input: process.stdin }).on('line', (line) => {
  let m;
  try { m = JSON.parse(line); } catch (e) { out({ error: 'bad json' }); return; }
  try {
    if (m.cmd === 'init' && m.mode === 'race') {
      races = [];
      for (let i = 0; i < m.races; i++) races.push(new RaceEnv(g, { car: m.car, stages: m.stages, seed: (m.seed || 1) * 1000 + i, cars: m.cars, learners: m.learners, randomStart: m.randomStart, botShare: m.botShare }));
      for (const st of m.stages) g.world(st);    // build every map now, not in the middle of training (see below)
      out({ obs_n: races[0].obsN, act_n: races[0].circ ? 6 : 4, slots: m.races * m.learners });
    } else if (m.cmd === 'pool') {
      for (const r of races || []) r.setPool(m.pool);
      out({ ok: true, n: (m.pool || []).length });
    } else if (m.cmd === 'reset' && races) {
      out({ obs: races.flatMap((r) => r.reset().map(arr)) });
    } else if (m.cmd === 'step' && races) {
      m.actions = unpackAct(m);
      const obs = [], rew = [], done = [], info = [];
      let k = 0;
      for (const r of races) {
        const n = r.o.learners, s = r.step(m.actions.slice(k, k + n)); k += n;
        if (s.done) {
          const fresh = r.reset();
          s.obs.forEach((o, i) => { rew.push(r4(s.rew[i])); done.push(true); info.push(Object.assign({ final_obs: arr(o) }, s.info[i])); obs.push(fresh[i]); });
        } else s.obs.forEach((o, i) => { rew.push(r4(s.rew[i])); done.push(false); info.push(null); obs.push(o); });
      }
      out(m.act ? { ob: packObs(obs), rew, done, info } : { obs: obs.map(arr), rew, done, info });
    } else if (m.cmd === 'evalrace') {
      out(evalRace(m.stage, m.policy, m.pool, m.car));
    } else if (m.cmd === 'init') {
      envs = []; races = null;
      for (let i = 0; i < m.n; i++) envs.push(new RallyEnv(g, { car: m.car, stages: m.stages, seed: (m.seed || 1) * 1000 + i, randomStart: m.randomStart == null ? 0.5 : m.randomStart }));
      // every map is built here, while all workers start at once: built lazily, each first visit to a stage would stall
      // this worker ~0.2 s, and every other worker waits for the slowest one at each step (21 stages x 56 workers adds up)
      for (const st of m.stages) g.world(st);
      out({ obs_n: OBS_N });
    } else if (m.cmd === 'reset') {
      out({ obs: envs.map((e) => arr(e.reset())) });
    } else if (m.cmd === 'step') {
      m.actions = unpackAct(m);
      const obs = [], rew = [], done = [], info = [];
      envs.forEach((e, i) => {
        const s = e.step(m.actions[i]);
        rew.push(r4(s.r)); done.push(s.done);
        if (s.done) { s.info.final_obs = arr(s.obs); info.push(s.info); obs.push(e.reset()); } else { info.push(null); obs.push(s.obs); }
      });
      out(m.act ? { ob: packObs(obs), rew, done, info } : { obs: obs.map(arr), rew, done, info });
    } else if (m.cmd === 'eval') {
      out(evalRun(m.stage, m.policy, m.car, m.trace));
    } else if (m.cmd === 'track') {
      const tr = g.buildWorld(g.STAGE_BY_ID[m.stage]).track, x = [], y = [], w = [];
      for (let i = tr.startI - 20; i <= Math.min(tr.n - 1, tr.finishI + 20); i += 3) { x.push(Math.round(tr.x[i])); y.push(Math.round(tr.y[i])); w.push(Math.round(tr.w[i])); }
      out({ stage: m.stage, name: g.STAGE_BY_ID[m.stage].name, x, y, w, start: 20 / 3, splits: tr.splits.map((s) => Math.round((s - tr.startI + 20) / 3)) });
    } else if (m.cmd === 'bot') {
      out(botRun(m.stage, m.car, m.skill));
    } else out({ error: 'unknown cmd' });
  } catch (e) { out({ error: String(e && e.stack || e) }); }
});

// one full run from the start line with a policy exported by export_policy.py; trace = positions 10 a second (for replays)
function evalRun(stage, policy, car, wantTrace) {
  if (policy.obs_n > g.RL_OBS_N) {           // a racing policy driving alone: a race of one (no rivals in view)
    const r = evalRace(stage, policy, [], car, 1), f = r.field[0];
    return { why: f.t ? 'finish' : 'timeout', full: true, stage, t: f.t, hits: f.hits, prog: f.prog, pits: f.pits, steps: 0, trace: f.xy };
  }
  const e = new RallyEnv(g, { car: car || 'kestrel', stages: [stage], randomStart: 0 });
  let o = e.reset(true, stage), info = null, n = 0;
  const trace = [];
  while (!info) {
    const a = forward(policy, o);
    const s = e.step(a); o = s.obs; info = s.info; n++;
    if (wantTrace && n % 3 === 0) { const c = e.run.car; trace.push(Math.round(c.x * 2), Math.round(c.y * 2), Math.round(c.a * 100)); }
  }
  return Object.assign({ steps: n }, info, wantTrace ? { trace } : {});
}
// one full race: the policy in a random seat, the other seven from the pool (or the rule bot); traces for all eight
// circuits are evaluated in the same weather every time (seed 5: rain arriving mid-race), so strategies compare
function evalRace(stage, policy, pool, car, cars) {
  const e = new RaceEnv(g, { car: car || 'kestrel', stages: [stage], cars: cars || 8, learners: 1, randomStart: 0, botShare: pool && pool.length ? 0.25 : 1, seed: 7, wxSeed: 5 });
  e.setPool(pool || []);
  let o = e.reset(true, stage)[0], s = null, n = 0;
  const traces = e.runs.map(() => []);
  while (!s || !s.done) {
    s = e.step([g.rlForward(policy, o)]); o = s.obs[0]; n++;
    if (n % 3 === 0) e.runs.forEach((r, i) => { if (r.state !== 'done' || traces[i].length < 3 || !traces[i].doneMark) { traces[i].push(Math.round(r.car.x * 2), Math.round(r.car.y * 2), Math.round(r.car.a * 100)); if (r.state === 'done') traces[i].doneMark = true; } });
  }
  const field = e.runs.map((r, i) => {
    const me = r === e.learnerRuns[0], rv = e.rivals.find((x) => x.run === r);
    const tr = e.W.track, prog = Math.max(0, Math.min(1, (r.car.fi - tr.startI) / (tr.finishI - tr.startI)));
    return { who: me ? 'policy' : rv.who.kind === 'bot' ? 'bot ' + rv.who.skill.toFixed(2) : String(rv.who.id), me, place: e.place(r), t: r.state === 'done' ? r.finishT : null, hits: r.hits, prog, pits: r.pits || 0, xy: traces[i] };
  });
  const me = field.find((f) => f.me);
  return { stage, place: me.place, t: me.t, field };
}
function botRun(stage, car, skill) {
  const W = g.freshWorld(stage), run = g.makeRun(W, car || 'kestrel', 0);
  // circuits: the evaluation weather (seed 5) and the rule bot's own pit strategy, so the baseline is a fair rival
  if (W.track.circuit) { run.wx = g.makeWeather(5); run.garage = 0; run.tyre = run.tyreNext = g.bestTyreFor(run); }
  run.count = 0; const inp = { steer: 0, thr: 0, brk: 0, hb: false, boost: false }; let n = 0, stuck = 0;
  while (run.state !== 'done' && n < 120 * 900) { g.botDrive(run, skill || 1.1, inp); if (n % 4 === 0) g.boostRule(run, inp); if (run.wx && n % 4 === 0) g.botStrategy(run); g.stepRun(run, inp, null); n++; if (run.state === 'run' && run.car.speed < 4 && !run.boxCall && !(run.pitT > 0)) { if (++stuck > 360) { g.resetCar(run, 0); stuck = 0; } } else stuck = 0; }
  return { stage, t: run.state === 'done' ? run.finishT : null, hits: run.hits };
}
