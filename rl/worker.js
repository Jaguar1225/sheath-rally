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

const g = loadGame();
const OBS_N = g.RL_OBS_N, forward = (p, o) => g.rlForward(p, o);
let envs = [];
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const r4 = (v) => Math.round(v * 1e4) / 1e4;
const arr = (o) => Array.from(o, r4);

readline.createInterface({ input: process.stdin }).on('line', (line) => {
  let m;
  try { m = JSON.parse(line); } catch (e) { out({ error: 'bad json' }); return; }
  try {
    if (m.cmd === 'init') {
      envs = [];
      for (let i = 0; i < m.n; i++) envs.push(new RallyEnv(g, { car: m.car, stages: m.stages, seed: (m.seed || 1) * 1000 + i, randomStart: m.randomStart == null ? 0.5 : m.randomStart }));
      out({ obs_n: OBS_N });
    } else if (m.cmd === 'reset') {
      out({ obs: envs.map((e) => arr(e.reset())) });
    } else if (m.cmd === 'step') {
      const obs = [], rew = [], done = [], info = [];
      envs.forEach((e, i) => {
        const s = e.step(m.actions[i]);
        rew.push(r4(s.r)); done.push(s.done);
        if (s.done) { s.info.final_obs = arr(s.obs); info.push(s.info); obs.push(arr(e.reset())); } else { info.push(null); obs.push(arr(s.obs)); }
      });
      out({ obs, rew, done, info });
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
function botRun(stage, car, skill) {
  const W = g.buildWorld(g.STAGE_BY_ID[stage]), run = g.makeRun(W, car || 'kestrel', 0);
  run.count = 0; const inp = { steer: 0, thr: 0, brk: 0, hb: false, boost: false }; let n = 0, stuck = 0;
  while (run.state !== 'done' && n < 120 * 400) { g.botDrive(run, skill || 1.1, inp); g.stepRun(run, inp, null); n++; if (run.state === 'run' && run.car.speed < 4) { if (++stuck > 360) { g.resetCar(run, 0); stuck = 0; } } else stuck = 0; }
  return { stage, t: run.state === 'done' ? run.finishT : null, hits: run.hits };
}
