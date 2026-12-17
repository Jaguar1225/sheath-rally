// Which driver races better? One candidate policy against seven copies of a fixed rival policy, many races per stage,
// the seats changing every race. A candidate as good as the rival averages 4.5th of 8 and wins 1 race in 8.
//
//   node league_eval.js --cand runs/race-all/policy.json --rival runs/all-a/best.json --stages fi1,it2,ke3,se2,wa1,jp3 --races 16
//   node league_eval.js --cand runs/all-a/best.json --rival runs/all-a/best.json ...      (control: should give ~4.5)
//
// --jobs N runs N processes in parallel (default: cores - 1). Circuits are raced in the evaluation weather (seed 5).
'use strict';
const os = require('os'), fs = require('fs'), path = require('path'), { fork } = require('child_process');

if (process.argv[2] === '--child') {
  const { loadGame } = require('./game.js'), { RaceEnv } = require('./race_env.js');
  const g = loadGame();
  process.on('message', (m) => {
    const cand = JSON.parse(fs.readFileSync(m.cand)), rival = JSON.parse(fs.readFileSync(m.rival));
    const out = [];
    for (const t of m.tasks) {
      const e = new RaceEnv(g, { car: m.car, stages: [t.stage], cars: 8, learners: 1, randomStart: 0, botShare: 0, seed: 1000 + t.k * 7919, wxSeed: 5 });
      e.setPool([rival]);
      let o = e.reset(true, t.stage)[0], s = null;
      while (!s || !s.done) { s = e.step([g.rlForward(cand, o)]); o = s.obs[0]; }
      const me = e.learnerRuns[0], times = e.runs.filter((r) => r !== me && r.state === 'done').map((r) => r.finishT);
      out.push({ stage: t.stage, place: e.place(me), t: me.state === 'done' ? me.finishT : null, rivalT: times.length ? times.reduce((a, b) => a + b, 0) / times.length : null, hits: me.hits });
    }
    process.send(out);
  });
  return;
}

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const cand = path.resolve(arg('cand')), rival = path.resolve(arg('rival'));
if (!fs.existsSync(cand) || !fs.existsSync(rival)) { console.error('need --cand and --rival policy files'); process.exit(1); }
const stages = arg('stages', 'fi1,it2,ke3,se2,wa1,jp3').split(','), races = +arg('races', 16), jobs = +arg('jobs', Math.max(1, os.cpus().length - 1)), car = arg('car', 'kestrel');
const tasks = [];
for (const stage of stages) for (let k = 0; k < races; k++) tasks.push({ stage, k });
const n = Math.min(jobs, tasks.length), chunks = Array.from({ length: n }, () => []);
tasks.forEach((t, i) => chunks[i % n].push(t));
const t0 = Date.now();
Promise.all(chunks.map((c) => new Promise((res, rej) => {
  const p = fork(__filename, ['--child'], { cwd: __dirname });
  p.on('message', (r) => { res(r); p.kill(); });
  p.on('error', rej);
  p.send({ cand, rival, car, tasks: c });
}))).then((parts) => {
  const all = parts.flat(), by = {};
  for (const r of all) (by[r.stage] = by[r.stage] || []).push(r);
  const line = (rs) => {
    const pl = rs.reduce((a, r) => a + r.place, 0) / rs.length, wins = rs.filter((r) => r.place === 1).length / rs.length;
    const fin = rs.filter((r) => r.t != null), t = fin.length ? fin.reduce((a, r) => a + r.t, 0) / fin.length : null;
    const rt = rs.filter((r) => r.rivalT != null), rv = rt.length ? rt.reduce((a, r) => a + r.rivalT, 0) / rt.length : null;
    return `place ${pl.toFixed(2)}  wins ${(wins * 100).toFixed(0)}%  finished ${fin.length}/${rs.length}  time ${t ? t.toFixed(1) : '-'}s vs rivals ${rv ? rv.toFixed(1) : '-'}s`;
  };
  console.log(`${path.basename(path.dirname(cand))}/${path.basename(cand)} vs 7 x ${path.basename(path.dirname(rival))}/${path.basename(rival)}, ${races} races per stage (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  for (const s of stages) console.log(`  ${s.padEnd(4)} ${line(by[s])}`);
  console.log(`  all  ${line(all)}`);
  console.log('  (as good as the rival: place 4.50, wins 12%)');
});
