"""Train a Sheath Rally driver with PPO. Runs the same on a lab PC, the community server or a cloud Linux box.

    python train.py --name fi1-a --stages fi1 --steps 3000000 --envs 16 --workers 2
    python train.py --name all-a --stages all --steps 30000000 --envs 32 --workers 8 --eval-stages fi1,ke1,ma1
    python train.py --name fi1-a --resume            # carry on from the last checkpoint, same settings

Racing (8 cars on the stage at once, growing against each other):
    python train.py --name race-fi1 --stages fi1 --race --cars 8 --learners 4 --envs 16 --seed-pool fi1-a
  `learners` seats of each race are driven by the policy being trained, the rest by rivals: snapshots of this run taken at
  every evaluation (the league pool, newest picked most) and the rule bot (--bot-share). --seed-pool puts other runs'
  best policies in the pool from the start. Each evaluation then also runs one full race (policy + 7 rivals) and keeps
  all eight lines for the replay.

Everything goes to rl/runs/<name>/ (see runlog.py). Create the file STOP there to stop after saving.
Each evaluation drives every evaluation stage once from the start line, deterministically, and compares the time with the
rule-based bot's best (baseline.json). ratio < 1 means faster than the bot.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

# Runs saved under numpy 2 name numpy._core inside their pickles (model.zip spaces, vecnorm.pkl). A machine with
# numpy 1 (e.g. NVIDIA containers) can still read them: point those names at numpy.core.
try:
    import numpy._core.numeric  # noqa: E402,F401
except ImportError:
    import importlib  # noqa: E402
    if "numpy._core" not in sys.modules:
        try:
            importlib.import_module("numpy._core")              # numpy 1.26 has a stub of it
        except ImportError:
            sys.modules["numpy._core"] = importlib.import_module("numpy.core")
    for _m in ("numeric", "multiarray", "_multiarray_umath", "fromnumeric", "shape_base", "umath", "records", "defchararray"):
        try:
            sys.modules.setdefault("numpy._core." + _m, importlib.import_module("numpy.core." + _m))
        except ImportError:
            pass
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402

from rally_env import RallyVecEnv, Worker  # noqa: E402
from runlog import RUNS, RunLog  # noqa: E402

ALL_STAGES = ["fi1", "fi2", "fi3", "it1", "it2", "it3", "ke1", "ke2", "ke3", "se1", "se2", "se3",
              "wa1", "wa2", "wa3", "ma1", "ma2", "ma3", "jp1", "jp2", "jp3"]
CIRCUITS = ["gp1", "gp2", "gp3", "gp4", "gp5"]          # closed circuits raced over laps (index.html, 95_circuits)
BASELINE = HERE / "baseline.json"


def stages_arg(s: str) -> list[str]:
    if s == "all":
        return list(ALL_STAGES)
    if s == "circuits":
        return list(CIRCUITS)
    if s == "everything":
        return ALL_STAGES + CIRCUITS
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in ALL_STAGES + CIRCUITS]
    if bad:
        raise SystemExit(f"unknown stages: {bad}")
    return out


def export_policy(model: PPO, norm: VecNormalize) -> dict:
    """The actor as plain numbers: obs normalising, hidden layers, mean action (what the browser and worker.js run)."""
    layers = []
    mods = list(model.policy.mlp_extractor.policy_net) + [model.policy.action_net]
    for i, m in enumerate(mods):
        if isinstance(m, torch.nn.Linear):
            nxt = mods[i + 1] if i + 1 < len(mods) else None
            act = "tanh" if isinstance(nxt, torch.nn.Tanh) else ("relu" if isinstance(nxt, torch.nn.ReLU) else "linear")
            if act == "relu":
                raise SystemExit("export supports tanh networks only")
            layers.append({"w": np.round(m.weight.detach().cpu().numpy(), 5).tolist(),
                           "b": np.round(m.bias.detach().cpu().numpy(), 5).tolist(), "act": act})
    rms = norm.obs_rms
    return {"format": "rally-policy/1", "obs_n": int(rms.mean.shape[0]), "mean": np.round(rms.mean, 5).tolist(),
            "var": np.round(rms.var, 5).tolist(), "clip": float(norm.clip_obs), "layers": layers}


def init_from(model: PPO, norm: VecNormalize, src: str, log) -> None:
    """Start from another run's weights. A solo driver (50 inputs) can seed a racing one (67): the extra rival inputs
    start with zero weight, so at first it drives exactly like the solo driver and learns what the rivals mean."""
    d = RUNS / src
    ck = d / "model.zip" if (d / "model.zip").is_file() else d / "best_model.zip"     # a run cut off has only its best
    if not ck.is_file():
        raise SystemExit(f"--init-from {src}: no checkpoint (model.zip or best_model.zip)")
    old = PPO.load(ck, device="cpu", custom_objects={"lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2})
    sd_new, sd_old = model.policy.state_dict(), old.policy.state_dict()
    copied = 0
    for k, v in sd_old.items():
        if k not in sd_new:
            continue
        t = sd_new[k]
        if t.shape == v.shape:
            sd_new[k] = v.clone(); copied += 1
        elif t.dim() == v.dim() and all(a >= b for a, b in zip(t.shape, v.shape)):
            # more inputs (new observations, zero weight) and/or more outputs (new actions: start at the new
            # model's own initial values, so a circuit driver first behaves like its source and never boxes)
            nv = t.clone() if (k.endswith("log_std") or t.dim() == 1) else torch.zeros_like(t)
            if t.dim() == 2 and t.shape[0] > v.shape[0]:
                nv[v.shape[0]:] = t[v.shape[0]:] * 0.1
            nv[tuple(slice(0, n) for n in v.shape)] = v; sd_new[k] = nv; copied += 1
    model.policy.load_state_dict(sd_new)
    import pickle
    if not (d / "vecnorm.pkl").is_file():
        log(f"init from {src}: {copied} tensors copied, no input statistics (vecnorm.pkl) — they start fresh")
        return
    with open(d / "vecnorm.pkl", "rb") as f:
        on = pickle.load(f)
    m = on.obs_rms.mean.shape[0]
    norm.obs_rms.mean[:m] = on.obs_rms.mean; norm.obs_rms.var[:m] = on.obs_rms.var; norm.obs_rms.count = on.obs_rms.count
    norm.ret_rms = on.ret_rms
    log(f"init from {src}: {copied} tensors copied ({m} of {norm.obs_rms.mean.shape[0]} inputs known)")


def baseline_for(stages: list[str], car: str) -> dict:
    """Rule bot's time per stage (skill 1.1, its best setting). Cached in baseline.json per car."""
    data = json.loads(BASELINE.read_text()) if BASELINE.is_file() else {}
    if data.get("_rule") != "boost1+gp2v2":  # times from before the bot boosted by the rule, or from the old gp2: measure again
        data = {"_rule": "boost1+gp2v2"}
    have = data.setdefault(car, {})
    # circuits are measured in the evaluation weather (seed 5) with the bot's pit strategy: kept under their own name
    key = lambda s: s + "@wx5" if s in CIRCUITS else s
    missing = [s for s in stages if key(s) not in have]
    if missing:
        w = Worker()
        try:
            for s in missing:
                have[key(s)] = w.call({"cmd": "bot", "stage": s, "car": car, "skill": 1.1})["t"]
        finally:
            w.close()
        BASELINE.write_text(json.dumps(data, indent=1))
    return {s: have[key(s)] for s in stages}


class Watch(BaseCallback):
    def __init__(self, run: RunLog, a, norm: VecNormalize, base: dict, venv=None):
        super().__init__()
        self.run, self.a, self.norm, self.base, self.venv = run, a, norm, base, venv
        self.t0 = time.time()
        self.next_eval = 0
        self.ev = Worker()
        self.eps: list[dict] = []
        self.best = (run.meta.get("best") or {}).get("ratio")
        self.pool: list[dict] = []
        if a.race:
            pd = run.dir / "pool"
            pd.mkdir(exist_ok=True)
            for name in a.seed_pool:
                f = RUNS / name / "best.json"
                if f.is_file():
                    pol = json.loads(f.read_text())
                    pol["id"] = f"{name}@best"
                    self.pool.append(pol)
                else:
                    run.log(f"seed pool: {name} has no best.json, skipped")
            for f in sorted(pd.glob("*.json"), key=lambda p: int(p.stem))[-a.pool_size:]:     # resumed: the snapshots so far
                pol = json.loads(f.read_text())
                pol["id"] = f"{a.name}@{f.stem}"
                self.pool.append(pol)
            run.log(f"league pool: {[p['id'] for p in self.pool] or 'empty (rule bots only)'}")
        (run.dir / "tracks").mkdir(exist_ok=True)
        for st in a.eval_stages:            # road outlines for the replays on the community screen
            f = run.dir / "tracks" / f"{st}.json"
            if not f.is_file():
                f.write_text(json.dumps(self.ev.call({"cmd": "track", "stage": st})))

    def _on_step(self) -> bool:
        for inf in self.locals["infos"]:
            if inf.get("rally"):
                self.eps.append(inf)
        if self.run.stop_requested():
            self.run.log("STOP file found: saving and stopping")
            return False
        if self.a.max_minutes and time.time() - self.t0 > self.a.max_minutes * 60:
            self.run.log("time limit reached")
            return False
        return True

    def _on_rollout_end(self) -> None:
        steps = int(self.num_timesteps)
        eps, self.eps = self.eps, []
        if not hasattr(self, "last"):
            self.last = (0, self.t0)
        full = [e for e in eps if e.get("full")]
        rec = {"steps": steps, "seconds": round(time.time() - self.t0, 1),
               "fps": int((steps - self.last[0]) / max(1e-6, time.time() - self.last[1])),
               "episodes": len(eps), "reward": round(float(np.mean([x["episode"]["r"] for x in eps])), 3) if eps else None,
               "progress": round(float(np.mean([e["prog"] for e in eps])), 4) if eps else None,
               "stuck": round(sum(e["why"] == "stuck" for e in eps) / len(eps), 3) if eps else None,
               "finish_rate": round(sum(e["why"] == "finish" for e in full) / len(full), 3) if full else None,
               "finish_t": round(float(np.mean([e["t"] for e in full if e["t"]])), 2) if any(e["t"] for e in full) else None,
               "hits": round(float(np.mean([e["hits"] for e in eps])), 2) if eps else None}
        if eps and any("pits" in e for e in eps):
            rec["pits"] = round(float(np.mean([e.get("pits", 0) for e in eps])), 3)
        if self.a.race and eps:
            pl = [e["place"] for e in eps if e.get("place")]
            if pl:
                rec["place"] = round(float(np.mean(pl)), 3)
                rec["wins"] = round(sum(p == 1 for p in pl) / len(pl), 3)
        for k in ("train/entropy_loss", "train/value_loss", "train/approx_kl", "train/clip_fraction", "train/explained_variance", "train/std"):
            v = self.logger.name_to_value.get(k)
            if v is not None:
                rec[k.split("/")[1]] = round(float(v), 5)
        self.run.line("metrics.jsonl", rec)
        self.last = (steps, time.time())
        self.run.meta["steps"] = steps
        self.run.save()
        if steps >= self.next_eval:
            self.next_eval = steps + self.a.eval_every
            self.evaluate(steps)

    def evaluate(self, steps: int) -> None:
        pol = export_policy(self.model, self.norm)
        d = self.run.dir
        (d / "policy.json.tmp").write_text(json.dumps(pol))
        (d / "policy.json.tmp").replace(d / "policy.json")
        res, ratios = {}, []
        for s in self.a.eval_stages:
            r = self.ev.call({"cmd": "eval", "stage": s, "policy": pol, "car": self.a.car, "trace": True})
            tr = r.pop("trace", [])
            (d / "traces" / f"{steps}-{s}.json").write_text(json.dumps({"stage": s, "steps": steps, "t": r.get("t"), "xy": tr}))
            b = self.base.get(s)
            ratio = r["t"] / b if r.get("t") and b else None
            res[s] = {"t": r.get("t"), "hits": r.get("hits"), "prog": round(r.get("prog", 0), 4), "why": r.get("why"), "bot": b, "pits": r.get("pits"),
                      "ratio": None if ratio is None else round(ratio, 4)}
            ratios.append(ratio if ratio is not None else 1 + (2 - r.get("prog", 0)))   # unfinished counts as worse than any finish
        mean = round(float(np.mean(ratios)), 4)
        rec = {"steps": steps, "seconds": round(time.time() - self.t0, 1), "ratio": mean, "stages": res}
        if self.a.race:
            race = {}
            for s in self.a.eval_stages:
                r = self.ev.call({"cmd": "evalrace", "stage": s, "policy": pol, "pool": self.pool, "car": self.a.car})
                (d / "traces" / f"race-{steps}-{s}.json").write_text(json.dumps({"stage": s, "steps": steps, "field": r["field"]}))
                race[s] = {"place": r["place"], "t": r["t"], "field": [{"who": f["who"], "place": f["place"], "t": f["t"], "me": f["me"]} for f in r["field"]]}
            rec["race"] = race
            rec["place"] = round(float(np.mean([v["place"] for v in race.values()])), 3)
            # this version joins the league for the races that follow
            snap = dict(pol, id=f"{self.a.name}@{steps}")
            (d / "pool" / f"{steps}.json").write_text(json.dumps(pol))
            self.pool = (self.pool + [snap])[-self.a.pool_size:]
            for f in sorted((d / "pool").glob("*.json"), key=lambda p: int(p.stem))[:-self.a.pool_size]:
                f.unlink()
            self.venv.set_pool(self.pool)
        self.run.line("evals.jsonl", rec)
        msg = " ".join(f"{s}:{v['t'] if v['t'] else 'DNF ' + str(round(v['prog'] * 100)) + '%'}" for s, v in res.items())
        if self.a.race:
            msg += "  race: " + " ".join(f"{s} P{v['place']}" for s, v in rec["race"].items())
        self.run.log(f"eval @{steps:,}: ratio {mean:.3f}  {msg}")
        if self.best is None or mean < self.best:
            self.best = mean
            shutil.copyfile(d / "policy.json", d / "best.json")
            self.model.save(d / "best_model.zip")
            self.run.meta["best"] = {"ratio": mean, "steps": steps, "stages": res}
            self.run.save()

    def close(self) -> None:
        self.ev.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--stages", default="fi1", help="comma list, 'all' (21 rally stages), 'circuits' (5) or 'everything'")
    ap.add_argument("--eval-stages", default="", help="default: the training stages (at most 6)")
    ap.add_argument("--car", default="kestrel")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--random-start", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--net", default="256,256")
    ap.add_argument("--eval-every", type=int, default=200_000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--threads", type=int, default=1, help="torch threads (leave the cores to the workers)")
    ap.add_argument("--race", action="store_true", help="8 cars on the stage at once (league self-play)")
    ap.add_argument("--cars", type=int, default=8)
    ap.add_argument("--learners", type=int, default=4, help="seats per race driven by the policy being trained")
    ap.add_argument("--bot-share", type=float, default=0.3, help="share of rival seats given to the rule bot")
    ap.add_argument("--pool-size", type=int, default=8)
    ap.add_argument("--seed-pool", default="", help="comma list of other runs whose best policy starts in the pool")
    ap.add_argument("--init-from", default="", help="start from another run's weights (a solo run can seed a race run)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    d = RUNS / a.name
    if a.resume:
        if not (d / "run.json").is_file():
            raise SystemExit(f"no run {a.name}")
        cfg = json.loads((d / "run.json").read_text())["config"]
        for k, v in cfg.items():
            if k not in ("resume", "max_minutes", "steps", "workers", "envs", "threads"):
                setattr(a, k, v)
    elif (d / "run.json").is_file():
        raise SystemExit(f"run {a.name} exists (use --resume or another name)")
    a.seed_pool = [x for x in a.seed_pool.split(",") if x] if isinstance(a.seed_pool, str) else (a.seed_pool or [])
    if a.race and not 2 <= a.cars <= 8 or a.learners > a.cars:
        raise SystemExit("--cars 2..8 and --learners <= --cars")
    a.stages = stages_arg(a.stages) if isinstance(a.stages, str) else a.stages
    if any(x in CIRCUITS for x in a.stages):
        # circuits run in the race environment (weather, tyres, pit calls); alone it is a race of one
        if not a.race:
            a.race, a.cars, a.learners = True, 1, 1
        if a.gamma == 0.995:
            a.gamma = 0.998          # a pit stop pays off laps later: look further ahead
    a.eval_stages = (stages_arg(a.eval_stages) if isinstance(a.eval_stages, str) and a.eval_stages else a.eval_stages) or a.stages[:6]
    torch.set_num_threads(a.threads)

    run = RunLog(a.name, {k: v for k, v in vars(a).items() if k != "resume"})
    base = baseline_for(sorted(set(a.eval_stages)), a.car)
    run.meta["baseline"] = base
    run.save()
    run.log(f"start {'(resume) ' if a.resume else ''}{a.name}: stages {','.join(a.stages)}  envs {a.envs} x workers {a.workers}  bot {base}")

    venv = RallyVecEnv(a.envs, a.workers, a.stages, a.car, seed=zlib.crc32(a.name.encode()) % 9999, random_start=a.random_start,
                       race={"cars": a.cars, "learners": a.learners, "bot_share": a.bot_share} if a.race else None)
    status = "failed"
    try:
        if a.resume and (d / "model.zip").is_file():
            norm = VecNormalize.load(str(d / "vecnorm.pkl"), venv)
            model = PPO.load(d / "model.zip", env=norm, device="cpu")
        else:
            norm = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=a.gamma)
            net = [int(x) for x in str(a.net).split(",")]
            model = PPO("MlpPolicy", norm, learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs,
                        gamma=a.gamma, gae_lambda=0.95, ent_coef=a.ent, clip_range=0.2, device="cpu", verbose=0,
                        policy_kwargs={"net_arch": {"pi": net, "vf": net}, "activation_fn": torch.nn.Tanh, "log_std_init": -0.5})
            if a.init_from:
                init_from(model, norm, a.init_from, run.log)
        cb = Watch(run, a, norm, base, venv)
        if a.race:
            venv.set_pool(cb.pool)
        try:
            # --steps is the total for the run: a resumed run trains only what is left
            left = a.steps - int(model.num_timesteps) if a.resume else a.steps
            if left > 0:
                model.learn(total_timesteps=left, callback=cb, reset_num_timesteps=not a.resume)
                cb.evaluate(int(model.num_timesteps))
            else:
                run.log(f"already at {int(model.num_timesteps):,} steps (--steps {a.steps:,}): nothing to do")
            status = "stopped" if run.stop_requested() else "done"
        finally:
            model.save(d / "model.zip")
            norm.save(str(d / "vecnorm.pkl"))
            cb.close()
    except KeyboardInterrupt:
        status = "stopped"
    except Exception as e:  # noqa: BLE001
        run.log(f"failed: {e!r}")
        raise
    finally:
        venv.close()
        run.log(f"end: {status}")
        run.finish(status)


if __name__ == "__main__":
    main()
