"""Train a Sheath Rally driver with PPO. Runs the same on a lab PC, the community server or a cloud Linux box.

    python train.py --name fi1-a --stages fi1 --steps 3000000 --envs 16 --workers 2
    python train.py --name all-a --stages all --steps 30000000 --envs 32 --workers 8 --eval-stages fi1,ke1,ma1
    python train.py --name fi1-a --resume            # carry on from the last checkpoint, same settings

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
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import VecNormalize  # noqa: E402

from rally_env import RallyVecEnv, Worker  # noqa: E402
from runlog import RUNS, RunLog  # noqa: E402

ALL_STAGES = ["fi1", "fi2", "fi3", "it1", "it2", "it3", "ke1", "ke2", "ke3", "se1", "se2", "se3",
              "wa1", "wa2", "wa3", "ma1", "ma2", "ma3", "jp1", "jp2", "jp3"]
BASELINE = HERE / "baseline.json"


def stages_arg(s: str) -> list[str]:
    if s == "all":
        return list(ALL_STAGES)
    out = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in out if x not in ALL_STAGES]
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


def baseline_for(stages: list[str], car: str) -> dict:
    """Rule bot's time per stage (skill 1.1, its best setting). Cached in baseline.json per car."""
    data = json.loads(BASELINE.read_text()) if BASELINE.is_file() else {}
    have = data.setdefault(car, {})
    missing = [s for s in stages if s not in have]
    if missing:
        w = Worker()
        try:
            for s in missing:
                have[s] = w.call({"cmd": "bot", "stage": s, "car": car, "skill": 1.1})["t"]
        finally:
            w.close()
        BASELINE.write_text(json.dumps(data, indent=1))
    return {s: have[s] for s in stages}


class Watch(BaseCallback):
    def __init__(self, run: RunLog, a, norm: VecNormalize, base: dict):
        super().__init__()
        self.run, self.a, self.norm, self.base = run, a, norm, base
        self.t0 = time.time()
        self.next_eval = 0
        self.ev = Worker()
        self.eps: list[dict] = []
        self.best = (run.meta.get("best") or {}).get("ratio")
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
            res[s] = {"t": r.get("t"), "hits": r.get("hits"), "prog": round(r.get("prog", 0), 4), "why": r.get("why"), "bot": b,
                      "ratio": None if ratio is None else round(ratio, 4)}
            ratios.append(ratio if ratio is not None else 1 + (2 - r.get("prog", 0)))   # unfinished counts as worse than any finish
        mean = round(float(np.mean(ratios)), 4)
        self.run.line("evals.jsonl", {"steps": steps, "seconds": round(time.time() - self.t0, 1), "ratio": mean, "stages": res})
        msg = " ".join(f"{s}:{v['t'] if v['t'] else 'DNF ' + str(round(v['prog'] * 100)) + '%'}" for s, v in res.items())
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
    ap.add_argument("--stages", default="fi1", help="comma list or 'all'")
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
    a.stages = stages_arg(a.stages) if isinstance(a.stages, str) else a.stages
    a.eval_stages = (stages_arg(a.eval_stages) if isinstance(a.eval_stages, str) and a.eval_stages else a.eval_stages) or a.stages[:6]
    torch.set_num_threads(a.threads)

    run = RunLog(a.name, {k: v for k, v in vars(a).items() if k != "resume"})
    base = baseline_for(sorted(set(a.eval_stages)), a.car)
    run.meta["baseline"] = base
    run.save()
    run.log(f"start {'(resume) ' if a.resume else ''}{a.name}: stages {','.join(a.stages)}  envs {a.envs} x workers {a.workers}  bot {base}")

    venv = RallyVecEnv(a.envs, a.workers, a.stages, a.car, seed=zlib.crc32(a.name.encode()) % 9999, random_start=a.random_start)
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
        cb = Watch(run, a, norm, base)
        try:
            model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=not a.resume)
            cb.evaluate(int(model.num_timesteps))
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
