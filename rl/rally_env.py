"""Stable-Baselines3 VecEnv over Node worker processes (worker.js). Each worker holds several cars;
one worker per CPU core you give it is about right (the physics is the slow part, not the network)."""
from __future__ import annotations

import base64

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

HERE = Path(__file__).resolve().parent
NODE = os.environ.get("NODE", "node")


class Worker:
    def __init__(self):
        self.p = subprocess.Popen([NODE, str(HERE / "worker.js")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, bufsize=1)

    def send(self, msg: dict) -> None:
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def recv(self) -> dict:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("rally worker stopped: " + self.p.stderr.read()[-2000:])
        d = json.loads(line)
        if "error" in d:
            raise RuntimeError("rally worker: " + d["error"])
        return d

    def call(self, msg: dict) -> dict:
        self.send(msg)
        return self.recv()

    def close(self) -> None:
        try:
            self.p.kill()
        except Exception:
            pass


class RallyVecEnv(VecEnv):
    def __init__(self, n_envs: int = 8, workers: int = 1, stages=("fi1",), car: str = "kestrel", seed: int = 1, random_start: float = 0.5,
                 race: dict | None = None):
        """race = {"cars": 8, "learners": 4, "bot_share": 0.3}: n_envs learner seats, `learners` per race of `cars`"""
        workers = max(1, min(workers, n_envs))
        if race:
            nr = max(1, n_envs // race["learners"])                 # races in all
            workers = min(workers, nr)
            per = [nr // workers + (1 if i < nr % workers else 0) for i in range(workers)]
            self.split = [p * race["learners"] for p in per]
            n_envs = sum(self.split)
        else:
            self.split = [n_envs // workers + (1 if i < n_envs % workers else 0) for i in range(workers)]
        self.ws = [Worker() for _ in range(workers)]
        # every worker builds its stage maps at init (a few seconds): ask them all first, then collect, so they build at once
        for i, (w, n) in enumerate(zip(self.ws, self.split)):
            if race:
                w.send({"cmd": "init", "mode": "race", "races": n // race["learners"], "learners": race["learners"], "cars": race["cars"],
                        "botShare": race.get("bot_share", 0.3), "car": car, "stages": list(stages), "seed": seed * 100 + i, "randomStart": random_start})
            else:
                w.send({"cmd": "init", "n": n, "car": car, "stages": list(stages), "seed": seed * 100 + i, "randomStart": random_start})
        first = [w.recv() for w in self.ws][0]
        obs_n, act_n = first["obs_n"], first.get("act_n", 4)       # circuits: 80 inputs, 6 outputs (box, tyre)
        obs_space = spaces.Box(-np.inf, np.inf, (obs_n,), np.float32)
        act_space = spaces.Box(-1.0, 1.0, (act_n,), np.float32)
        super().__init__(n_envs, obs_space, act_space)
        self._actions = None
        self._ret = np.zeros(n_envs); self._len = np.zeros(n_envs, dtype=int)

    def reset(self):
        for w in self.ws:
            w.send({"cmd": "reset"})
        return np.array([o for w in self.ws for o in w.recv()["obs"]], dtype=np.float32)

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        k, an = 0, self._actions.shape[1]
        for w, n in zip(self.ws, self.split):
            # binary both ways (see worker.js): JSON parsing of every observation kept this process on one core
            w.send({"cmd": "step", "an": an, "act": base64.b64encode(np.ascontiguousarray(self._actions[k:k + n], dtype=np.float32).tobytes()).decode()})
            k += n
        obs, rew, done, infos = [], [], [], []
        for w in self.ws:
            d = w.recv()
            obs.append(np.frombuffer(base64.b64decode(d["ob"]), dtype=np.float32).reshape(-1, self.observation_space.shape[0]))
            rew += d["rew"]; done += d["done"]
            for inf in d["info"]:
                if inf is None:
                    infos.append({})
                else:
                    inf = dict(inf)
                    inf["terminal_observation"] = np.asarray(inf.pop("final_obs"), dtype=np.float32)
                    # a short stretch from a random point ends by the clock, not by failing: tell PPO to bootstrap it
                    inf["TimeLimit.truncated"] = inf.get("why") in ("segment", "timeout")
                    inf["rally"] = True
                    infos.append(inf)
        self._ret += rew; self._len += 1
        for i, d in enumerate(done):
            if d:
                infos[i]["episode"] = {"r": float(self._ret[i]), "l": int(self._len[i])}
                self._ret[i] = 0; self._len[i] = 0
        return np.concatenate(obs), np.array(rew, dtype=np.float32), np.array(done, dtype=bool), infos

    def set_pool(self, pool: list) -> None:
        """rival policies for the race seats (newest last)"""
        for w in self.ws:
            w.send({"cmd": "pool", "pool": pool})
        for w in self.ws:
            w.recv()

    def close(self):
        for w in self.ws:
            w.close()

    # SB3 plumbing we do not need
    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs
