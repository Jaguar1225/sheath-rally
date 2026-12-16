"""Files of one training run, rl/runs/<name>/ — the community's reinforcement-learning screen reads only these:

    run.json      settings, status (running|done|stopped|failed), pid, host, started/updated, best result
    metrics.jsonl one line per rollout: steps, seconds, fps, reward, finish rate, progress, episode stats
    evals.jsonl   one line per evaluation: steps, per stage {t, hits, prog, bot}, mean ratio to the bot
    traces/<steps>-<stage>.json   the evaluated line (x2, y2, a*100 ten times a second) for replays
    policy.json   the latest exported policy (the game's AI driver loads this), best.json the best so far
    train.log     text log;  STOP  create this file to stop cleanly (model is saved first)

Runs made on another machine are the same files: copy the folder into rl/runs (sync_runs.sh) and they show up.
"""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

RUNS = Path(os.environ.get("RALLY_RUNS", Path(__file__).resolve().parent / "runs"))


class RunLog:
    def __init__(self, name: str, config: dict):
        self.dir = RUNS / name
        (self.dir / "traces").mkdir(parents=True, exist_ok=True)
        self.meta = {"name": name, "game": "sheath-rally", "config": config, "status": "running", "pid": os.getpid(),
                     "host": socket.gethostname(), "started": stamp(), "updated": stamp(), "steps": 0, "best": None}
        old = self.dir / "run.json"
        if old.is_file():                       # resumed: keep when it began and the best so far
            prev = json.loads(old.read_text(encoding="utf-8"))
            self.meta.update(started=prev.get("started", self.meta["started"]), best=prev.get("best"))
        self.save()

    def save(self) -> None:
        self.meta["updated"] = stamp()
        tmp = self.dir / "run.json.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.dir / "run.json")

    def line(self, file: str, rec: dict) -> None:
        with open(self.dir / file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log(self, msg: str) -> None:
        with open(self.dir / "train.log", "a", encoding="utf-8") as f:
            f.write(f"{stamp()} {msg}\n")
        print(msg, flush=True)

    def stop_requested(self) -> bool:
        return (self.dir / "STOP").exists()

    def finish(self, status: str) -> None:
        self.meta["status"] = status
        self.meta["pid"] = None
        self.save()
        try:
            (self.dir / "STOP").unlink()
        except FileNotFoundError:
            pass


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
