#!/usr/bin/env bash
# Solo training on every stage, then 8-car league racing started from it, then (optionally) power the machine off.
#
#   bash pipeline.sh                      # train both, leave the machine on
#   bash pipeline.sh --shutdown           # ... then shut the machine down (needs sudo without a password, checked first)
#
# Settings below can be overridden from the environment, e.g.  SOLO_STEPS=80000000 WORKERS=40 bash pipeline.sh --shutdown
# Run it inside tmux (or with nohup) so it survives the ssh session. Progress: tail -f pipeline.log
# The race stage starts only if the solo stage ended well (status done or stopped). The shutdown happens either way
# (so a failure does not leave a paid machine running), 5 minutes after the end; cancel with:  sudo shutdown -c
set -uo pipefail
cd "$(dirname "$0")"

SOLO=${SOLO:-all-a}
RACE=${RACE:-race-all}
SOLO_STEPS=${SOLO_STEPS:-50000000}
RACE_STEPS=${RACE_STEPS:-50000000}
WORKERS=${WORKERS:-$(( $(nproc) - 4 ))}
ENVS=${ENVS:-$(( WORKERS * 8 ))}
EVAL=${EVAL:-fi1,it2,ke3,se2,wa1,jp3}
PY=${PY:-python}
COMMON="--stages all --workers $WORKERS --envs $ENVS --n-steps 128 --batch 8192 --epochs 5 --threads 4 --eval-every 2000000 --eval-stages $EVAL"
SHUTDOWN=0
[ "${1:-}" = "--shutdown" ] && SHUTDOWN=1

log() { echo "$(date '+%F %T') $*" | tee -a pipeline.log; }
status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "runs/$1/run.json" 2>/dev/null || echo missing; }

if [ "$SHUTDOWN" = 1 ] && ! sudo -n true 2>/dev/null; then
  echo "--shutdown needs sudo without a password prompt (sudo -n true failed). Nothing started."
  echo "Either allow it (sudo visudo:  $(whoami) ALL=(ALL) NOPASSWD: /sbin/shutdown) or run without --shutdown."
  exit 1
fi
# race seats are a multiple of 4 learners per race and per worker
ENVS=$(( (ENVS / (WORKERS * 4)) * WORKERS * 4 )); [ "$ENVS" -ge $(( WORKERS * 4 )) ] || ENVS=$(( WORKERS * 4 ))
log "pipeline: solo $SOLO ($SOLO_STEPS) -> race $RACE ($RACE_STEPS), workers $WORKERS, cars $ENVS, shutdown $SHUTDOWN"

# 1. solo (resumes if the run already exists, e.g. after a restart of this script)
if [ -f "runs/$SOLO/run.json" ]; then SOLO_ARGS="--name $SOLO --resume --steps $SOLO_STEPS --workers $WORKERS --envs $ENVS --threads 4"; else SOLO_ARGS="--name $SOLO --steps $SOLO_STEPS $COMMON"; fi
log "solo: $PY train.py $SOLO_ARGS"
$PY train.py $SOLO_ARGS >> "runs-$SOLO.out" 2>&1
S=$(status "$SOLO"); log "solo ended: $S"; tail -2 "runs/$SOLO/train.log" 2>/dev/null | tee -a pipeline.log

# 2. race, from the solo weights, with the solo best in the league from the start
if [ "$S" = done ] || [ "$S" = stopped ]; then
  if [ -f "runs/$RACE/run.json" ]; then RACE_ARGS="--name $RACE --resume --steps $RACE_STEPS --workers $WORKERS --envs $ENVS --threads 4"
  else RACE_ARGS="--name $RACE --race --learners 4 --init-from $SOLO --seed-pool $SOLO --lr 0.0002 --steps $RACE_STEPS $COMMON"; fi
  log "race: $PY train.py $RACE_ARGS"
  $PY train.py $RACE_ARGS >> "runs-$RACE.out" 2>&1
  R=$(status "$RACE"); log "race ended: $R"; tail -2 "runs/$RACE/train.log" 2>/dev/null | tee -a pipeline.log
else
  log "race skipped: solo did not finish well (see runs-$SOLO.out)"
fi

# 3. pack what the community screen and the game need (no checkpoints): copy this one file to the community server
PACK="rally-runs-$(date +%Y%m%d-%H%M).tgz"
tar czf "$PACK" --exclude='*.zip' --exclude='*.pkl' --exclude='stdout.log' baseline.json $( [ -d "runs/$SOLO" ] && echo "runs/$SOLO" ) $( [ -d "runs/$RACE" ] && echo "runs/$RACE" ) \
  && log "packed: $PACK ($(du -h "$PACK" | cut -f1)) -> on the community server: tar xzf $PACK -C <sheath-rally/rl>"

# 4. power off
if [ "$SHUTDOWN" = 1 ]; then
  log "shutting down in 5 minutes (cancel: sudo shutdown -c)"
  sync
  sudo -n shutdown -h +5
fi
log "pipeline finished"
