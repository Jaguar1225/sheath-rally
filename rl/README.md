# Sheath Rally 강화학습

게임의 물리를 그대로 써서 PPO로 운전을 학습합니다. `game.js`가 `../index.html`의 스크립트를 Node로 불러오므로 물리 코드는 한 벌뿐입니다. 학습 AI가 보는 관측(`rlObserve`)과 정책 실행(`rlForward`)도 `index.html` 안에 있어서, 게임의 'vs AI'가 학습 때와 똑같이 운전합니다.

## 무엇을 보고, 무엇을 하나

- 관측 50개: 차 기준 속도(앞·옆), 회전 속도, 도로 방향과의 각도, 도로 안 가로 위치, 미끄러짐, 공중 여부, 부스터 수·게이지, 타이어 마모, 노면 위 여부, 현재 조향, 앞쪽 도로 12개 지점의 위치(차 기준)와 도로 폭
- 행동 4개: 조향, 가속(+)/브레이크(−), 핸드브레이크, 부스터. 초당 30번 결정(물리 4스텝마다)
- 보상: 도로를 따라 나아간 거리, 시간 비용, 충돌·도로 이탈 비용, 완주 보너스. 4초 동안 앞으로 못 가면 끝
- 학습용 판의 절반은 무작위 지점에서 30초만 달려, 긴 코스의 뒷부분도 일찍 연습합니다

평가는 출발선부터 한 판을 결정적으로 달리고, 규칙 봇(`botDrive`, 실력 1.1)의 기록과 비교합니다. 배수가 1보다 작으면 규칙 봇보다 빠릅니다.

## 8대 경주 (리그 자가 대전)

`--race`를 주면 한 스테이지에 8대가 동시에 달립니다. 그중 `--learners`대는 지금 학습하는 정책이 몰고, 나머지 자리는 상대입니다.
상대는 이 실행의 지난 버전들(평가 때마다 리그에 들어가고, 최근 버전일수록 자주 나옴)과 실력이 무작위인 규칙 봇(`--bot-share`)입니다.

- 관측이 17개 늘어납니다: 도로를 따라 가장 가까운 상대 3대의 상대 위치·상대 속도·진행 차이, 지금 등수, 출전 대수
- 차끼리 서로 밀칩니다 (게임의 온라인·vs AI와 같은 충돌)
- 보상이 늘어납니다: 등수를 올리면 +0.25, 내주면 −0.25, 완주하면 5 + (8 − 등수) × 0.6
- 평가 때 지금 버전 1대와 리그·규칙 봇 7대가 출발선부터 한 경주를 달리고, 8대의 주행선이 모두 남아 커뮤니티에서 다시 볼 수 있습니다

혼자 달리기로 먼저 배운 실행에서 시작하면 빨리 자랍니다. 늘어난 입력 17개는 가중치 0으로 시작하므로, 처음에는 혼자 달리기 실행과 똑같이 운전하다가 상대를 보는 법을 배웁니다.

```bash
.venv/bin/python train.py --name race-fi1 --stages fi1 --race --cars 8 --learners 4 --envs 16 --init-from fi1-a --seed-pool fi1-a --lr 0.0002
```

게임의 **vs AI**는 그 스테이지를 배운 경주 실행이 있으면 8대 경주가 됩니다: 나와 학습 AI 7대(최고 버전과 리그의 지난 버전들)가 섞인 자리에서 출발합니다.

## 설치 (리눅스, 연구실 PC·커뮤니티 서버·클라우드 VM 모두 같음)

필요한 것: Node 18+, Python 3.10+

```bash
cd sheath-rally/rl
bash setup.sh          # .venv 생성, CPU용 torch 설치, 자체 시험
```

## 학습

```bash
.venv/bin/python train.py --name fi1-a --stages fi1 --steps 3000000 --envs 16 --workers 2
.venv/bin/python train.py --name all-a --stages all --steps 30000000 --envs 64 --workers 15 --eval-stages fi1,ke1,ma1,jp3
.venv/bin/python train.py --name all-a --resume --steps 60000000     # 이어서 (전체 6천만 걸음이 될 때까지)
touch runs/all-a/STOP                                                # 모델 저장 후 멈춤
```

- `--stages`: 쉼표 목록, `all`(랠리 21개), `circuits`(서킷 5개), `everything`(둘 다). 서킷은 피트 레인을 학습하지 않습니다 (인공지능은 피트에 들어가지 않음)
- `--workers`: 게임 프로세스 수. 하나가 코어 하나를 씁니다 (코어당 초당 약 4~6천 결정). 코어 수 − 1 정도가 알맞습니다
- `--envs`: 동시에 달리는 차 수. 프로세스당 8~16대
- GPU는 거의 도움이 되지 않습니다. 정책망이 작고 시간 대부분이 물리 계산입니다. 클라우드는 **CPU 코어가 많은 인스턴스**를 고르세요
- 스테이지 하나는 보통 100만~300만 스텝에서 규칙 봇을 넘습니다. 2코어에서 300만 스텝은 약 15분입니다. 21개 전체(`all`)를 한 정책으로 배우려면 수천만 스텝이 필요합니다

## 한 번에: 혼자 달리기 → 8대 경주 → 서버 끄기

```bash
tmux                                    # 접속이 끊겨도 계속 돌도록
bash pipeline.sh                        # 두 학습을 차례로, 서버는 켜 둠
bash pipeline.sh --shutdown             # 끝나면 5분 뒤 서버를 끔 (취소: sudo shutdown -c)
tail -f pipeline.log                    # 진행 상황 (다른 tmux 창에서)
```

- 혼자 달리기가 잘 끝났을 때만(상태가 done 또는 stopped) 8대 경주로 넘어갑니다. 실패해도 `--shutdown`이면 서버는 끕니다 (요금이 계속 나가지 않게)
- `--shutdown`은 비밀번호 없이 `sudo`가 되어야 합니다. 시작 전에 확인하고, 안 되면 아무것도 시작하지 않습니다
- 설정은 환경 변수로 바꿉니다: `SOLO_STEPS=80000000 RACE_STEPS=50000000 WORKERS=56 bash pipeline.sh --shutdown`. 기본은 각 5천만 걸음, 게임 프로세스 = 코어 수 − 4, 차 = 프로세스 × 8
- 끝나면 `rally-runs-날짜.tgz` 하나에 커뮤니티 화면과 게임에 필요한 것(체크포인트 제외)을 묶어 둡니다. 커뮤니티 서버의 `sheath-rally/rl`에서 `tar xzf 그파일`로 풀면 됩니다
- 중간에 멈췄다면 같은 명령을 다시 실행하면 이어서 합니다 (`--steps`는 이어 갈 때도 전체 목표 걸음 수)

## 클라우드에서 돌리고 커뮤니티에서 보기

커뮤니티 서버는 연구실 내부망 안에 있어 클라우드가 결과를 보낼 수 없습니다. 대신 커뮤니티 쪽에서 가져옵니다.

1. VM에서: 저장소를 받고 `bash setup.sh`, 그다음 `nohup .venv/bin/python train.py ... > all-a.out 2>&1 &` (또는 tmux)
2. 커뮤니티 서버(또는 `rally_rl_dir`이 가리키는 곳)에서:
   ```bash
   bash sync_runs.sh user@VM주소:/home/user/sheath-rally/rl 10     # 10분마다 가져오기
   ```
   학습 곡선, 다시 보기, 정책(`best.json`)만 가져오고 체크포인트(`*.zip`, `*.pkl`)는 VM에 둡니다 (`--all`이면 모두)
3. 커뮤니티 강화학습 화면 → Sheath Rally 탭에 그 실행이 '다른 컴퓨터에서 학습 중'으로 보입니다. 멈추기·이어가기는 VM에서 합니다

## 기록 파일 (`runs/<이름>/`)

`run.json` 설정·상태 · `metrics.jsonl` 학습 곡선 · `evals.jsonl` 평가 · `traces/` 평가 주행선 · `tracks/` 도로 윤곽 · `policy.json` 최신 정책 · `best.json` 최고 정책 · `model.zip`, `vecnorm.pkl` 체크포인트 · `train.log`

## 파일

| 파일 | 하는 일 |
|---|---|
| `game.js` | `../index.html`을 Node로 불러오기 (화면 없이) |
| `env.js` | 차 한 대 = 학습 환경 (보상, 끝나는 조건) |
| `race_env.js` | 8대 경주 환경 (리그 상대, 등수 보상) |
| `worker.js` | 여러 환경을 stdin/stdout JSON으로 제공, 평가·규칙 봇 주행·도로 윤곽 |
| `rally_env.py` | Stable-Baselines3 VecEnv (worker 프로세스 여러 개) |
| `train.py` | PPO 학습, 평가, 정책 내보내기 |
| `runlog.py` | 실행 기록 파일 |
| `setup.sh`, `sync_runs.sh` | 설치, 다른 컴퓨터 실행 가져오기 |
| `pipeline.sh` | 혼자 달리기 → 8대 경주 → (선택) 서버 끄기 |
