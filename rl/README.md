# Sheath Rally 강화학습

게임의 물리를 그대로 써서 PPO로 운전을 학습합니다. `game.js`가 `../index.html`의 스크립트를 Node로 불러오므로 물리 코드는 한 벌뿐입니다. 학습 AI가 보는 관측(`rlObserve`)과 정책 실행(`rlForward`)도 `index.html` 안에 있어서, 게임의 'vs AI'가 학습 때와 똑같이 운전합니다.

## 무엇을 보고, 무엇을 하나

- 관측 50개: 차 기준 속도(앞·옆), 회전 속도, 도로 방향과의 각도, 도로 안 가로 위치, 미끄러짐, 공중 여부, 부스터 수·게이지, 타이어 마모, 노면 위 여부, 현재 조향, 앞쪽 도로 12개 지점의 위치(차 기준)와 도로 폭
- 행동 4개: 조향, 가속(+)/브레이크(−), 핸드브레이크, 부스터. 초당 30번 결정(물리 4스텝마다)
- 보상: 도로를 따라 나아간 거리, 시간 비용, 충돌·도로 이탈 비용, 완주 보너스. 4초 동안 앞으로 못 가면 끝
- 학습용 판의 절반은 무작위 지점에서 30초만 달려, 긴 코스의 뒷부분도 일찍 연습합니다

평가는 출발선부터 한 판을 결정적으로 달리고, 규칙 봇(`botDrive`, 실력 1.1)의 기록과 비교합니다. 배수가 1보다 작으면 규칙 봇보다 빠릅니다.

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
.venv/bin/python train.py --name all-a --resume --steps 60000000     # 이어서
touch runs/all-a/STOP                                                # 모델 저장 후 멈춤
```

- `--workers`: 게임 프로세스 수. 하나가 코어 하나를 씁니다 (코어당 초당 약 4~6천 결정). 코어 수 − 1 정도가 알맞습니다
- `--envs`: 동시에 달리는 차 수. 프로세스당 8~16대
- GPU는 거의 도움이 되지 않습니다. 정책망이 작고 시간 대부분이 물리 계산입니다. 클라우드는 **CPU 코어가 많은 인스턴스**를 고르세요
- 스테이지 하나는 보통 100만~300만 스텝에서 규칙 봇을 넘습니다. 2코어에서 300만 스텝은 약 15분입니다. 21개 전체(`all`)를 한 정책으로 배우려면 수천만 스텝이 필요합니다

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
| `worker.js` | 여러 환경을 stdin/stdout JSON으로 제공, 평가·규칙 봇 주행·도로 윤곽 |
| `rally_env.py` | Stable-Baselines3 VecEnv (worker 프로세스 여러 개) |
| `train.py` | PPO 학습, 평가, 정책 내보내기 |
| `runlog.py` | 실행 기록 파일 |
| `setup.sh`, `sync_runs.sh` | 설치, 다른 컴퓨터 실행 가져오기 |
