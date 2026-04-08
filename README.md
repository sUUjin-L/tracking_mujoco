# 🛒 유모차 탈부착형 육아 보조 로봇 시뮬레이션 (Senior Design Project)

본 프로젝트는 유모차에 탈부착하여 아기를 돌보는 부모를 보조하는 로봇 팔 시스템의 시뮬레이션 환경입니다. MuJoCo 물리 엔진을 기반으로 하며, LLM(Large Language Model)의 음성/텍스트 명령에 따라 로봇이 지능적으로 행동 모드를 전환하고 안전 기능을 수행하는 것을 목표로 합니다.

## 🚀 주요 기능

### 1. LLM 기반 상태 제어 (FSM)
- 사용자의 자연어 명령을 해석하여 로봇의 행동 모드를 실시간으로 전환합니다.
- **IDLE**: 연결 대기 및 안전 정지 상태 (모터 떨림 방지 로직 적용).
- **PICK_ITEM**: 바닥에 떨어진 장난감이나 물건을 감지하여 수거 위치로 이동.
- **HOLD_PHONE**: 스마트폰을 파지하여 아기에게 보여주는 모드.

### 2. 지능형 충돌 회피 (Avoidance System)
- **인공 전위계(APF, Artificial Potential Field)** 알고리즘 적용.
- 비전 센서(가상 데이터)를 통해 아기의 손이나 장애물이 로봇 팔의 안전 거리(30cm) 이내로 접근할 경우, 물리적 충돌을 방지하기 위해 즉각적으로 반대 방향으로 회피 기동을 수행합니다.

### 3. 안정화 로직
- 시스템 연결 전 또는 타임아웃 발생 시, 물리 엔진 내에서 로봇의 제어 입력을 차단하거나 초기 자세를 유지하게 하여 시뮬레이션 상의 불안정한 진동(Jittering)을 제거했습니다.

## 🛠 기술 스택
- **Physics Engine**: MuJoCo
- **Language**: Python 3.x
- **Libraries**: `mujoco`, `numpy`, `mujoco-python-viewer`
- **Algorithm**: Artificial Potential Field (APF) for Obstacle Avoidance

## 📂 프로젝트 구조
- `run_sim.py`: 메인 시뮬레이션 루프 및 LLM 인터페이스 연동.
- `avoidance.py`: 아기 손 및 장애물 회피 알고리즘 구현.
- `picking.py`: 물건 인식 및 추적/줍기 로직.
- `scene.xml`: 로봇 모델(MJCF) 및 환경 정의 파일.

## ⚙️ 실행 방법
1. 필요한 라이브러리 설치:
   ```bash
   pip install mujoco numpy mujoco-python-viewer
