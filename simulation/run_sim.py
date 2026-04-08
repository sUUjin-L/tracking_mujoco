import mujoco
import mujoco.viewer
import os
import time
import numpy as np  # 벡터 계산(거리, 방향)을 위해 추가

# -----------------------------
# 1. 시스템 설정 및 상태 변수
# -----------------------------
CONNECTION_TIMEOUT = 10.0  
system_start_time = time.time()

camera_connected = False
llm_connected = False
connection_failed = False  

# 로봇의 현재 행동 모드 ("IDLE", "PICK_ITEM", "HOLD_PHONE")
current_mode = "IDLE" 

# -----------------------------
# [추가] LLM 명령어 처리 파트
# -----------------------------
def process_llm_command(command):
    """
    LLM의 텍스트 명령을 받아 현재 모드(current_mode)를 변경합니다.
    """
    global current_mode, camera_connected, llm_connected
    
    # 임시: 명령이 들어오면 연결된 것으로 간주
    llm_connected = True 
    camera_connected = True 
    
    if "줍기 시작" in command or "주워" in command:
        current_mode = "PICK_ITEM"
        print("[LLM 명령] 물건 줍기 모드(PICK_ITEM)로 전환합니다.")
    elif "회피 켜" in command or "유튜브" in command or "폰" in command:
        current_mode = "HOLD_PHONE"
        print("[LLM 명령] 폰 보여주기 및 회피 모드(HOLD_PHONE)로 전환합니다.")
    elif "멈춰" in command or "중지" in command:
        current_mode = "IDLE"
        print("[LLM 명령] 대기 모드(IDLE)로 전환합니다.")

# -----------------------------
# 2. 외부 기능 모듈 (채워넣은 로직)
# -----------------------------
def execute_picking(model, data, target_pos):
    """바닥에 떨어진 물건 줍기 로직 (P-제어 기반 이동)"""
    # 엔드 이펙터(손)의 현재 위치 찾기 
    # (XML에 'attachment_site'라는 site가 있다고 가정. 없으면 몸체 끝부분 좌표 사용)
    try:
        ee_id = model.site('attachment_site').id
        ee_pos = data.site_xpos[ee_id]
    except KeyError:
        ee_pos = data.xpos[-1] # site가 없으면 임시로 로봇의 마지막 파츠 위치 사용

    # 목표(장난감)와의 거리와 방향 계산
    error = target_pos - ee_pos
    dist = np.linalg.norm(error)
    
    # 목표를 향해 이동 (비례 제어)
    kp = 2.0
    control_signal = error * kp
    
    # 제어 가능한 모터(관절) 개수만큼만 신호 전달
    nu = min(3, model.nu) 
    data.ctrl[:nu] = data.qpos[:nu] + control_signal[:nu]
    
    # 목표에 거의 다다르면 줍기 성공 메시지
    if dist < 0.05:
        print("[PICKING] 목표물에 도달했습니다! (그리퍼 작동)")

def execute_avoidance(model, data, hand_pos):
    """휴대폰 보여주기 & 아기 손 회피 로직 (인공 전위계 APF 기반)"""
    try:
        ee_id = model.site('attachment_site').id
        ee_pos = data.site_xpos[ee_id]
    except KeyError:
        ee_pos = data.xpos[-1]

    # 아기 손과 로봇 손 사이의 거리 계산
    diff = ee_pos - hand_pos
    dist = np.linalg.norm(diff)
    
    safe_distance = 0.3  # 30cm 이내로 아기 손이 들어오면 회피
    repulsive_gain = 0.5 # 회피 속도/강도

    if 0 < dist < safe_distance:
        # APF: 가까워질수록 기하급수적으로 강하게 반대 방향으로 밀어냄
        repulsion_vector = (1.0/dist - 1.0/safe_distance) * (diff / dist**2)
        
        nu = min(3, model.nu)
        data.ctrl[:nu] = data.qpos[:nu] + (repulsion_vector[:nu] * repulsive_gain)
        print(f"[AVOIDANCE] 위험! 아기 손 감지. (거리: {dist*100:.1f}cm) -> 회피 기동 중!")
    else:
        # 안전 거리 밖이면 원래 폰을 보여주던 위치 유지 (여기서는 가만히 있게 함)
        pass

# -----------------------------
# 3. 모델 로드 및 초기 설정
# -----------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
scene_path = os.path.join(current_dir, "scene.xml")

print(f"Loading MuJoCo scene from: {scene_path}")

try:
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    # -----------------------------
    # 4. 시뮬레이션 메인 루프
    # -----------------------------
    with mujoco.viewer.launch_passive(model, data) as viewer:
        print(f"시스템 시작. {CONNECTION_TIMEOUT}초 내에 LLM 및 카메라 연결을 대기합니다...")

        while viewer.is_running():
            step_start = time.time()
            elapsed_time = time.time() - system_start_time

            # (test) [가상 비전 데이터] (나중에 YOLO/MediaPipe 좌표로 대체)
            detected_toy_pos = np.array([0.3, 0.0, 0.0])  # 땅에 있는 장난감
            detected_hand_pos = np.array([0.4, 0.1, 0.3]) # 다가오는 아기 손

            # --- (테스트용) 3초 뒤에 LLM이 '회피' 명령을 내렸다고 가정 ---
            if 3.0 < elapsed_time < 3.05 and current_mode == "IDLE":
                process_llm_command("애기가 폰 치려고 해 회피 켜")
            # -----------------------------------------------------------

            # [A] 연결 타임아웃 체크
            if not (camera_connected and llm_connected) and not connection_failed:
                if elapsed_time > CONNECTION_TIMEOUT:
                    print(f"\n[경고] {CONNECTION_TIMEOUT}초 초과. 연결 실패.")
                    print("-> 아무런 제어 개입 없이 가만히 대기합니다.")
                    connection_failed = True
                    current_mode = "IDLE"
            
            # [B] 로봇 제어 (명령에 따라 함수 실행)
            if camera_connected and llm_connected:
                if current_mode == "PICK_ITEM":
                    execute_picking(model, data, detected_toy_pos)
                elif current_mode == "HOLD_PHONE":
                    execute_avoidance(model, data, detected_hand_pos)
            
            # [핵심] IDLE 상태이거나 연결 전일 때는 data.ctrl을 아예 건드리지 않음 (떨림 방지)

            mujoco.mj_step(model, data)
            viewer.sync()

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

except Exception as e:
    print(f"Error loading model: {e}")