import numpy as np
import mujoco

def execute_picking(model, data, target_pos):
    """
    target_pos: 비전 카메라가 파악한 물체의 [x, y, z] 좌표
    """
    # 1. 엔드 이펙터(그리퍼)의 현재 위치 파악 (site 이름이 'attachment_site'라고 가정)
    ee_id = model.site('attachment_site').id
    ee_pos = data.site_xpos[ee_id]

    # 2. 물체와 손 사이의 거리(오차) 계산
    error = target_pos - ee_pos
    
    # 3. 단순 P-제어: 오차에 비례해서 모터에 속도/위치 명령 전달
    # 실제로는 여기서 Inverse Kinematics(IK) 라이브러리를 써서 각 관절각을 계산해야 함
    kp = 2.0
    control_signal = error * kp
    
    # 예시: 상위 3개 조인트에 이동 명령 (실제 로봇 구조에 맞게 수정 필요)
    data.ctrl[:3] = data.qpos[:3] + control_signal[:3]
    
    # 4. 일정 거리 안으로 들어오면 집기(Grip) 명령
    dist = np.linalg.norm(error)
    if dist < 0.05:
        data.ctrl[-1] = 1.0 # 마지막 모터가 그리퍼라고 가정
        print("[PICKING] 물체를 잡았습니다.")