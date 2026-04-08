import numpy as np

def execute_avoidance(model, data, hand_pos):
    """
    hand_pos: 비전 카메라가 파악한 아기 손의 [x, y, z] 좌표
    """
    ee_id = model.site('attachment_site').id
    ee_pos = data.site_xpos[ee_id]

    # 1. 아기 손과 로봇 사이의 거리 계산
    diff = ee_pos - hand_pos
    dist = np.linalg.norm(diff)
    
    # 2. 회피 설정 값
    safe_distance = 0.2  # 20cm 이내로 들어오면 회피 시작
    repulsive_gain = 0.5 # 밀어내는 힘의 세기

    if dist < safe_distance:
        # 3. 인공 전위계(APF) 원리: 거리가 가까울수록 강하게 반대 방향으로 이동
        # 힘 = (1/거리 - 1/안전거리) * (방향벡터 / 거리^2)
        repulsion_vector = (1.0/dist - 1.0/safe_distance) * (diff / dist**2)
        
        # 4. 현재 위치에서 회피 벡터만큼 더해서 모터 제어
        data.ctrl[:3] = data.qpos[:3] + (repulsion_vector * repulsive_gain)
        print(f"[AVOIDANCE] 위험! 아기 손 감지. 거리: {dist:.2f}m")
    else:
        # 안전 거리 밖이면 현재 위치 유지 (또는 원래 하려던 동작 수행)
        pass