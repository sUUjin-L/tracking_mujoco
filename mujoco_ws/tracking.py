import mujoco
import mujoco.viewer
import cv2
import numpy as np
import time

# -----------------------------
# 1. MuJoCo 로봇 모델 로드
# -----------------------------
xml_string = """
<mujoco>
  <compiler angle="degree"/>
  <option timestep="0.0333"/>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.8 0.9 0.8 1"/>

    <!-- 1자유도 회전 로봇 -->
    <body name="robot_base" pos="0 0 0.1">
      <joint name="joint1" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.05 0.2" rgba="1 0 0 1"/>
    </body>

    <!-- 카메라 -->
    <camera name="eye_in_hand" pos="0.5 0 0.5" xyaxes="0 1 0 -1 0 1"/>
  </worldbody>

  <actuator>
    <motor joint="joint1" name="motor1" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)

# -----------------------------
# 2. 카메라 렌더러 설정
# -----------------------------
camera_width, camera_height = 480, 480
renderer = mujoco.Renderer(model, camera_height, camera_width)

# -----------------------------
# 3. 데이터 저장소 준비
# -----------------------------
dataset = {
    "images": [],
    "actions": [],
    "target_positions": [],
    "errors": []
}

# -----------------------------
# 4. 추적 제어 파라미터
# -----------------------------
fps = 30
timestep = 1.0 / fps
model.opt.timestep = timestep

# 비례제어 gain
Kp = 0.0025

# 제어값 saturation
max_ctrl = 0.8

# 목표점 이동 파라미터
target_amplitude = 0.35   # 화면 폭 대비 좌우 이동 범위
target_speed = 1.0        # 목표 이동 속도

# -----------------------------
# 5. 유틸 함수
# -----------------------------
def generate_virtual_target(t, width, height):
    """
    시간 t에 따라 좌우로 움직이는 가상 목표점 생성
    """
    x_norm = 0.5 + target_amplitude * np.sin(target_speed * t)
    y_norm = 0.5
    target_x = int(x_norm * width)
    target_y = int(y_norm * height)
    return target_x, target_y

def compute_tracking_action(target_x, width):
    """
    화면 중심과 목표점의 x축 오차를 기반으로 단순 P 제어
    """
    center_x = width / 2
    error_x = target_x - center_x

    # 목표가 오른쪽이면 error_x > 0
    # 부호는 카메라/관절 방향 정의에 따라 바뀔 수 있음
    ctrl = -Kp * error_x

    # 제어값 제한
    ctrl = np.clip(ctrl, -max_ctrl, max_ctrl)

    return [ctrl], error_x

# -----------------------------
# 6. 시뮬레이션 및 데이터 수집 루프
# -----------------------------
print("가상 목표 추적 시뮬레이션 시작")
print("ESC를 누르면 종료")

with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    steps = 0
    max_steps = 300  # 10초 테스트

    while viewer.is_running() and steps < max_steps:
        step_start = time.time()
        t = time.time() - start_time

        # [A] 가상 목표 생성
        target_x, target_y = generate_virtual_target(t, camera_width, camera_height)

        # [B] 목표 추적 제어값 계산
        action, error_x = compute_tracking_action(target_x, camera_width)

        # [C] 로봇에 제어값 적용
        data.ctrl[:] = action

        # [D] 물리 엔진 1스텝 전진
        mujoco.mj_step(model, data)
        viewer.sync()

        # [E] 카메라 이미지 캡처
        renderer.update_scene(data, camera="eye_in_hand")
        pixels = renderer.render()
        frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)

        # [F] 시각화용 정보 표시
        center_x = camera_width // 2
        center_y = camera_height // 2

        # 화면 중심선
        cv2.line(frame_bgr, (center_x, 0), (center_x, camera_height), (255, 255, 255), 1)

        # 목표점 표시
        cv2.circle(frame_bgr, (target_x, target_y), 10, (0, 0, 255), -1)
        cv2.putText(frame_bgr, "Target", (target_x + 12, target_y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # 상태 텍스트 표시
        cv2.putText(frame_bgr, f"error_x: {error_x:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame_bgr, f"ctrl: {action[0]:.3f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(frame_bgr, f"joint1 qpos: {data.qpos[0]:.3f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # [G] 데이터 저장
        dataset["images"].append(frame_bgr.copy())
        dataset["actions"].append(action)
        dataset["target_positions"].append([target_x, target_y])
        dataset["errors"].append([error_x])

        # [H] OpenCV 창 표시
        cv2.imshow("Virtual Target Tracking", frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

        steps += 1

        # [I] 실시간 속도 맞춤
        elapsed = time.time() - step_start
        remain = timestep - elapsed
        if remain > 0:
            time.sleep(remain)

cv2.destroyAllWindows()

# -----------------------------
# 7. 데이터 저장
# -----------------------------
np.savez(
    "tracking_data_virtual_target.npz",
    images=np.array(dataset["images"]),
    actions=np.array(dataset["actions"]),
    target_positions=np.array(dataset["target_positions"]),
    errors=np.array(dataset["errors"])
)

print(f"저장 완료: 총 {len(dataset['images'])} 프레임")
print("파일명: tracking_data_virtual_target.npz")