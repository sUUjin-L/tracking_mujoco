import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer


# =====================================
# 1. MuJoCo pan-tilt 모델
# =====================================
xml_string = """
<mujoco>
  <compiler angle="degree"/>
  <option timestep="0.0333" gravity="0 0 0"/>

  <visual>
    <global offwidth="480" offheight="480"/>
  </visual>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>

    <!-- 기준 바닥 -->
    <geom type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1"/>

    <!-- pan 축 -->
    <body name="pan_base" pos="0 0 0.5">
      <joint name="yaw_joint" type="hinge" axis="0 0 1" range="-90 90"/>
      <geom type="cylinder" size="0.05 0.05" rgba="0.2 0.2 0.8 1"/>

      <!-- tilt 축 -->
      <body name="tilt_link" pos="0 0 0.05">
        <joint name="pitch_joint" type="hinge" axis="0 1 0" range="-45 45"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" rgba="0.8 0.2 0.2 1"/>

        <!-- 카메라 -->
        <camera name="eye_in_hand" pos="0.3 0 0" xyaxes="0 1 0 0 0 1"/>
      </body>
    </body>

    <!-- 시각적 참조용 물체 -->
    <body name="ref_box" pos="1.0 0 0.5">
      <geom type="box" size="0.05 0.05 0.05" rgba="0.2 0.8 0.2 1"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="yaw_motor" joint="yaw_joint" ctrlrange="-1 1"/>
    <motor name="pitch_motor" joint="pitch_joint" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)


# =====================================
# 2. 렌더러 / 파라미터
# =====================================
camera_width = 480
camera_height = 480
renderer = mujoco.Renderer(model, height=camera_height, width=camera_width)

fps = 30
dt = 1.0 / fps
model.opt.timestep = dt

# P 제어 gain
Kp_yaw = 0.002
Kp_pitch = 0.002

# 제어 제한
max_ctrl = 0.8

# 목표점 이동 파라미터
target_amp_x = 0.30
target_amp_y = 0.20
target_speed_x = 0.8
target_speed_y = 1.1


# =====================================
# 3. 데이터 저장
# =====================================
dataset = {
    "images": [],
    "actions": [],
    "target_positions": [],
    "errors": [],
    "qpos": [],
}


# =====================================
# 4. 목표 생성 / 검출 / 제어 함수
# =====================================
def generate_virtual_target(t, width, height):
    """
    화면 내부를 움직이는 가상 목표점 생성.
    나중에 이 부분을 얼굴 검출 결과로 교체하면 됨.
    """
    x_norm = 0.5 + target_amp_x * np.sin(target_speed_x * t)
    y_norm = 0.5 + target_amp_y * np.cos(target_speed_y * t)

    x = int(np.clip(x_norm * width, 0, width - 1))
    y = int(np.clip(y_norm * height, 0, height - 1))
    return x, y


def compute_tracking_action(target_x, target_y, width, height):
    """
    목표점과 화면 중심의 오차로 yaw/pitch 제어값 계산
    """
    cx = width / 2
    cy = height / 2

    error_x = target_x - cx
    error_y = target_y - cy

    # 부호는 실제 동작 보면서 필요 시 반대로 바꾸면 됨
    yaw_ctrl = Kp_yaw * error_x
    pitch_ctrl = -Kp_pitch * error_y

    yaw_ctrl = np.clip(yaw_ctrl, -max_ctrl, max_ctrl)
    pitch_ctrl = np.clip(pitch_ctrl, -max_ctrl, max_ctrl)

    return [yaw_ctrl, pitch_ctrl], error_x, error_y


def draw_overlay(frame, target_x, target_y, error_x, error_y, action, data):
    """
    OpenCV 시각화
    """
    h, w = frame.shape[:2]
    cx = w // 2
    cy = h // 2

    # 중심 십자선
    cv2.line(frame, (cx, 0), (cx, h), (255, 255, 255), 1)
    cv2.line(frame, (0, cy), (w, cy), (255, 255, 255), 1)

    # 목표점
    cv2.circle(frame, (target_x, target_y), 10, (0, 0, 255), -1)
    cv2.putText(frame, "Target", (target_x + 12, target_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 텍스트
    cv2.putText(frame, f"error_x: {error_x:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"error_y: {error_y:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"yaw_ctrl: {action[0]:.3f}", (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(frame, f"pitch_ctrl: {action[1]:.3f}", (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.putText(frame, f"yaw_qpos: {data.qpos[0]:.3f}", (10, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"pitch_qpos: {data.qpos[1]:.3f}", (10, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    return frame


# =====================================
# 5. 메인 루프
# =====================================
print("2축 pan-tilt 추적 시뮬레이션 시작")
print("ESC를 누르면 종료")

with mujoco.viewer.launch_passive(model, data) as viewer:
    start_time = time.time()
    step = 0
    max_steps = 600  # 약 20초

    while viewer.is_running() and step < max_steps:
        loop_start = time.time()
        t = time.time() - start_time

        # (1) 가상 목표 생성
        target_x, target_y = generate_virtual_target(t, camera_width, camera_height)

        # (2) 제어값 계산
        action, error_x, error_y = compute_tracking_action(
            target_x, target_y, camera_width, camera_height
        )

        # (3) 제어 적용
        data.ctrl[:] = action

        # (4) 물리 1스텝
        mujoco.mj_step(model, data)
        viewer.sync()

        # (5) 카메라 렌더링
        renderer.update_scene(data, camera="eye_in_hand")
        pixels = renderer.render()
        frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)

        # (6) 시각화
        frame_bgr = draw_overlay(
            frame_bgr, target_x, target_y, error_x, error_y, action, data
        )

        # (7) 저장
        dataset["images"].append(frame_bgr.copy())
        dataset["actions"].append(action)
        dataset["target_positions"].append([target_x, target_y])
        dataset["errors"].append([error_x, error_y])
        dataset["qpos"].append(data.qpos.copy())

        # (8) 화면 표시
        cv2.imshow("Pan-Tilt Tracking", frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

        step += 1

        # (9) 주기 유지
        elapsed = time.time() - loop_start
        remain = dt - elapsed
        if remain > 0:
            time.sleep(remain)

cv2.destroyAllWindows()

# =====================================
# 6. 저장
# =====================================
np.savez(
    "tracking_pan_tilt_data.npz",
    images=np.array(dataset["images"]),
    actions=np.array(dataset["actions"]),
    target_positions=np.array(dataset["target_positions"]),
    errors=np.array(dataset["errors"]),
    qpos=np.array(dataset["qpos"]),
)

print(f"저장 완료: {len(dataset['images'])} 프레임")
print("파일명: tracking_pan_tilt_data.npz")
