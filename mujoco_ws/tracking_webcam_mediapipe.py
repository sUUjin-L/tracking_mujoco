import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer
import mediapipe as mp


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
    <geom type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1"/>

    <body name="pan_base" pos="0 0 0.5">
      <joint name="yaw_joint" type="hinge" axis="0 0 1" range="-100 100" damping="2"/>
      <geom type="cylinder" size="0.05 0.05" rgba="0.2 0.2 0.8 1"/>

      <body name="tilt_link" pos="0 0 0.05">
        <joint name="pitch_joint" type="hinge" axis="0 1 0" range="-35 35" damping="1.5"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" rgba="0.8 0.2 0.2 1"/>
        <camera name="eye_in_hand" pos="0.3 0 0" xyaxes="0 1 0 0 0 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="yaw_motor" joint="yaw_joint" ctrlrange="-0.10 0.10"/>
    <motor name="pitch_motor" joint="pitch_joint" ctrlrange="-0.18 0.18"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_string)
data = mujoco.MjData(model)

fps = 30
dt = 1.0 / fps
model.opt.timestep = dt


# =====================================
# 2. 제어 파라미터
# =====================================
# 화면 중심 근처 무시 구간
deadband_x = 0.04
deadband_y = 0.05

# 이미지 오차 -> 목표각 변화량
image_yaw_step_gain = 0.04
image_pitch_step_gain = 0.02

# 목표각 -> 관절 제어량
joint_yaw_kp = 2.0
joint_pitch_kp = 1.5

# actuator ctrl 제한
max_yaw_ctrl = 0.10
max_pitch_ctrl = 0.18

# 한 프레임에서 목표각이 너무 크게 바뀌지 않게 제한
max_yaw_step = np.radians(2.0)
max_pitch_step = np.radians(1.5)

# 목표각 상태
desired_yaw = 0.0
desired_pitch = 0.0

# 목표각 범위
yaw_min = np.radians(-100)
yaw_max = np.radians(100)
pitch_min = np.radians(-35)
pitch_max = np.radians(35)

# 얼굴 미검출 시 중앙 복귀
use_home_return = True
home_decay = 0.95

# =====================================
# 3. MediaPipe 준비
# =====================================
mp_face_detection = mp.solutions.face_detection


# =====================================
# 4. 웹캠 준비
# =====================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없음")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# =====================================
# 5. smoothing 상태
# =====================================
filtered_face_x = None
filtered_face_y = None
alpha = 0.2


# =====================================
# 6. 데이터 저장
# =====================================
dataset = {
    "images": [],
    "actions": [],
    "face_centers": [],
    "errors": [],
    "qpos": [],
    "desired_qpos": [],
    "face_detected": []
}


# =====================================
# 7. 얼굴 검출 함수
# =====================================
def detect_face_center_mediapipe(frame_bgr, face_detection):
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if not results.detections:
        return False, None, None, None

    best_area = -1
    best_bbox = None
    best_cx, best_cy = None, None

    for detection in results.detections:
        bbox = detection.location_data.relative_bounding_box

        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        x = max(0, x)
        y = max(0, y)
        bw = max(1, bw)
        bh = max(1, bh)

        area = bw * bh
        if area > best_area:
            best_area = area
            best_bbox = (x, y, bw, bh)
            best_cx = x + bw // 2
            best_cy = y + bh // 2

    return True, best_cx, best_cy, best_bbox


# =====================================
# 8. 제어 함수
# =====================================
def compute_tracking_action(
    face_x, face_y, width, height, detected, data, desired_yaw, desired_pitch
):
    current_yaw = float(data.qpos[0])
    current_pitch = float(data.qpos[1])

    error_x = 0.0
    error_y = 0.0

    if not detected:
        if use_home_return:
            desired_yaw *= home_decay
            desired_pitch *= home_decay
    else:
        cx = width / 2.0
        cy = height / 2.0

        # 정규화 오차 [-1, 1] 근사
        error_x = (face_x - cx) / cx
        error_y = (face_y - cy) / cy

        if abs(error_x) < deadband_x:
            error_x = 0.0
        if abs(error_y) < deadband_y:
            error_y = 0.0

        # 이미지 오차 -> 목표각 미세 업데이트
        yaw_step = -image_yaw_step_gain * error_x
        pitch_step = image_pitch_step_gain * error_y

        yaw_step = float(np.clip(yaw_step, -max_yaw_step, max_yaw_step))
        pitch_step = float(np.clip(pitch_step, -max_pitch_step, max_pitch_step))

        desired_yaw += yaw_step
        desired_pitch += pitch_step

        desired_yaw = float(np.clip(desired_yaw, yaw_min, yaw_max))
        desired_pitch = float(np.clip(desired_pitch, pitch_min, pitch_max))

    # 목표각 추종 제어
    yaw_error_joint = desired_yaw - current_yaw
    pitch_error_joint = desired_pitch - current_pitch

    yaw_ctrl = joint_yaw_kp * yaw_error_joint
    pitch_ctrl = joint_pitch_kp * pitch_error_joint

    yaw_ctrl = float(np.clip(yaw_ctrl, -max_yaw_ctrl, max_yaw_ctrl))
    pitch_ctrl = float(np.clip(pitch_ctrl, -max_pitch_ctrl, max_pitch_ctrl))

    return [yaw_ctrl, pitch_ctrl], error_x, error_y, desired_yaw, desired_pitch


# =====================================
# 9. 시각화 함수
# =====================================
def draw_overlay(
    frame_bgr,
    detected,
    face_x,
    face_y,
    bbox,
    error_x,
    error_y,
    action,
    data,
    desired_yaw,
    desired_pitch
):
    h, w = frame_bgr.shape[:2]
    cx = w // 2
    cy = h // 2

    cv2.line(frame_bgr, (cx, 0), (cx, h), (255, 255, 255), 1)
    cv2.line(frame_bgr, (0, cy), (w, cy), (255, 255, 255), 1)

    if detected and bbox is not None and face_x is not None and face_y is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(frame_bgr, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.circle(frame_bgr, (int(face_x), int(face_y)), 5, (0, 0, 255), -1)
    else:
        cv2.putText(frame_bgr, "Face: NOT DETECTED", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(frame_bgr, f"error_x: {error_x:.3f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame_bgr, f"error_y: {error_y:.3f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.putText(frame_bgr, f"yaw_ctrl: {action[0]:.3f}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(frame_bgr, f"pitch_ctrl: {action[1]:.3f}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.putText(frame_bgr, f"yaw_deg: {np.degrees(data.qpos[0]):.1f}", (10, 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)
    cv2.putText(frame_bgr, f"pitch_deg: {np.degrees(data.qpos[1]):.1f}", (10, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 2)

    cv2.putText(frame_bgr, f"desired_yaw_deg: {np.degrees(desired_yaw):.1f}", (10, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(frame_bgr, f"desired_pitch_deg: {np.degrees(desired_pitch):.1f}", (10, 270),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

    return frame_bgr


# =====================================
# 10. 메인 루프
# =====================================
with mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
) as face_detection, mujoco.viewer.launch_passive(model, data) as viewer:

    step = 0
    max_steps = 900

    while viewer.is_running() and step < max_steps:
        loop_start = time.time()

        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_bgr = cv2.flip(frame_bgr, 1)
        frame_h, frame_w = frame_bgr.shape[:2]

        detected, raw_face_x, raw_face_y, bbox = detect_face_center_mediapipe(
            frame_bgr, face_detection
        )

        if detected:
            if filtered_face_x is None:
                filtered_face_x = float(raw_face_x)
                filtered_face_y = float(raw_face_y)
            else:
                filtered_face_x = alpha * float(raw_face_x) + (1 - alpha) * filtered_face_x
                filtered_face_y = alpha * float(raw_face_y) + (1 - alpha) * filtered_face_y
        else:
            filtered_face_x = None
            filtered_face_y = None

        if detected and filtered_face_x is not None and filtered_face_y is not None:
            action, error_x, error_y, desired_yaw, desired_pitch = compute_tracking_action(
                filtered_face_x,
                filtered_face_y,
                frame_w,
                frame_h,
                True,
                data,
                desired_yaw,
                desired_pitch
            )
            draw_x, draw_y = filtered_face_x, filtered_face_y
        else:
            action, error_x, error_y, desired_yaw, desired_pitch = compute_tracking_action(
                None,
                None,
                frame_w,
                frame_h,
                False,
                data,
                desired_yaw,
                desired_pitch
            )
            draw_x, draw_y = None, None

        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        viewer.sync()

        display = frame_bgr.copy()
        display = draw_overlay(
            display,
            detected,
            draw_x,
            draw_y,
            bbox,
            error_x,
            error_y,
            action,
            data,
            desired_yaw,
            desired_pitch
        )

        cv2.imshow("MediaPipe Webcam Face Tracking", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

        dataset["images"].append(display.copy())
        dataset["actions"].append(action)
        if detected and draw_x is not None and draw_y is not None:
            dataset["face_centers"].append([draw_x, draw_y])
        else:
            dataset["face_centers"].append([-1, -1])
        dataset["errors"].append([error_x, error_y])
        dataset["qpos"].append(data.qpos.copy())
        dataset["desired_qpos"].append([desired_yaw, desired_pitch])
        dataset["face_detected"].append([1 if detected else 0])

        step += 1

        elapsed = time.time() - loop_start
        remain = dt - elapsed
        if remain > 0:
            time.sleep(remain)

cap.release()
cv2.destroyAllWindows()

np.savez(
    "tracking_webcam_mediapipe_data.npz",
    images=np.array(dataset["images"], dtype=np.uint8),
    actions=np.array(dataset["actions"], dtype=np.float32),
    face_centers=np.array(dataset["face_centers"], dtype=np.float32),
    errors=np.array(dataset["errors"], dtype=np.float32),
    qpos=np.array(dataset["qpos"], dtype=np.float32),
    desired_qpos=np.array(dataset["desired_qpos"], dtype=np.float32),
    face_detected=np.array(dataset["face_detected"], dtype=np.int32)
)

print(f"저장 완료: {len(dataset['images'])} 프레임")
print("파일명: tracking_webcam_mediapipe_data.npz")