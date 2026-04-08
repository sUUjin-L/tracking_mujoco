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
    <geom type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1"/>

    <body name="pan_base" pos="0 0 0.5">
      <joint name="yaw_joint" type="hinge" axis="0 0 1" range="-100 100"/>
      <geom type="cylinder" size="0.05 0.05" rgba="0.2 0.2 0.8 1"/>

      <body name="tilt_link" pos="0 0 0.05">
        <joint name="pitch_joint" type="hinge" axis="0 1 0" range="-35 35"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" rgba="0.8 0.2 0.2 1"/>
        <camera name="eye_in_hand" pos="0.3 0 0" xyaxes="0 1 0 0 0 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="yaw_motor" joint="yaw_joint" ctrlrange="-0.6 0.6"/>
    <motor name="pitch_motor" joint="pitch_joint" ctrlrange="-0.6 0.6"/>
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
Kp_yaw = 0.001
Kp_pitch = 0.003

deadband_x = 5
deadband_y = 15

max_yaw_ctrl = 0.15
max_pitch_ctrl = 0.4

# 얼굴을 못 찾았을 때 중앙 복귀
use_home_return = True
home_gain = 0.15

# =====================================
# 3. 얼굴 검출기 준비
# =====================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Haar cascade 로드 실패")

# =====================================
# 4. 웹캠 준비
# =====================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("웹캠을 열 수 없음")

# 원하는 해상도 요청
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# =====================================
# 5. 데이터 저장소
# =====================================
dataset = {
    "images": [],
    "actions": [],
    "face_centers": [],
    "errors": [],
    "qpos": [],
    "face_detected": []
}


# =====================================
# 6. 함수들
# =====================================
def detect_largest_face_center(frame_bgr):
    """
    가장 큰 얼굴 하나를 선택해서 중심 좌표 반환
    반환:
      detected, center_x, center_y, bbox
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return False, None, None, None

    # 가장 큰 얼굴 선택
    largest = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = largest
    cx = x + w // 2
    cy = y + h // 2

    return True, cx, cy, (x, y, w, h)


def compute_tracking_action(face_x, face_y, width, height, detected, data):
    """
    얼굴 중심 기준 yaw/pitch 제어값 계산
    얼굴 미검출 시 정지 또는 중앙 복귀
    """
    if not detected:
        if use_home_return:
            yaw_error_home = data.qpos[0]
            pitch_error_home = data.qpos[1]

            yaw_ctrl = -home_gain * yaw_error_home
            pitch_ctrl = -home_gain * pitch_error_home
        else:
            yaw_ctrl = 0.0
            pitch_ctrl = 0.0

        yaw_ctrl = float(np.clip(yaw_ctrl, -max_yaw_ctrl, max_yaw_ctrl))
        pitch_ctrl = float(np.clip(pitch_ctrl, -max_pitch_ctrl, max_pitch_ctrl))
        return [yaw_ctrl, pitch_ctrl], 0.0, 0.0

    cx = width / 2
    cy = height / 2

    error_x = face_x - cx
    error_y = face_y - cy

    if abs(error_x) < deadband_x:
        error_x = 0.0
    if abs(error_y) < deadband_y:
        error_y = 0.0

    yaw_ctrl = -Kp_yaw * error_x
    pitch_ctrl = Kp_pitch * error_y

    yaw_ctrl = float(np.clip(yaw_ctrl, -max_yaw_ctrl, max_yaw_ctrl))
    pitch_ctrl = float(np.clip(pitch_ctrl, -max_pitch_ctrl, max_pitch_ctrl))

    return [yaw_ctrl, pitch_ctrl], float(error_x), float(error_y)


def draw_webcam_overlay(frame_bgr, detected, face_x, face_y, bbox, error_x, error_y, action):
    h, w = frame_bgr.shape[:2]
    cx = w // 2
    cy = h // 2

    # 화면 중심선
    cv2.line(frame_bgr, (cx, 0), (cx, h), (255, 255, 255), 1)
    cv2.line(frame_bgr, (0, cy), (w, cy), (255, 255, 255), 1)

    if detected and bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(frame_bgr, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.circle(frame_bgr, (face_x, face_y), 6, (0, 0, 255), -1)
        cv2.putText(frame_bgr, "Face", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.putText(frame_bgr, "Face: NOT DETECTED", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(frame_bgr, f"error_x: {error_x:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame_bgr, f"error_y: {error_y:.1f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame_bgr, f"yaw_ctrl: {action[0]:.3f}", (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(frame_bgr, f"pitch_ctrl: {action[1]:.3f}", (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    return frame_bgr


# =====================================
# 7. 메인 루프
# =====================================
print("웹캠 + 얼굴 중심 검출 추적 시작")
print("ESC 종료")

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    max_steps = 900  # 약 30초

    while viewer.is_running() and step < max_steps:
        loop_start = time.time()

        ret, frame_bgr = cap.read()
        if not ret:
            print("웹캠 프레임 읽기 실패")
            break

        frame_bgr = cv2.flip(frame_bgr, 1)
        frame_h, frame_w = frame_bgr.shape[:2]

        # 1) 얼굴 검출
        detected, face_x, face_y, bbox = detect_largest_face_center(frame_bgr)

        # 2) 제어 계산
        action, error_x, error_y = compute_tracking_action(
            face_x, face_y, frame_w, frame_h, detected, data
        )

        # 3) MuJoCo 제어 적용
        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        viewer.sync()

        # 4) 웹캠 화면 오버레이
        display = frame_bgr.copy()
        display = draw_webcam_overlay(display, detected, face_x, face_y, bbox, error_x, error_y, action)

        # MuJoCo 현재 각도 표시
        cv2.putText(display, f"yaw_deg: {np.degrees(data.qpos[0]):.1f}", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        cv2.putText(display, f"pitch_deg: {np.degrees(data.qpos[1]):.1f}", (10, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)

        cv2.imshow("Webcam Face Tracking", display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

        # 5) 저장
        dataset["images"].append(display.copy())
        dataset["actions"].append(action)
        if detected:
            dataset["face_centers"].append([face_x, face_y])
        else:
            dataset["face_centers"].append([-1, -1])
        dataset["errors"].append([error_x, error_y])
        dataset["qpos"].append(data.qpos.copy())
        dataset["face_detected"].append([1 if detected else 0])

        step += 1

        # 6) 주기 유지
        elapsed = time.time() - loop_start
        remain = dt - elapsed
        if remain > 0:
            time.sleep(remain)

cap.release()
cv2.destroyAllWindows()

np.savez(
    "tracking_webcam_face_data.npz",
    images=np.array(dataset["images"]),
    actions=np.array(dataset["actions"]),
    face_centers=np.array(dataset["face_centers"]),
    errors=np.array(dataset["errors"]),
    qpos=np.array(dataset["qpos"]),
    face_detected=np.array(dataset["face_detected"])
)

print(f"저장 완료: {len(dataset['images'])} 프레임")
print("파일명: tracking_webcam_face_data.npz")
