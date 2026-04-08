import mujoco
import mujoco.viewer
import cv2
import numpy as np
import time

# -----------------------------
# 1. MuJoCo 로봇 모델 로드
# -----------------------------
# 실제 프로젝트에서는 유모차에 부착할 6축 로봇과 그리퍼, 그리고 바닥에 떨어진 물건들이 
# 정의된 XML (또는 URDF) 파일 경로를 여기에 넣습니다.
# model = mujoco.MjModel.from_xml_path('my_6dof_robot_env.xml')

# 테스트를 위한 아주 단순한 임시 가상 환경 (에러 방지용)
xml_string = """
<mujoco>
  <compiler angle="degree"/>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.8 0.9 0.8 1"/>
    <body pos="0 0 0.1">
      <joint name="joint1" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size="0.05 0.2" rgba="1 0 0 1"/>
    </body>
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
# 2. 카메라 렌더러 설정 (AI에게 보여줄 화면 캡처용)
# -----------------------------
# 이미테이션 러닝에서는 보통 480x480 또는 256x256 해상도를 많이 사용합니다.
camera_width, camera_height = 480, 480
renderer = mujoco.Renderer(model, camera_height, camera_width)

# -----------------------------
# 3. 데이터 저장소 준비 (Dataset)
# -----------------------------
dataset = {
    "images": [],  # 카메라 화면 (Observation)
    "actions": []  # 사람이 조종한 모터 각도 또는 토크 (Action)
}

# -----------------------------
# 4. 시뮬레이션 및 데이터 수집 루프
# -----------------------------
print("시뮬레이션을 시작합니다. 데이터 수집 중...")
fps = 30
timestep = 1.0 / fps
model.opt.timestep = timestep

# mujoco.viewer를 띄워 사람이 시각적으로 보면서 조종할 수 있게 합니다.
with mujoco.viewer.launch_passive(model, data) as viewer:
    
    start_time = time.time()
    steps = 0
    max_steps = 150  # 5초간 데이터 수집 테스트
    
    while viewer.is_running() and steps < max_steps:
        step_start = time.time()

        # [A] 텔레오퍼레이션 입력 받기 (사람의 조종)
        # 실제로는 조종기(마스터 팔, 키보드, 스페이스 마우스 등)의 값을 읽어옵니다.
        # 여기서는 임시로 사인파(Sine wave)를 조종값으로 가정합니다.
        human_action = [np.sin(time.time()) * 0.5] # 6축이면 길이가 6+1(그리퍼)인 리스트가 됩니다.
        
        # [B] 로봇에 조종값 적용
        data.ctrl[:] = human_action
        
        # [C] 물리 엔진 1스텝 전진
        mujoco.mj_step(model, data)
        viewer.sync() # 뷰어 화면 갱신
        
        # [D] 카메라 이미지 캡처 (AI의 눈)
        renderer.update_scene(data, camera="eye_in_hand")
        pixels = renderer.render()
        
        # MuJoCo 렌더러는 RGB 형식이고, OpenCV는 BGR 형식을 쓰므로 변환
        frame_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        
        # [E] 데이터 쌍(Pair) 저장
        dataset["images"].append(frame_bgr)
        dataset["actions"].append(human_action)
        
        # 실시간 모니터링 창 띄우기 (데이터가 잘 찍히는지 확인용)
        cv2.imshow("Teleoperation Camera View", frame_bgr)
        if cv2.waitKey(1) & 0xFF == 27: # ESC
            break
            
        steps += 1

        # 시뮬레이션 속도 조절 (실시간성에 맞춤)
        time_until_next_step = timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

print(f"데이터 수집 완료: 총 {len(dataset['images'])} 프레임 저장됨.")
cv2.destroyAllWindows()

# 실제 프로젝트에서는 여기서 수집된 dataset 변수를 HDF5나 NPZ 파일로 디스크에 저장합니다.
# 예: np.savez("teleop_data_001.npz", images=dataset["images"], actions=dataset["actions"])