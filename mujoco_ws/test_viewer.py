import mujoco
import mujoco.viewer

xml = """
<mujoco>
  <worldbody>
    <body>
      <joint type="hinge"/>
      <geom type="capsule" size="0.05 0.2"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("viewer 실행 직전")

with mujoco.viewer.launch_passive(model, data) as viewer:
    print("viewer 실행 성공")
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()

print("viewer 종료")
