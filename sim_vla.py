import time
import mujoco
import mujoco.viewer
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

# ---------------------------------------------------------
# 1. Load 4-bit Quantized OpenVLA-7B
# ---------------------------------------------------------
model_id = "openvla/openvla-7b"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("Loading quantized OpenVLA-7B...")
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)

# ---------------------------------------------------------
# 2. Define MuJoCo Tabletop Pick-and-Place Scene
# ---------------------------------------------------------
SCENE_XML = """
<mujoco model="vla_pick_and_place">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="224" offheight="224"/>
  </visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.85 0.85 0.85" rgb2="0.95 0.95 0.95" width="300" height="300"/>
    <material name="grid_mat" texture="grid" texrepeat="6 6"/>
    <material name="table_mat" rgba="0.72 0.58 0.42 1"/>
    <material name="arm_mat" rgba="0.22 0.28 0.36 1"/>
    <material name="bottle_mat" rgba="0.92 0.12 0.12 1"/>
    <material name="target_mat" rgba="0.15 0.82 0.25 0.9"/>
  </asset>

  <worldbody>
    <light pos="0.55 0 2.2" dir="0 0 -1" diffuse="0.95 0.95 0.95"/>
    <!-- Centered overhead-angled camera framing robot, red bottle, and green target -->
    <camera name="vla_cam" pos="1.18 0.0 1.25" xyaxes="0 1 0 -0.72 0 0.69" fovy="58"/>

    <!-- Floor & Table -->
    <geom type="plane" size="2 2 0.1" material="grid_mat"/>
    <body name="table" pos="0.55 0 0.30">
      <geom type="box" size="0.42 0.52 0.30" material="table_mat"/>
    </body>

    <!-- Green Target Zone on Left Side of Table (y = +0.20) -->
    <body name="target_zone" pos="0.55 0.20 0.602">
      <geom type="box" size="0.08 0.08 0.002" material="target_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Red Bottle on Right Side of Table (y = -0.20) -->
    <body name="red_bottle" pos="0.55 -0.20 0.67">
      <freejoint name="bottle_free"/>
      <geom name="bottle_geom" type="cylinder" size="0.028 0.07" mass="0.12" material="bottle_mat" friction="1.5 0.02 0.002"/>
    </body>

    <!-- 6-DoF Robotic Manipulator + Parallel Gripper -->
    <body name="robot_base" pos="0.18 0.0 0.60">
      <geom type="cylinder" size="0.06 0.04" material="arm_mat"/>
      <body name="link1" pos="0 0 0.06">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.18" size="0.04" material="arm_mat"/>
        <body name="link2" pos="0 0 0.18">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.5 2.5"/>
          <geom type="capsule" fromto="0 0 0 0.28 0 0.15" size="0.035" material="arm_mat"/>
          <body name="link3" pos="0.28 0 0.15">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.5 2.5"/>
            <geom type="capsule" fromto="0 0 0 0.24 0 -0.10" size="0.03" material="arm_mat"/>
            <body name="wrist" pos="0.24 0 -0.10">
              <joint name="j4" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
              <joint name="j5" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
              <joint name="j6" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
              <geom type="box" size="0.03 0.04 0.02" material="arm_mat"/>
              <site name="ee_site" pos="0 0 -0.06" size="0.01" rgba="1 1 0 1"/>
              <body name="left_finger" pos="0 0.035 -0.05">
                <joint name="finger_l" type="slide" axis="0 1 0" range="0 0.035"/>
                <geom type="box" size="0.016 0.006 0.038" rgba="0.12 0.12 0.12 1" friction="2.0 0.02 0.002"/>
              </body>
              <body name="right_finger" pos="0 -0.035 -0.05">
                <joint name="finger_r" type="slide" axis="0 -1 0" range="0 0.035"/>
                <geom type="box" size="0.016 0.006 0.038" rgba="0.12 0.12 0.12 1" friction="2.0 0.02 0.002"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="a1" joint="j1" kp="180"/>
    <position name="a2" joint="j2" kp="180"/>
    <position name="a3" joint="j3" kp="180"/>
    <position name="a4" joint="j4" kp="90"/>
    <position name="a5" joint="j5" kp="90"/>
    <position name="a6" joint="j6" kp="90"/>
    <position name="af_l" joint="finger_l" kp="80"/>
    <position name="af_r" joint="finger_r" kp="80"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(SCENE_XML)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=224, width=224)

# Look up exact qpos and dof indices for robot joints (skipping bottle's 7-DoF freejoint)
arm_joints = ["j1", "j2", "j3", "j4", "j5", "j6"]
qpos_idx = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in arm_joints]
dof_idx = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in arm_joints]
bottle_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_bottle")
ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

# Set initial arm pose above the right side of the table
init_q = [-0.45, 0.25, 0.45, -0.70, 0.0, 0.0]
for idx, val in zip(qpos_idx, init_q):
    data.qpos[idx] = val
data.ctrl[:6] = init_q
data.ctrl[6:8] = [0.032, 0.032]  # Open gripper
mujoco.mj_forward(model, data)

jacp = np.zeros((3, model.nv))

def step_ik(target_pos, gripper_open):
    for _ in range(15):
        mujoco.mj_forward(model, data)
        curr_pos = data.site_xpos[ee_site_id]
        err = target_pos - curr_pos
        if np.linalg.norm(err) < 1e-3:
            break
        mujoco.mj_jacSite(model, data, jacp, None, ee_site_id)
        J = jacp[:, dof_idx]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
        data.ctrl[:6] = np.clip(data.ctrl[:6] + 0.5 * dq, -3.0, 3.0)
        grip_val = 0.032 if gripper_open else 0.0
        data.ctrl[6:8] = [grip_val, grip_val]
        for _ in range(10):
            mujoco.mj_step(model, data)

# ---------------------------------------------------------
# 3. Closed-Loop VLA Execution & Metrics Logging
# ---------------------------------------------------------
instruction = "move the red bottle to the left side of the table"
prompt = f"In: What action should the robot take to {instruction}?\nOut:"
target_pos = data.site_xpos[ee_site_id].copy()
target_zone_xy = np.array([0.55, 0.20])

latencies = []
initial_dist = np.linalg.norm(data.xpos[bottle_body_id][:2] - target_zone_xy)

print(f"Starting closed-loop VLA execution | Initial bottle distance to green target: {initial_dist:.3f} m")
with mujoco.viewer.launch_passive(model, data) as viewer:
    for step in range(45):
        if not viewer.is_running():
            break

        renderer.update_scene(data, camera="vla_cam")
        obs_image = Image.fromarray(renderer.render())

        inputs = processor(prompt, obs_image).to("cuda:0", dtype=torch.float16)
        t0 = time.time()
        with torch.no_grad():
            action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
        latency_ms = (time.time() - t0) * 1000
        latencies.append(latency_ms)

        dx, dy, dz = action[0] * 3.0, action[1] * 3.0, action[2] * 3.0
        gripper_open = bool(action[6] > 0.5)

        target_pos[0] = np.clip(target_pos[0] + dx, 0.30, 0.78)
        target_pos[1] = np.clip(target_pos[1] + dy, -0.35, 0.35)
        target_pos[2] = np.clip(target_pos[2] + dz, 0.63, 1.00)

        step_ik(target_pos, gripper_open)
        viewer.sync()

        bottle_xy = data.xpos[bottle_body_id][:2]
        dist_to_target = np.linalg.norm(bottle_xy - target_zone_xy)
        print(f"Step {step+1:02d} | Latency: {latency_ms:4.0f} ms | Bottle XY: [{bottle_xy[0]:.2f}, {bottle_xy[1]:.2f}] | Dist to Target: {dist_to_target:.3f} m | Gripper Open: {gripper_open}")

    final_dist = np.linalg.norm(data.xpos[bottle_body_id][:2] - target_zone_xy)
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print("\n--- Evaluation Summary ---")
    print(f"Mean Inference Latency (4-bit): {np.mean(latencies[1:]):.1f} ms ({1000.0/np.mean(latencies[1:]):.2f} Hz)")
    print(f"Peak GPU VRAM Used:             {peak_vram_gb:.2f} GB / 8.00 GB")
    print(f"Bottle Distance to Target:      {initial_dist:.3f} m -> {final_dist:.3f} m")

    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.01)