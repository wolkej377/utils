"""Run from motion_imitation/retarget_motion to find data correctly."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import inspect
import glob 
import sys

currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
os.sys.path.insert(0, parentdir)

import time
import numpy as np

from motion_imitation.utilities import pose3d
from pybullet_utils import transformations
import pybullet
import pybullet_data as pd
from motion_imitation.utilities import motion_util

import retarget_config_a1 as config

# ================= USER CONFIGURATION =================
PLAY_VISUALIZATION = False   # True = 播放动画
PLAY_LOOPS = 1              # 每个动作自动播放几遍？(1表示播完一遍就切下一个)
INPUT_DIR = "labrador_csv"  # 输入CSV文件夹
OUTPUT_DIR = "labrador_txt" # 输出TXT文件夹
# ======================================================

POS_SIZE = 3
ROT_SIZE = 4
DEFAULT_ROT = np.array([0, 0, 0, 1])
FORWARD_DIR = np.array([1, 0, 0])

GROUND_URDF_FILENAME = "plane_implicit.urdf"

# reference motion
FRAME_DURATION = 0.00833333
REF_COORD_ROT = transformations.quaternion_from_euler(0.5 * np.pi, 0, 0)
REF_POS_OFFSET = np.array([0, 0, 0])
REF_ROOT_ROT = transformations.quaternion_from_euler(0, 0, 0.47 * np.pi)

REF_PELVIS_JOINT_ID = 0
REF_NECK_JOINT_ID = 8
# 左肩、左髋、右肩、右髋
REF_HIP_JOINT_IDS = [16, 54, 25, 65]
REF_TOE_JOINT_IDS = [20, 58, 29, 69]

def build_markers(num_markers):
  marker_radius = 0.02
  markers = []
  for i in range(num_markers):
    if (i == REF_NECK_JOINT_ID) or (i == REF_PELVIS_JOINT_ID)\
        or (i in REF_HIP_JOINT_IDS):
      col = [0, 0, 1, 1]
    elif (i in REF_TOE_JOINT_IDS):
      col = [1, 0, 0, 1]
    else:
      col = [0, 1, 0, 1]

    virtual_shape_id = pybullet.createVisualShape(shapeType=pybullet.GEOM_SPHERE,
                                                  radius=marker_radius,
                                                  rgbaColor=col)
    body_id =  pybullet.createMultiBody(baseMass=0,
                                  baseCollisionShapeIndex=-1,
                                  baseVisualShapeIndex=virtual_shape_id,
                                  basePosition=[0,0,0],
                                  useMaximalCoordinates=True)
    markers.append(body_id)
  return markers

def get_joint_limits(robot):
  num_joints = pybullet.getNumJoints(robot)
  joint_limit_low = []
  joint_limit_high = []

  for i in range(num_joints):
    joint_info = pybullet.getJointInfo(robot, i)
    joint_type = joint_info[2]

    if (joint_type == pybullet.JOINT_PRISMATIC or joint_type == pybullet.JOINT_REVOLUTE):
      joint_limit_low.append(joint_info[8])
      joint_limit_high.append(joint_info[9])

  return joint_limit_low, joint_limit_high

def get_root_pos(pose):
  return pose[0:POS_SIZE]

def get_root_rot(pose):
  return pose[POS_SIZE:(POS_SIZE + ROT_SIZE)]

def get_joint_pose(pose):
  return pose[(POS_SIZE + ROT_SIZE):]

def set_root_pos(root_pos, pose):
  pose[0:POS_SIZE] = root_pos

def set_root_rot(root_rot, pose):
  pose[POS_SIZE:(POS_SIZE + ROT_SIZE)] = root_rot

def set_joint_pose(joint_pose, pose):
  pose[(POS_SIZE + ROT_SIZE):] = joint_pose

def set_pose(robot, pose):
  num_joints = pybullet.getNumJoints(robot)
  root_pos = get_root_pos(pose)
  root_rot = get_root_rot(pose)
  pybullet.resetBasePositionAndOrientation(robot, root_pos, root_rot)

  for j in range(num_joints):
    j_info = pybullet.getJointInfo(robot, j)
    j_state = pybullet.getJointStateMultiDof(robot, j)
    j_pose_idx = j_info[3]
    j_pose_size = len(j_state[0])
    j_vel_size = len(j_state[1])

    if (j_pose_size > 0):
      j_pose = pose[j_pose_idx:(j_pose_idx + j_pose_size)]
      j_vel = np.zeros(j_vel_size)
      pybullet.resetJointStateMultiDof(robot, j, j_pose, j_vel)

def set_maker_pos(marker_pos, marker_ids):
  num_markers = len(marker_ids)
  assert(num_markers == marker_pos.shape[0])
  for i in range(num_markers):
    curr_id = marker_ids[i]
    curr_pos = marker_pos[i]
    pybullet.resetBasePositionAndOrientation(curr_id, curr_pos, DEFAULT_ROT)

def process_ref_joint_pos_data(joint_pos):
  proc_pos = joint_pos.copy()
  num_pos = joint_pos.shape[0]
  for i in range(num_pos):
    curr_pos = proc_pos[i]
    curr_pos = pose3d.QuaternionRotatePoint(curr_pos, REF_COORD_ROT)
    curr_pos = pose3d.QuaternionRotatePoint(curr_pos, REF_ROOT_ROT)
    curr_pos = curr_pos * config.REF_POS_SCALE + REF_POS_OFFSET
    proc_pos[i] = curr_pos
  return proc_pos

def retarget_root_pose(ref_joint_pos):
  pelvis_pos = ref_joint_pos[REF_PELVIS_JOINT_ID]
  neck_pos = ref_joint_pos[REF_NECK_JOINT_ID]

  left_shoulder_pos = ref_joint_pos[REF_HIP_JOINT_IDS[0]]
  right_shoulder_pos = ref_joint_pos[REF_HIP_JOINT_IDS[2]]
  left_hip_pos = ref_joint_pos[REF_HIP_JOINT_IDS[1]]
  right_hip_pos = ref_joint_pos[REF_HIP_JOINT_IDS[3]]

  forward_dir = neck_pos - pelvis_pos
  forward_dir += config.FORWARD_DIR_OFFSET
  forward_dir = forward_dir / np.linalg.norm(forward_dir)

  delta_shoulder = left_shoulder_pos - right_shoulder_pos
  delta_hip = left_hip_pos - right_hip_pos
  dir_shoulder = delta_shoulder / np.linalg.norm(delta_shoulder)
  dir_hip = delta_hip / np.linalg.norm(delta_hip)

  left_dir = 0.5 * (dir_shoulder + dir_hip)
  up_dir = np.cross(forward_dir, left_dir)
  up_dir = up_dir / np.linalg.norm(up_dir)

  left_dir = np.cross(up_dir, forward_dir)
  left_dir[2] = 0.0 
  left_dir = left_dir / np.linalg.norm(left_dir)

  rot_mat = np.array([[forward_dir[0], left_dir[0], up_dir[0], 0],
                      [forward_dir[1], left_dir[1], up_dir[1], 0],
                      [forward_dir[2], left_dir[2], up_dir[2], 0],
                      [0, 0, 0, 1]])

  root_pos = 0.5 * (pelvis_pos + neck_pos)
  root_rot = transformations.quaternion_from_matrix(rot_mat)
  root_rot = transformations.quaternion_multiply(root_rot, config.INIT_ROT)
  root_rot = root_rot / np.linalg.norm(root_rot)

  return root_pos, root_rot

def retarget_pose(robot, default_pose, ref_joint_pos):
  joint_lim_low, joint_lim_high = get_joint_limits(robot)
  root_pos, root_rot = retarget_root_pose(ref_joint_pos)
  root_pos += config.SIM_ROOT_OFFSET

  pybullet.resetBasePositionAndOrientation(robot, root_pos, root_rot)

  inv_init_rot = transformations.quaternion_inverse(config.INIT_ROT)
  heading_rot = motion_util.calc_heading_rot(transformations.quaternion_multiply(root_rot, inv_init_rot))

  tar_toe_pos = []
  for i in range(len(REF_TOE_JOINT_IDS)):
    ref_toe_id = REF_TOE_JOINT_IDS[i]
    ref_hip_id = REF_HIP_JOINT_IDS[i]
    sim_hip_id = config.SIM_HIP_JOINT_IDS[i]
    toe_offset_local = config.SIM_TOE_OFFSET_LOCAL[i]

    ref_toe_pos = ref_joint_pos[ref_toe_id]
    ref_hip_pos = ref_joint_pos[ref_hip_id]

    hip_link_state = pybullet.getLinkState(robot, sim_hip_id, computeForwardKinematics=True)
    sim_hip_pos = np.array(hip_link_state[4])

    toe_offset_world = pose3d.QuaternionRotatePoint(toe_offset_local, heading_rot)
    ref_hip_toe_delta = ref_toe_pos - ref_hip_pos
    sim_tar_toe_pos = sim_hip_pos + ref_hip_toe_delta
    sim_tar_toe_pos[2] = ref_toe_pos[2]
    sim_tar_toe_pos += toe_offset_world

    tar_toe_pos.append(sim_tar_toe_pos)

  joint_pose = pybullet.calculateInverseKinematics2(robot, config.SIM_TOE_JOINT_IDS,
                                                    tar_toe_pos,
                                                    jointDamping=config.JOINT_DAMPING,
                                                    lowerLimits=joint_lim_low,
                                                    upperLimits=joint_lim_high,
                                                    restPoses=default_pose)
  joint_pose = np.array(joint_pose)
  pose = np.concatenate([root_pos, root_rot, joint_pose])
  return pose

def update_camera(robot):
  base_pos = np.array(pybullet.getBasePositionAndOrientation(robot)[0])
  [yaw, pitch, dist] = pybullet.getDebugVisualizerCamera()[8:11]
  pybullet.resetDebugVisualizerCamera(dist, yaw, pitch, base_pos)

def load_ref_data(JOINT_POS_FILENAME, FRAME_START, FRAME_END):
  joint_pos_data = np.loadtxt(JOINT_POS_FILENAME, delimiter=",")
  start_frame = 0 if (FRAME_START is None) else FRAME_START
  end_frame = joint_pos_data.shape[0] if (FRAME_END is None) else FRAME_END
  
  joint_pos_data = joint_pos_data[start_frame:end_frame]
  return joint_pos_data

def retarget_motion(robot, joint_pos_data):
  num_frames = joint_pos_data.shape[0]
  new_frames = None

  for f in range(num_frames):
    if f % 100 == 0:
        sys.stdout.write(f"\r  -> 正在计算逆运动学: {f}/{num_frames}")
        sys.stdout.flush()

    ref_joint_pos = joint_pos_data[f]
    ref_joint_pos = np.reshape(ref_joint_pos, [-1, POS_SIZE])
    ref_joint_pos = process_ref_joint_pos_data(ref_joint_pos)

    curr_pose = retarget_pose(robot, config.DEFAULT_JOINT_POSE, ref_joint_pos)
    
    # 可视化状态下这里不 set_pose 了，留到播放阶段再统一展示，提高计算速度
    if PLAY_VISUALIZATION and f == 0:
        set_pose(robot, curr_pose) # 只设第一帧作为预览

    if f == 0:
      pose_size = curr_pose.shape[-1]
      new_frames = np.zeros([num_frames, pose_size])

    new_frames[f] = curr_pose
  
  print("") 
  
  if new_frames is not None:
      new_frames[:, 0:2] -= new_frames[0, 0:2]

  return new_frames

def output_motion(frames, out_filename):
  print(f"正在保存到文件: {out_filename} ...")
  os.makedirs(os.path.dirname(out_filename), exist_ok=True)

  with open(out_filename, "w") as f:
    f.write("{\n")
    f.write("\"LoopMode\": \"Wrap\",\n")
    f.write("\"FrameDuration\": " + str(FRAME_DURATION) + ",\n")
    f.write("\"EnableCycleOffsetPosition\": true,\n")
    f.write("\"EnableCycleOffsetRotation\": true,\n")
    f.write("\n")
    f.write("\"Frames\":\n")
    f.write("[")
    
    for i in range(frames.shape[0]):
      curr_frame = frames[i]
      if i != 0:
        f.write(",")
      f.write("\n  [")
      for j in range(frames.shape[1]):
        curr_val = curr_frame[j]
        if j != 0:
          f.write(", ")
        f.write("%.5f" % curr_val)
      f.write("]")
    f.write("\n]")
    f.write("\n}")
  print("保存完成。")

def main(argv):
  p = pybullet
  
  if PLAY_VISUALIZATION:
      p.connect(p.GUI, options="--width=1920 --height=1080 --mp4=\"test.mp4\" --mp4fps=60")
      p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
  else:
      print("启动 PyBullet (DIRECT模式 - 无窗口)...")
      p.connect(p.DIRECT)

  pybullet.setAdditionalSearchPath(pd.getDataPath())
  
  search_path = os.path.join(INPUT_DIR, "*.csv")
  csv_files = sorted(glob.glob(search_path)) 
  
  if not csv_files:
      print(f"警告: 在 {INPUT_DIR} 目录下没有找到任何 .csv 文件。")
      p.disconnect()
      return

  print(f"找到 {len(csv_files)} 个动作文件，准备处理...")

  for csv_file in csv_files:
      file_name = os.path.basename(csv_file)
      print(f"\n=== 开始处理: {file_name} ===")
      
      pybullet.resetSimulation()
      pybullet.setGravity(0, 0, 0)
    
      ground = pybullet.loadURDF(GROUND_URDF_FILENAME)
      robot = pybullet.loadURDF(config.URDF_FILENAME, config.INIT_POS, config.INIT_ROT)
      set_pose(robot, np.concatenate([config.INIT_POS, config.INIT_ROT, config.DEFAULT_JOINT_POSE]))

      if PLAY_VISUALIZATION:
          p.removeAllUserDebugItems()

      joint_pos_data = load_ref_data(csv_file, 0, None)
      retarget_frames = retarget_motion(robot, joint_pos_data)
      
      name_no_ext = os.path.splitext(file_name)[0]
      out_path = os.path.join(OUTPUT_DIR, f"{name_no_ext}.txt")
      output_motion(retarget_frames, out_path)

      # ================== 自动顺序播放逻辑 ==================
      if PLAY_VISUALIZATION:
          print(f"开始自动播放: {file_name} (共播放 {PLAY_LOOPS} 遍)")
          num_markers = joint_pos_data.shape[-1] // POS_SIZE
          marker_ids = build_markers(num_markers)
          
          f = 0
          num_frames = joint_pos_data.shape[0]
          
          # 计算总步数 = 帧数 * 循环次数
          total_steps = num_frames * PLAY_LOOPS
          
          try:
              for step in range(total_steps):
                  time_start = time.time()
                  f_idx = f % num_frames
                  
                  ref_joint_pos = joint_pos_data[f_idx]
                  ref_joint_pos = np.reshape(ref_joint_pos, [-1, POS_SIZE])
                  ref_joint_pos = process_ref_joint_pos_data(ref_joint_pos)
                  
                  pose = retarget_frames[f_idx]
                  
                  set_pose(robot, pose)
                  set_maker_pos(ref_joint_pos, marker_ids)
                  
                  update_camera(robot)
                  p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
                  f += 1
                  
                  time_end = time.time()
                  sleep_dur = FRAME_DURATION - (time_end - time_start)
                  if sleep_dur > 0:
                      time.sleep(sleep_dur)
          
          except KeyboardInterrupt:
              print(f"\n用户强制跳过 {file_name}，进入下一个...")
          
          # 清理当前模型
          for m in marker_ids:
              p.removeBody(m)
          
          # 文件之间稍微停顿一下，方便观察切换
          print(f"结束播放: {file_name}")
          time.sleep(0.5)

  print("\n所有文件处理完毕。")
  pybullet.disconnect()

if __name__ == "__main__":
  main(None)