import pybullet as p
import pybullet_data
import time
import csv
import numpy as np

# ================= 配置区域 =================
CSV_FILE = 'dog_idle_global_pos_meters.csv' # 输入的CSV文件 (Y-Up 格式)
FPS = 60                                    # 播放帧率
SPHERE_RADIUS = 0.03                        # 关节小球的半径 (米)
ROOT_COLOR = [1, 0, 0, 1]                   # 根节点颜色 (红)
JOINT_COLOR = [0, 1, 0, 1]                  # 其他关节颜色 (绿)
# ===========================================

def load_csv_data(filename):
    data = []
    try:
        with open(filename, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                float_row = [float(x) for x in row]
                data.append(float_row)
        return np.array(data)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {filename}")
        return None

def create_marker(radius, color):
    """在PyBullet中创建一个可视化的球体 (无物理碰撞)"""
    visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_SPHERE,
        radius=radius,
        rgbaColor=color
    )
    body_id = p.createMultiBody(
        baseMass=0,
        baseVisualShapeIndex=visual_shape_id,
        basePosition=[0, 0, 0]
    )
    return body_id

def main():
    # 1. 加载数据
    print(f"正在读取 {CSV_FILE} ...")
    motion_data = load_csv_data(CSV_FILE)
    if motion_data is None:
        return

    num_frames = motion_data.shape[0]
    num_values = motion_data.shape[1]
    num_joints = num_values // 3
    
    print(f"数据加载完毕: 共 {num_frames} 帧, 每帧 {num_joints} 个关节点。")

    # 2. 初始化 PyBullet
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    
    # 设置环境
    p.resetDebugVisualizerCamera(cameraDistance=2.0, cameraYaw=45, cameraPitch=-30, cameraTargetPosition=[0,0,0.5])
    p.loadURDF("plane.urdf") 
    p.setGravity(0, 0, -9.8)

    # 3. 创建代表关节的小球
    joint_bodies = []
    for i in range(num_joints):
        color = ROOT_COLOR if i == 0 else JOINT_COLOR
        radius = SPHERE_RADIUS * 1.5 if i == 0 else SPHERE_RADIUS
        body_id = create_marker(radius, color)
        joint_bodies.append(body_id)

    print("开始播放... (按 Ctrl+C 停止)")
    
    # 4. 播放循环
    try:
        while True:
            for frame_idx in range(num_frames):
                frame_start_time = time.time()
                
                # 获取当前帧的所有坐标 (原始 Y-Up 数据)
                row = motion_data[frame_idx]
                
                # 更新每个小球的位置
                for i in range(num_joints):
                    # 读取原始坐标
                    raw_x = row[i*3 + 0]
                    raw_y = row[i*3 + 1]
                    raw_z = row[i*3 + 2]
                    
                    # 【核心修改】：在此处进行坐标系转换 (Y-Up -> Z-Up)
                    # 以前这一步是在生成CSV时做的，现在移到播放时做
                    x_sim = raw_x
                    y_sim = -raw_z  # 原来的 Z 变成 Y (通常取负以保持右手系)
                    z_sim = raw_y   # 原来的高度 Y 变成 Z
                    
                    # 更新 PyBullet 物体位置
                    p.resetBasePositionAndOrientation(
                        joint_bodies[i],
                        [x_sim, y_sim, z_sim],
                        [0, 0, 0, 1] 
                    )

                # 帧率控制
                elapsed = time.time() - frame_start_time
                delay = (1.0 / FPS) - elapsed
                if delay > 0:
                    time.sleep(delay)
                
    except KeyboardInterrupt:
        print("\n停止播放。")
    finally:
        p.disconnect()

if __name__ == "__main__":
    main()