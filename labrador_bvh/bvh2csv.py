import numpy as np
import sys
import re
import glob
import os

# ================= 配置 =================
# 1. 缩放系数 (cm -> meter)
# 如果您的BVH单位是厘米，这里设为 0.01
UNIT_SCALE = 0.01 
# =======================================

class BVHNode:
    def __init__(self, name, parent=None):
        self.name = name
        self.parent = parent
        self.children = []
        self.offset = np.zeros(3)
        self.channels = []
        self.channel_indices = []
        self.is_end_site = False

    def add_child(self, child):
        self.children.append(child)

class BVHParser:
    def __init__(self, filename):
        self.filename = filename
        self.nodes = []
        self.root = None
        self.motion_data = None
        self.frame_count = 0
        self.frame_time = 0.0

    def parse(self):
        with open(self.filename, 'r') as f:
            content = f.read()

        segments = content.split('MOTION')
        header = segments[0].strip()
        motion = segments[1].strip()

        self._parse_hierarchy(header)
        self._parse_motion(motion)

    def _parse_hierarchy(self, text):
        lines = re.split(r'\s*[\r\n]+\s*', text)
        iterator = iter(lines)
        stack = []
        current_node = None
        channel_counter = 0

        for line in iterator:
            parts = line.strip().split()
            if not parts:
                continue
            token = parts[0]

            if token == 'ROOT' or token == 'JOINT':
                name = parts[1]
                new_node = BVHNode(name, parent=current_node)
                self.nodes.append(new_node)
                if current_node:
                    current_node.add_child(new_node)
                else:
                    self.root = new_node
                current_node = new_node
                stack.append(current_node)
            elif token == 'End':
                new_node = BVHNode(f"{current_node.name}_End", parent=current_node)
                new_node.is_end_site = True
                self.nodes.append(new_node)
                current_node.add_child(new_node)
                current_node = new_node
                stack.append(current_node)
            elif token == 'OFFSET':
                # 解析 OFFSET 并缩放
                raw_offset = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                current_node.offset = raw_offset * UNIT_SCALE
            elif token == 'CHANNELS':
                num_channels = int(parts[1])
                channel_names = parts[2:]
                current_node.channels = channel_names
                current_node.channel_indices = list(range(channel_counter, channel_counter + num_channels))
                channel_counter += num_channels
            elif token == '}':
                stack.pop()
                if stack:
                    current_node = stack[-1]
                else:
                    current_node = None

    def _parse_motion(self, text):
        lines = text.splitlines()
        data_start_line = 0
        for i, line in enumerate(lines):
            if line.startswith('Frames:'):
                self.frame_count = int(line.split()[1])
            elif line.startswith('Frame Time:'):
                self.frame_time = float(line.split()[2])
            else:
                try:
                    float(line.split()[0])
                    data_start_line = i
                    break
                except (ValueError, IndexError):
                    continue
        
        raw_data = []
        for line in lines[data_start_line:]:
            vals = line.strip().split()
            if vals:
                raw_data.append([float(x) for x in vals])
        self.motion_data = np.array(raw_data)

    def compute_rotation_matrix(self, channels, data_row, start_idx):
        R = np.eye(4)
        channel_vals = {}
        for i, ch_name in enumerate(channels):
            channel_vals[ch_name] = data_row[start_idx + i]

        for ch_name in channels:
            if 'rotation' not in ch_name:
                continue
            angle_deg = channel_vals[ch_name]
            angle_rad = np.radians(angle_deg)
            c = np.cos(angle_rad)
            s = np.sin(angle_rad)
            M = np.eye(4)
            if 'Xrotation' in ch_name:
                M[1, 1] = c; M[1, 2] = -s; M[2, 1] = s; M[2, 2] = c
            elif 'Yrotation' in ch_name:
                M[0, 0] = c; M[0, 2] = s; M[2, 0] = -s; M[2, 2] = c
            elif 'Zrotation' in ch_name:
                M[0, 0] = c; M[0, 1] = -s; M[1, 0] = s; M[1, 1] = c
            R = R @ M
        return R

    def get_frame_positions(self, frame_idx, include_ends=True):
        frame_data = self.motion_data[frame_idx]
        positions = []
        global_transforms = {}

        for node in self.nodes:
            # 局部平移 (缩放)
            local_translation = np.copy(node.offset)
            if node.channel_indices:
                start_idx = node.channel_indices[0]
                for i, ch_name in enumerate(node.channels):
                    if 'position' in ch_name:
                        val = frame_data[start_idx + i] * UNIT_SCALE
                        if ch_name == 'Xposition':
                            local_translation[0] += val
                        elif ch_name == 'Yposition':
                            local_translation[1] += val
                        elif ch_name == 'Zposition':
                            local_translation[2] += val
            
            T = np.eye(4)
            T[:3, 3] = local_translation
            
            # 旋转 (不缩放)
            R = np.eye(4)
            if node.channels:
                start_idx = node.channel_indices[0]
                R = self.compute_rotation_matrix(node.channels, frame_data, start_idx)

            local_transform = T @ R

            if node.parent:
                parent_global = global_transforms[node.parent.name]
                global_transform = parent_global @ local_transform
            else:
                global_transform = local_transform
            
            global_transforms[node.name] = global_transform

            if include_ends or not node.is_end_site:
                pos = global_transform[:3, 3]
                positions.extend(pos)

        return positions

def run_conversion(bvh_file, output_csv):
    try:
        parser = BVHParser(bvh_file)
        parser.parse()
        
        # 简单检查
        if not parser.nodes:
            print(f"警告: 文件 '{bvh_file}' 解析为空或格式不正确，跳过。")
            return

        sample_frame = parser.get_frame_positions(0)
        num_coords = len(sample_frame)
        num_joints = num_coords // 3
        
        print(f"正在处理: {bvh_file}")
        print(f"  -> 关节数: {num_joints}, 帧数: {parser.frame_count}")
        print(f"  -> 导出到: {output_csv}")

        with open(output_csv, 'w') as f:
            for i in range(parser.frame_count):
                # 直接获取原始 Y-up 坐标 (已经缩放到米)
                coords = parser.get_frame_positions(i)
                line = ",".join([f"{val:.6f}" for val in coords])
                f.write(line + "\n")
        
        print(f"  -> 完成。\n")
        
    except Exception as e:
        print(f"错误: 处理文件 '{bvh_file}' 时失败: {e}\n")

if __name__ == "__main__":
    # 使用 glob 查找当前目录下所有 .bvh 文件
    bvh_files = glob.glob("*.bvh")

    if not bvh_files:
        print("当前目录下没有找到任何 .bvh 文件。")
    else:
        print(f"找到 {len(bvh_files)} 个 BVH 文件，准备开始批量转换...\n")
        for bvh_file in bvh_files:
            # 生成对应的 csv 文件名 (例如 dog.bvh -> dog.csv)
            # os.path.splitext 负责分离文件名和后缀
            file_base_name = os.path.splitext(bvh_file)[0]
            output_csv = f"../labrador_csv/{file_base_name}.csv"
            
            run_conversion(bvh_file, output_csv)
            
        print("所有文件处理完毕。")