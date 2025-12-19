import sys
import glob
import os

def get_frame_duration(bvh_file):
    try:
        with open(bvh_file, 'r') as f:
            for line in f:
                # 查找以 "Frame Time:" 开头的行
                if line.strip().startswith("Frame Time:"):
                    # 提取后面的数值
                    parts = line.split(":")
                    if len(parts) >= 2:
                        frame_time = float(parts[1].strip())
                        return frame_time
        
        # 如果读完了文件还没找到
        return None
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 '{bvh_file}'")
        return None
    except Exception as e:
        print(f"读取文件 '{bvh_file}' 时发生错误: {e}")
        return None

if __name__ == "__main__":
    # 使用 glob 查找当前目录下所有 .bvh 结尾的文件
    # "*.bvh" 表示当前目录下的所有 bvh 文件
    bvh_files = glob.glob("*.bvh")
    
    if not bvh_files:
        print("警告: 当前目录下没有找到任何 .bvh 文件。")
    else:
        print(f"在当前目录找到 {len(bvh_files)} 个 BVH 文件：")
        print("-" * 60)
        print(f"{'文件名':<40} | {'FrameDuration'}")
        print("-" * 60)

        for filename in bvh_files:
            duration = get_frame_duration(filename)
            
            if duration is not None:
                # <40 表示左对齐，占40个字符宽度，用于排版整齐
                print(f"{filename:<40} | {duration}")
            else:
                print(f"{filename:<40} | [未找到 Frame Time]")