import sys

def print_bvh_structure(filename):
    with open(filename, 'r') as f:
        # 只读取 MOTION 之前的部分 (Hierarchy)
        content = f.read().split('MOTION')[0]

    lines = content.splitlines()
    
    joint_index = 0
    stack = [] # 用于记录父节点，给 End Site 命名

    print(f"{'索引 (Index)':<12} | {'关节名称 (Joint Name)'}")
    print("-" * 40)

    for line in lines:
        parts = line.strip().split()
        if not parts: continue
        
        token = parts[0]

        # 1. 处理普通关节 (ROOT / JOINT)
        if token in ['ROOT', 'JOINT']:
            name = parts[1]
            print(f"{joint_index:<12} | {name}")
            stack.append(name)
            joint_index += 1

        # 2. 处理末端 (End Site)
        elif token == 'End': 
            # End Site 在 BVH 里没有名字，通常命名为 "父节点_End"
            parent = stack[-1] if stack else "Unknown"
            name = f"{parent}_End"
            print(f"{joint_index:<12} | {name}")
            joint_index += 1

        # 3. 处理层级回退
        elif token == '}':
            if stack:
                stack.pop()

if __name__ == "__main__":
    # 如果没传参数，默认读取 dog_idle_001.bvh
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'dog_idle_001.bvh'
    
    try:
        print_bvh_structure(input_file)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")