"""
测试所有关节的初始状态和动力配置
"""
import sys
sys.path.insert(0, '/home/toby/Code/PySpaceDyn')

import numpy as np
import mujoco
from spacedyn.models import SolarWingConfig, create_simple_solar_satellite
from spacedyn.mujoco import create_mujoco_model_from_satellite

# 创建卫星
satellite = create_simple_solar_satellite(
    body_mass=150.0,
    has_left_wing=True,
    has_right_wing=True
)

# 构建 MuJoCo 模型
model, data = create_mujoco_model_from_satellite(satellite)

print("=" * 80)
print("关节初始状态检查")
print("=" * 80)

# 检查所有关节
print("\n所有关节初始状态:")
print("-" * 80)
print(f"{'关节名称':<40} {'类型':<12} {'角度(°)':<10} {'qpos_idx':<10} {'JointIdx':<10}")
print("-" * 80)

wing_joints = []
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    qpos_idx = model.jnt_qposadr[i]
    angle = data.qpos[qpos_idx]
    angle_deg = np.degrees(angle)

    if 'solar_wing' in joint_name.lower():
        wing_joints.append((i, joint_name, qpos_idx, angle_deg))
        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
        print(f"{joint_name:<40} {joint_type:<12} {angle_deg:>8.1f}   {qpos_idx:>8}   {i:>8}")

print("\n" + "=" * 80)
print("Actuator 配置检查")
print("=" * 80)

# 检查所有 actuators
print(f"\nActuator 数量: {model.nu}")
print(f"{'Actuator ID':<12} {'关节名称':<40} {'gear':<10}")
print("-" * 80)

for i in range(model.nu):
    actuator_id = model.actuator_trnid[i][0]  # joint ID this actuator controls
    if actuator_id >= 0:
        joint_name = model.names[model.name_jntadr[actuator_id]:].split(b'\x00')[0].decode('utf-8')
        gear = float(model.actuator_gear[i][0]) if isinstance(model.actuator_gear[i], np.ndarray) else float(model.actuator_gear[i])
        print(f"{i:<12} {joint_name:<40} {gear:>8.2f}")
    else:
        print(f"{i:<12} {'N/A':<40} {'N/A':>8}")

print("\n" + "=" * 80)
print("验证关节和actuator的对应关系")
print("=" * 80)

# 检查每个 wing 关节是否都有对应的 actuator
print("\n关节 - Actuator 映射:")
print("-" * 80)

for joint_idx, joint_name, qpos_idx, angle_deg in wing_joints:
    # 查找控制这个关节的 actuator
    actuator_found = False
    for i in range(model.nu):
        actuator_id = model.actuator_trnid[i][0]
        if actuator_id == joint_idx:
            gear = float(model.actuator_gear[i][0]) if isinstance(model.actuator_gear[i], np.ndarray) else float(model.actuator_gear[i])
            print(f"✓ {joint_name} -> Actuator {i} (gear={gear:.2f})")
            actuator_found = True
            break

    if not actuator_found:
        print(f"✗ {joint_name} -> 无 actuator (可能需要手动控制)")

print("\n" + "=" * 80)
print("检查关节范围限制")
print("=" * 80)

print(f"\n{'关节名称':<40} {'范围(°)':<30}")
print("-" * 80)

for i, joint_name, qpos_idx, angle_deg in wing_joints:
    joint_id = i
    jnt_limit = model.jnt_limited[joint_id]
    if jnt_limit:
        jnt_range = model.jnt_range[joint_id]
        min_deg = np.degrees(jnt_range[0])
        max_deg = np.degrees(jnt_range[1])
        in_range = min_deg <= angle_deg <= max_deg
        status = "✓" if in_range else "✗"
        print(f"{status} {joint_name:<40} [{min_deg:>6.1f}, {max_deg:>6.1f}] (当前: {angle_deg:.1f})")
    else:
        print(f"  {joint_name:<40} 无限制 (当前: {angle_deg:.1f})")

print("\n" + "=" * 80)
