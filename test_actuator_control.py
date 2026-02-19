"""
测试 actuator 对关节位置的影响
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
print("测试 Actuator 对关节位置的影响")
print("=" * 80)

print(f"\nActuator 数量: {model.nu}")
print(f"Ctrl 数量: {len(data.ctrl)}")
print(f"\n初始 ctrl 值: {data.ctrl}")

# 获取 wing 关节
wing_joints = []
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'solar_wing' in joint_name.lower() and ('deployment' in joint_name.lower() or 'hinge' in joint_name.lower()):
        qpos_idx = model.jnt_qposadr[i]
        wing_joints.append((i, joint_name, qpos_idx))

# 测试 1: 设置关节位置，但不禁用 actuator
print("\n" + "=" * 80)
print("测试 1: 设置关节位置，Actuator 保持默认 (ctrl=0)")
print("=" * 80)

for i, joint_name, qpos_idx in wing_joints:
    if 'deployment' in joint_name.lower():
        data.qpos[qpos_idx] = np.pi / 2
    elif 'hinge' in joint_name.lower():
        data.qpos[qpos_idx] = 0.0

print("\n设置后的关节角度:")
for i, joint_name, qpos_idx in wing_joints:
    angle_deg = np.degrees(data.qpos[qpos_idx])
    print(f"  {joint_name}: {angle_deg:.1f}°")

# 使用 mj_forward (仅运动学)
mujoco.mj_forward(model, data)

print("\nmj_forward 后的关节角度:")
for i, joint_name, qpos_idx in wing_joints:
    angle_deg = np.degrees(data.qpos[qpos_idx])
    print(f"  {joint_name}: {angle_deg:.1f}°")

# 测试 2: 设置关节位置并禁用 actuator 控制
print("\n" + "=" * 80)
print("测试 2: 设置关节位置，Actuator ctrl 设为 0 (禁用)")
print("=" * 80)

data.ctrl[:] = 0.0  # 禁用所有 actuator

for i, joint_name, qpos_idx in wing_joints:
    if 'deployment' in joint_name.lower():
        data.qpos[qpos_idx] = np.pi / 2
    elif 'hinge' in joint_name.lower():
        data.qpos[qpos_idx] = 0.0

mujoco.mj_forward(model, data)

print("\n禁用 actuator 后的关节角度:")
for i, joint_name, qpos_idx in wing_joints:
    angle_deg = np.degrees(data.qpos[qpos_idx])
    print(f"  {joint_name}: {angle_deg:.1f}°")

# 测试 3: 检查是否有 body 之间的碰撞
print("\n" + "=" * 80)
print("测试 3: 检查碰撞")
print("=" * 80)

print(f"\n碰撞体数量: {model.ngeom}")
print(f"碰撞对数量: {model.npair}")

# 检查是否有碰撞检测启用
contacts = data.contact
print(f"\n接触数量: {len(contacts)}")

for i in range(min(10, len(contacts))):
    contact = contacts[i]
    print(f"  Contact {i}: dist={contact.dist:.6f}")

# 测试 4: 测试关节限制的影响
print("\n" + "=" * 80)
print("测试 4: 测试关节限制的影响")
print("=" * 80)

# 尝试设置一个超出范围的值
test_joint_idx = wing_joints[2][0]  # hinge0_1
test_joint_name = wing_joints[2][1]
test_qpos_idx = wing_joints[2][2]

print(f"\n测试关节: {test_joint_name}")
print(f"关节范围: [{np.degrees(model.jnt_range[test_joint_idx][0]):.1f}°, {np.degrees(model.jnt_range[test_joint_idx][1]):.1f}°]")

# 设置不同的值
test_values = [0.0, 0.1, 0.5, np.pi/2, np.pi]
for val in test_values:
    data.qpos[test_qpos_idx] = val
    mujoco.mj_forward(model, data)
    actual_val = data.qpos[test_qpos_idx]
    print(f"  设置 {np.degrees(val):>7.1f}° -> 实际 {np.degrees(actual_val):>7.1f}°")

print("\n" + "=" * 80)
