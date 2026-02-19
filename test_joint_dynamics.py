"""
测试关节的阻尼和弹力配置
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
print("关节动力配置检查")
print("=" * 80)

# 检查所有 wing 关节的动力属性
print(f"\n{'关节名称':<40} {'阻尼':<12} {'范围(°)':<20} {'初始位置(°)':<15}")
print("-" * 80)

wing_joints = []
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'solar_wing' in joint_name.lower() and ('deployment' in joint_name.lower() or 'hinge' in joint_name.lower()):
        qpos_idx = model.jnt_qposadr[i]
        angle = data.qpos[qpos_idx]
        angle_deg = np.degrees(angle)
        damping = model.dof_damping[i]  # 获取阻尼系数

        wing_joints.append((i, joint_name, qpos_idx, angle_deg, damping))

        if model.jnt_limited[i]:
            jnt_range = model.jnt_range[i]
            min_deg = np.degrees(jnt_range[0])
            max_deg = np.degrees(jnt_range[1])
            range_str = f"[{min_deg:6.1f}, {max_deg:6.1f}]"
        else:
            range_str = "无限制"

        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
        print(f"{joint_name:<40} {damping:>10.2f}   {range_str:<20} {angle_deg:>8.1f}")

print("\n" + "=" * 80)
print("测试: 设置关节到 0° 并观察物理模拟的影响")
print("=" * 80)

# 保存初始状态
initial_qpos = data.qpos.copy()

# 测试 1: 设置所有关节到目标位置（完全展开）
print("\n测试 1: 设置所有关节到完全展开状态")
print("-" * 80)

for i, joint_name, qpos_idx, angle_deg, damping in wing_joints:
    if 'deployment' in joint_name.lower():
        # Deployment: 90°
        data.qpos[qpos_idx] = np.pi / 2
    elif 'hinge' in joint_name.lower():
        # Hinge: 0°
        data.qpos[qpos_idx] = 0.0

print("\n设置后的关节角度:")
for i, joint_name, qpos_idx, angle_deg, damping in wing_joints:
    joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
    print(f"  {joint_name}: {np.degrees(data.qpos[qpos_idx]):.1f}° ({joint_type})")

# 运行几个物理步进，看看阻尼的影响
print("\n运行 100 个物理步进...")
for step in range(100):
    mujoco.mj_step(model, data)

print("\n物理模拟后的关节角度 (阻尼影响):")
changed = False
for i, joint_name, qpos_idx, initial_angle, damping in wing_joints:
    final_angle = np.degrees(data.qpos[qpos_idx])
    joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
    diff = final_angle - initial_angle

    if abs(diff) > 0.1:
        changed = True
        status = "✗"
    else:
        status = "✓"

    print(f"{status} {joint_name}: {final_angle:>8.1f}° ({joint_type}), 变化: {diff:>7.2f}°, 阻尼: {damping:.2f}")

print("\n" + "=" * 80)
if changed:
    print("警告: 阻尼导致关节位置发生了变化！")
    print("建议: 减小关节阻尼或禁用阻尼进行动画")
else:
    print("关节位置稳定，阻尼不会影响直接控制")

print("=" * 80)

# 恢复初始状态
data.qpos[:] = initial_qpos[:]
mujoco.mj_forward(model, data)

# 测试 2: 测试不同的阻尼值
print("\n测试 2: 模拟不同阻尼下的关节响应")
print("-" * 80)

print("\n测试阻尼值: [0.1, 1.0, 5.0, 10.0]")
print("测试: 设置到 0° 后运行 100 步，观察偏移")
print("-" * 80)

# 选择一个 hinge 关节测试
test_joint = None
for i, joint_name, qpos_idx, angle_deg, damping in wing_joints:
    if 'hinge' in joint_name.lower() and '0_1' in joint_name:
        test_joint = (i, joint_name, qpos_idx)
        break

if test_joint:
    i, joint_name, qpos_idx = test_joint

    for test_damping in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]:
        # 设置关节到 0°
        data.qpos[qpos_idx] = 0.0
        mujoco.mj_forward(model, data)

        # 临时修改阻尼
        dof_idx = model.jnt_dofadr[i]
        original_damping = model.dof_damping[dof_idx]
        model.dof_damping[dof_idx] = test_damping

        # 运行物理步进
        for step in range(100):
            mujoco.mj_step(model, data)

        # 检查偏移
        final_angle = np.degrees(data.qpos[qpos_idx])
        diff = abs(final_angle)

        print(f"阻尼 {test_damping:>6.1f}: {final_angle:>8.4f}° (偏移: {diff:>6.4f}°)")

        # 恢复阻尼
        model.dof_damping[dof_idx] = original_damping

print("\n" + "=" * 80)
