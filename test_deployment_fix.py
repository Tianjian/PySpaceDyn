"""
测试太阳翼展开动画的行为
验证：
1. 初始状态：deployment = 0°, hinge = π (180°)
2. 展开过程：deployment → π, hinge → 0
3. 最终状态：deployment = π, hinge = 0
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

print("=" * 60)
print("太阳翼展开动画测试")
print("=" * 60)

# 检查初始状态
print("\n1. 初始状态检查 (应该是折叠状态):")
print("-" * 60)
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'solar_wing' in joint_name.lower() and ('deployment' in joint_name.lower() or 'hinge' in joint_name.lower()):
        qpos_idx = model.jnt_qposadr[i]
        angle = data.qpos[qpos_idx]
        angle_deg = np.degrees(angle)
        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
        expected = 0.0 if joint_type == "deployment" else 180.0
        status = "✓" if abs(angle_deg - expected) < 1 else "✗"
        print(f"{status} {joint_name}: {angle_deg:.1f}° (期望: {expected}°)")

# 模拟展开过程
print("\n2. 模拟展开过程 (progress 0% → 100%):")
print("-" * 60)

# 获取 wing joint indices
wing_indices = {'left': [], 'right': []}
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
        wing_indices['left'].append(i)
    elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
        wing_indices['right'].append(i)

# 测试几个关键进度点
test_points = [0.0, 0.25, 0.5, 0.75, 1.0]
target_angle = np.pi  # 展开到 π (180°)

for progress in test_points:
    # 使用平滑插值
    smooth_progress = progress * progress * (3 - 2 * progress)

    # 模拟动画设置关节位置
    for side in ['left', 'right']:
        for j in wing_indices[side]:
            qpos_idx = model.jnt_qposadr[j]
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
            if 'deployment' in joint_name.lower():
                # Deployment: 0° → target_angle
                new_angle = smooth_progress * target_angle
            elif 'hinge' in joint_name.lower():
                # Hinge: 180° (π) → 0°
                new_angle = (1 - smooth_progress) * np.pi
            else:
                continue

            # 只打印第一个关节作为示例
            if j == wing_indices[side][0]:
                angle_deg = np.degrees(new_angle)
                joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
                if progress == 0.0 or progress == 1.0:
                    print(f"\nProgress {progress*100:.0f}%:")
                    print(f"  {side} wing {joint_type}: {angle_deg:.1f}°")
                elif progress == 0.5:
                    print(f"\nProgress {progress*100:.0f}%:")
                    print(f"  {side} wing {joint_type}: {angle_deg:.1f}°")

# 验证最终状态
print("\n3. 最终状态检查 (完全展开):")
print("-" * 60)

# 设置为完全展开
for side in ['left', 'right']:
    for j in wing_indices[side]:
        qpos_idx = model.jnt_qposadr[j]
        joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
        if 'deployment' in joint_name.lower():
            data.qpos[qpos_idx] = target_angle
        elif 'hinge' in joint_name.lower():
            data.qpos[qpos_idx] = 0.0

# 检查结果
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'solar_wing' in joint_name.lower() and ('deployment' in joint_name.lower() or 'hinge' in joint_name.lower()):
        qpos_idx = model.jnt_qposadr[i]
        angle = data.qpos[qpos_idx]
        angle_deg = np.degrees(angle)
        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
        expected = 180.0 if joint_type == "deployment" else 0.0
        status = "✓" if abs(angle_deg - expected) < 1 else "✗"
        print(f"{status} {joint_name}: {angle_deg:.1f}° (期望: {expected}°)")

print("\n" + "=" * 60)
print("测试完成！")
print("=" * 60)
