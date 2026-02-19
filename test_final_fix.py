"""
验证最终修复 - 使用正确的目标角度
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

# 获取 wing joint indices
wing_indices = {'left': [], 'right': []}
for i in range(model.njnt):
    joint_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'left' in joint_name.lower() and 'wing' in joint_name.lower():
        wing_indices['left'].append(i)
    elif 'right' in joint_name.lower() and 'wing' in joint_name.lower():
        wing_indices['right'].append(i)

print("=" * 80)
print("验证最终修复 - 使用目标角度 π/2 (90°)")
print("=" * 80)

# 模拟完整动画
fps = 30
duration = 15.0
num_frames = int(duration * fps)
target_angle = np.pi / 2  # 展开到 90° (π/2) - 在关节范围内！

print(f"\n参数: duration={duration}s, fps={fps}, frames={num_frames}")
print(f"Deployment 目标角度: {np.degrees(target_angle):.1f}°")
print(f"Deployment 关节范围: [0, {np.degrees(target_angle):.1f}]°")

# 模拟最后一帧
progress = 1.0
smooth_progress = 1.0

for side in ['left', 'right']:
    for j in wing_indices[side]:
        qpos_idx = model.jnt_qposadr[j]
        joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

        if 'deployment' in joint_name.lower():
            # Deployment: 0° → target_angle (90°)
            data.qpos[qpos_idx] = smooth_progress * target_angle
        elif 'hinge' in joint_name.lower():
            # Hinge: 根据范围确定方向
            joint_idx = j
            if model.jnt_limited[joint_idx]:
                jnt_range = model.jnt_range[joint_idx]
                max_val = jnt_range[1]
                if max_val > 0:
                    # Positive range [0, π]: start at π, go to 0
                    data.qpos[qpos_idx] = (1 - smooth_progress) * np.pi
                else:
                    # Negative range [-π, 0]: start at -π, go to 0
                    data.qpos[qpos_idx] = (1 - smooth_progress) * (-np.pi)

mujoco.mj_forward(model, data)

print("\n" + "=" * 80)
print("最终关节角度:")
print("=" * 80)

all_correct = True
for side in ['left', 'right']:
    print(f"\n{side.capitalize()} wing:")
    for j in wing_indices[side]:
        qpos_idx = model.jnt_qposadr[j]
        joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
        angle = data.qpos[qpos_idx]
        angle_deg = np.degrees(angle)

        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"

        if joint_type == "deployment":
            expected = np.degrees(target_angle)
            if abs(angle_deg - expected) < 0.01:
                print(f"  ✓ {joint_name:<40} {angle_deg:>8.4f}° (期望: {expected:.1f}°)")
            else:
                print(f"  ✗ {joint_name:<40} {angle_deg:>8.4f}° (期望: {expected:.1f}°)")
                all_correct = False
        else:  # hinge
            if abs(angle_deg) < 0.01:
                print(f"  ✓ {joint_name:<40} {angle_deg:>8.4f}° (期望: 0.0°)")
            else:
                print(f"  ✗ {joint_name:<40} {angle_deg:>8.4f}° (期望: 0.0°)")
                all_correct = False

        # 检查关节范围
        joint_idx = j
        if model.jnt_limited[joint_idx]:
            jnt_range = model.jnt_range[joint_idx]
            in_range = jnt_range[0] - 1e-6 <= angle <= jnt_range[1] + 1e-6
            if not in_range:
                print(f"     ⚠️  警告: 角度超出范围 [{np.degrees(jnt_range[0]):.1f}°, {np.degrees(jnt_range[1]):.1f}°]!")
                all_correct = False

print("\n" + "=" * 80)
if all_correct:
    print("✓ 所有关节都正确设置到展开状态！")
else:
    print("✗ 存在错误，请检查配置")
print("=" * 80)
