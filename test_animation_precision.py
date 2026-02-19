"""
测试动画计算的精度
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
print("测试动画计算的精度")
print("=" * 80)

# 模拟完整动画
fps = 30
duration = 15.0
num_frames = int(duration * fps)
target_angle = np.pi / 2  # 展开到 90°

print(f"\n参数: duration={duration}s, fps={fps}, frames={num_frames}")
print(f"Deployment 目标角度: {np.degrees(target_angle):.1f}°")

# 模拟最后一帧（progress = 1.0）
print("\n模拟最后一帧 (progress = 1.0):")
print("-" * 80)

progress = 1.0
smooth_progress = progress * progress * (3 - 2 * progress)  # S-curve = 1.0

print(f"progress = {progress}")
print(f"smooth_progress = {smooth_progress}")

# 应用动画逻辑
for side in ['left', 'right']:
    for j in wing_indices[side]:
        qpos_idx = model.jnt_qposadr[j]
        joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

        if 'deployment' in joint_name.lower():
            # Deployment: 0° → target_angle
            calc_val = smooth_progress * target_angle
            data.qpos[qpos_idx] = calc_val
            print(f"\n{joint_name}:")
            print(f"  计算值: {calc_val:.15f} rad = {np.degrees(calc_val):.10f}°")
            print(f"  期望值: {target_angle:.15f} rad = {np.degrees(target_angle):.10f}°")
            print(f"  差值: {abs(calc_val - target_angle):.2e}")
        elif 'hinge' in joint_name.lower():
            # Hinge: 根据范围确定方向
            joint_idx = j
            if model.jnt_limited[joint_idx]:
                jnt_range = model.jnt_range[joint_idx]
                max_val = jnt_range[1]
                if max_val > 0:
                    # Positive range [0, π]: start at π, go to 0
                    calc_val = (1 - smooth_progress) * np.pi
                else:
                    # Negative range [-π, 0]: start at -π, go to 0
                    calc_val = (1 - smooth_progress) * (-np.pi)

                data.qpos[qpos_idx] = calc_val

                print(f"\n{joint_name}:")
                print(f"  范围: [{np.degrees(jnt_range[0]):.1f}°, {np.degrees(jnt_range[1]):.1f}°]")
                print(f"  计算值: {calc_val:.15f} rad = {np.degrees(calc_val):.10f}°")
                print(f"  期望值: 0.0 rad = 0.0°")
                print(f"  差值: {abs(calc_val):.2e}")
                print(f"  是否在范围内: {jnt_range[0] - 1e-6 <= calc_val <= jnt_range[1] + 1e-6}")

mujoco.mj_forward(model, data)

print("\n" + "=" * 80)
print("最终关节角度 (mj_forward 后):")
print("=" * 80)

for side in ['left', 'right']:
    for j in wing_indices[side]:
        qpos_idx = model.jnt_qposadr[j]
        joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
        angle = data.qpos[qpos_idx]
        angle_deg = np.degrees(angle)

        joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
        print(f"{joint_name:<40} {angle_deg:>12.6f}° ({joint_type})")

        # 检查是否是"完全展开"
        if joint_type == "hinge":
            if abs(angle_deg) > 0.1:
                print(f"  ⚠️  警告: Hinge 没有完全展开到 0°! (偏差 {abs(angle_deg):.3f}°)")
        elif joint_type == "deployment":
            target_deg = np.degrees(target_angle)
            if abs(angle_deg - target_deg) > 0.1:
                print(f"  ⚠️  警告: Deployment 没有到达目标角度! (偏差 {abs(angle_deg - target_deg):.3f}°)")

print("\n" + "=" * 80)
