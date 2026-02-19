"""
测试太阳翼展开动画的关节轨迹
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
print("太阳翼展开动画关节轨迹测试")
print("=" * 80)

# 模拟动画参数
fps = 30
duration = 15.0
num_frames = int(duration * fps)
target_angle = np.pi / 2  # 展开到 90° (π/2)

print(f"\n参数: duration={duration}s, fps={fps}, frames={num_frames}")
print(f"Deployment 目标角度: {np.degrees(target_angle):.1f}°")

# 选择几个关键帧
test_frames = [0, int(num_frames * 0.25), int(num_frames * 0.5),
              int(num_frames * 0.75), num_frames - 1]

print(f"\n关键帧: {[np.round(f / num_frames * 100, 0) for f in test_frames]}%")

# 模拟动画
for frame_num in test_frames:
    progress = frame_num / num_frames
    smooth_progress = progress * progress * (3 - 2 * progress)  # S-curve

    # 应用动画逻辑
    for side in ['left', 'right']:
        for j in wing_indices[side]:
            qpos_idx = model.jnt_qposadr[j]
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

            if 'deployment' in joint_name.lower():
                # Deployment: 0° → target_angle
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

    # 打印状态
    print(f"\nFrame {frame_num} (progress = {progress*100:.0f}%):")
    print("-" * 80)

    for side in ['left', 'right']:
        print(f"{side.capitalize()} wing:")
        for j in wing_indices[side]:
            qpos_idx = model.jnt_qposadr[j]
            joint_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
            angle = data.qpos[qpos_idx]
            angle_deg = np.degrees(angle)

            joint_type = "deployment" if "deployment" in joint_name.lower() else "hinge"
            print(f"  {joint_name:<40} {angle_deg:>8.1f}° ({joint_type})")

print("\n" + "=" * 80)
print("预期行为:")
print("  - deployment 关节: 0° → 90°")
print("  - hinge 关节 (偶数): 180° → 0°")
print("  - hinge 关节 (奇数): -180° → 0°")
print("  - 最终状态: 所有 hinge 在 0°, deployment 在 90°")
print("=" * 80)
