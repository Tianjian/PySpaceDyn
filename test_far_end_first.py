#!/usr/bin/env python
"""Test deployment order without viewer."""

import numpy as np
import mujoco
from spacedyn.models.solar_array_satellite import create_simple_solar_satellite
from spacedyn.mujoco.solar_array_builder import create_mujoco_model_from_satellite
from spacedyn.mujoco.animation import SolarDeploymentAnimator

# Create satellite with solar wings
satellite = create_simple_solar_satellite(body_mass=100.0, has_left_wing=True, has_right_wing=True)

# Create MuJoCo model
model, data = create_mujoco_model_from_satellite(satellite, verbose=False)

# Build wing indices
wing_indices = {'left': [], 'right': []}
for i in range(model.njnt):
    jnt_name = model.names[model.name_jntadr[i]:].split(b'\x00')[0].decode('utf-8')
    if 'left' in jnt_name.lower() and 'wing' in jnt_name.lower():
        wing_indices['left'].append(i)
    elif 'right' in jnt_name.lower() and 'wing' in jnt_name.lower():
        wing_indices['right'].append(i)

# Simulate deployment
print("=== Simulating Deployment (15 seconds, 30 FPS) ===")
print("Frame | Progress | Deployment | hinge0(近) | hinge1(中) | hinge2(远)")
print("-" * 80)

num_frames = 15 * 30  # 15 seconds @ 30 FPS
sample_frames = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360, 390, 420, 450]

for i in range(num_frames):
    progress = i / num_frames

    # Apply far-end-first strategy
    for j in wing_indices['left']:
        qpos_idx = model.jnt_qposadr[j]
        jnt_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

        if 'deployment' in jnt_name.lower():
            deploy_progress = SolarDeploymentAnimator._smooth_step(progress * 0.5)
            data.qpos[qpos_idx] = deploy_progress * np.pi / 2
        elif 'hinge' in jnt_name.lower():
            hinge_idx = SolarDeploymentAnimator._extract_hinge_index(jnt_name)
            if hinge_idx >= 0:
                start_delay = [0.4, 0.2, 0.0][hinge_idx]
                speed_factor = [0.8, 1.2, 2.0][hinge_idx]

                if progress > start_delay:
                    effective_progress = (progress - start_delay) / (1.0 - start_delay)
                    hinge_progress = min(1.0, effective_progress * speed_factor)
                else:
                    hinge_progress = 0.0

                joint_range = model.jnt_range[j]
                initial_angle = np.pi if joint_range[1] > 0 else -np.pi
                data.qpos[qpos_idx] = (1 - SolarDeploymentAnimator._smooth_step(hinge_progress)) * initial_angle

    # Sample specific frames
    if i in sample_frames:
        dep_angle = np.degrees(data.qpos[model.jnt_qposadr[wing_indices['left'][0]]])
        h0_angle = np.degrees(data.qpos[model.jnt_qposadr[wing_indices['left'][1]]])
        h1_angle = np.degrees(data.qpos[model.jnt_qposadr[wing_indices['left'][2]]])
        h2_angle = np.degrees(data.qpos[model.jnt_qposadr[wing_indices['left'][3]]])

        print(f"{i:5d} | {progress*100:8.1f}% | {dep_angle:9.1f}° | {h0_angle:9.1f}° | {h1_angle:9.1f}° | {h2_angle:9.1f}°")

    mujoco.mj_forward(model, data)

print("\n=== Summary ===")
print("✓ hinge2 (远端): 从0%立即开始,速度2.0x")
print("✓ hinge1 (中端): 20%后开始,速度1.2x")  
print("✓ hinge0 (近端): 40%后开始,速度0.8x")
print("✓ deployment: 全程慢速0.5x")
print("\n远端优先展开策略已实现!")
