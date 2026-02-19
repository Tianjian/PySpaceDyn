#!/usr/bin/env python
"""Test far-end-first deployment strategy with delay."""

import numpy as np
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

print("=== Joint Setup ===")
print(f"Left wing joints: {len(wing_indices['left'])}")
print(f"Right wing joints: {len(wing_indices['right'])}")

# Test hinge index extraction
print("\n=== Hinge Indices ===")
for wing_side in ['left']:
    print(f"\n{wing_side.upper()} wing:")
    for j in wing_indices[wing_side]:
        jnt_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')
        hinge_idx = SolarDeploymentAnimator._extract_hinge_index(jnt_name)
        if hinge_idx >= 0:
            print(f"  {jnt_name} -> index {hinge_idx}")

# Test deployment progression with NEW strategy
print("\n=== Testing Deployment Progression (NEW: delay + speed) ===")
num_frames = 100

# Configuration
hinge_config = [
    {'index': 0, 'delay': 0.4, 'speed': 0.8},  # hinge0: delay 40%, speed 0.8x
    {'index': 1, 'delay': 0.2, 'speed': 1.2},  # hinge1: delay 20%, speed 1.2x
    {'index': 2, 'delay': 0.0, 'speed': 2.0},  # hinge2: delay 0%, speed 2.0x
]

for frame in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
    if frame > num_frames:
        continue
    progress = frame / num_frames

    print(f"\n--- Frame {frame} (progress={progress:.0%}) ---")

    for wing_side in ['left']:
        print(f"\n{wing_side.upper()} wing:")
        for j in wing_indices[wing_side]:
            qpos_idx = model.jnt_qposadr[j]
            jnt_name = model.names[model.name_jntadr[j]:].split(b'\x00')[0].decode('utf-8')

            if 'deployment' in jnt_name.lower():
                # Deployment joint: 0° → 90° (50% speed)
                deploy_progress = SolarDeploymentAnimator._smooth_step(progress * 0.5)
                angle = deploy_progress * np.pi / 2
                print(f"  deployment: {np.degrees(angle):.1f}° (target: 90°, speed: 0.5x)")
            elif 'hinge' in jnt_name.lower():
                hinge_idx = SolarDeploymentAnimator._extract_hinge_index(jnt_name)
                if hinge_idx >= 0 and hinge_idx < len(hinge_config):
                    config = hinge_config[hinge_idx]
                    start_delay = config['delay']
                    speed_factor = config['speed']

                    if progress > start_delay:
                        effective_progress = (progress - start_delay) / (1.0 - start_delay)
                        hinge_progress = min(1.0, effective_progress * speed_factor)
                    else:
                        hinge_progress = 0.0

                    # Get initial folded angle
                    joint_range = model.jnt_range[j]
                    initial_angle = np.pi if joint_range[1] > 0 else -np.pi
                    current_angle = (1 - SolarDeploymentAnimator._smooth_step(hinge_progress)) * initial_angle

                    status = "STARTED" if hinge_progress > 0 else "WAITING"
                    print(f"  hinge{hinge_idx}: {np.degrees(current_angle):.1f}° -> 0° [{status}] (delay: {start_delay:.0%}, speed: {speed_factor:.1f}x)")

print("\n=== Expected Unfolding Order ===")
print("Frame 0-40:   hinge2 (delay=0%, speed=2.0x) - FASTEST, starts IMMEDIATELY")
print("Frame 20-80:  hinge1 (delay=20%, speed=1.2x) - MEDIUM, starts at 20%")
print("Frame 40-90:  hinge0 (delay=40%, speed=0.8x) - SLOWEST, starts at 40%")
print("Frame 0-100:  deployment (speed=0.5x) - SLOWEST, unfolds entire time")
