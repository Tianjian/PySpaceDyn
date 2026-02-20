import numpy as np

# 参数
hub_r = 0.06
l1 = 0.30
l2 = 0.30
l3 = 0.30
n_ribs = 6

# 关节角度（最大值，锁止位置）
theta1 = 3.0 - 1.5  # Hinge1: 1.5 rad = 86°
theta2 = 6.5 - 1.5  # Hinge2: 5.0 rad = 286°
theta3 = 6.5 - 1.5  # Hinge3: 5.0 rad = 286°

print(f'Joint angles at lock position:')
print(f'  Hinge1: {theta1:.4f} rad = {np.degrees(theta1):.1f}°')
print(f'  Hinge2: {theta2:.4f} rad = {np.degrees(theta2):.1f}°')
print(f'  Hinge3: {theta3:.4f} rad = {np.degrees(theta3):.1f}°')
print()

def rot_y(angle):
    '''绕Y轴旋转矩阵（右手法则）'''
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

def rot_y_neg(angle):
    '''绕-Y轴旋转矩阵'''
    return rot_y(-angle)

# 初始 Link 方向（单位向量）
v1_init = np.array([0, 0, 1])  # Link1: +Z
v2_init = np.array([0, 0, -1]) # Link2: -Z
v3_init = np.array([0, 0, 1])  # Link3: +Z

# Hinge1: -Y 轴旋转 theta1
v1 = rot_y_neg(theta1) @ v1_init
print(f'Link1 direction after Hinge1: [{v1[0]:.4f}, {v1[1]:.4f}, {v1[2]:.4f}]')

# Hinge2: +Y 轴旋转 theta2
v2 = rot_y(theta2) @ v2_init
print(f'Link2 direction after Hinge2: [{v2[0]:.4f}, {v2[1]:.4f}, {v2[2]:.4f}]')

# Hinge3: -Y 轴旋转 theta3
v3 = rot_y_neg(theta3) @ v3_init
print(f'Link3 direction after Hinge3: [{v3[0]:.4f}, {v3[1]:.4f}, {v3[2]:.4f}]')
print()

# 计算每个 rib 末端位置
endpoints = []
for i in range(n_ribs):
    phi = 2 * np.pi * i / n_ribs
    
    rot_z = np.array([
        [np.cos(phi), -np.sin(phi), 0],
        [np.sin(phi), np.cos(phi), 0],
        [0, 0, 1]
    ])
    
    pos1 = rot_z @ (l1 * v1)
    pos2 = pos1 + rot_z @ (l2 * v2)
    pos3 = pos2 + rot_z @ (l3 * v3)
    
    pos_end = pos3
    endpoints.append(pos_end)
    
    print(f'Rib {i}: φ={np.degrees(phi):.1f}°, endpoint=([{pos_end[0]:.4f}, {pos_end[1]:.4f}, {pos_end[2]:.4f}])')

endpoints = np.array(endpoints)

print()
print('Endpoint analysis:')
print(f'X range: [{np.min(endpoints[:,0]):.4f}, {np.max(endpoints[:,0]):.4f}]')
print(f'Y range: [{np.min(endpoints[:,1]):.4f}, {np.max(endpoints[:,1]):.4f}]')
print(f'Z range: [{np.min(endpoints[:,2]):.4f}, {np.max(endpoints[:,2]):.4f}]')

distances = np.linalg.norm(endpoints, axis=1)
print(f'Distances from center: {distances}')
print(f'Min distance: {np.min(distances):.4f} m')
print(f'Max distance: {np.max(distances):.4f} m')
print(f'Mean distance: {np.mean(distances):.4f} m')

max_diff = np.max(distances) - np.min(distances)
print(f'Max difference: {max_diff:.4f} m')

if max_diff < 0.01:
    print('✓ Endpoints are on a perfect circle!')
    diameter = 2 * np.mean(distances)
    print(f'Circle diameter: {diameter:.4f} m = {diameter*100:.1f} cm')
else:
    print(f'✗ Endpoints are NOT on a perfect circle (max diff: {max_diff:.4f} m)')
