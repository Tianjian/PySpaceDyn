"""
测试展开动画修复是否正确加载
"""
import sys
import numpy as np

# 确保使用修改后的代码
if '/home/toby/Code/PySpaceDyn' not in sys.path:
    sys.path.insert(0, '/home/toby/Code/PySpaceDyn')

from spacedyn.mujoco import SolarDeploymentAnimator
import inspect

# 检查源代码中是否包含修复
def check_fix():
    """检查修复是否正确应用"""

    # 获取 _animate_simultaneous_deployment 源代码
    source = inspect.getsource(SolarDeploymentAnimator._animate_simultaneous_deployment)

    print("=" * 60)
    print("检查修复代码:")
    print("=" * 60)

    # 检查关键修复点
    checks = {
        "使用 qpos_idx": "qpos_idx = self.model.jnt_qposadr[j]" in source,
        "识别 deployment": "'deployment' in joint_name.lower()" in source,
        "识别 hinge": "'hinge' in joint_name.lower()" in source,
        "hinge 展开到 0°": "(1 - smooth_progress) * np.pi" in source,
    }

    for check_name, result in checks.items():
        status = "✓" if result else "✗"
        print(f"{status} {check_name}: {'通过' if result else '失败'}")

    # 检查 sequential deployment 同样有修复
    source_seq = inspect.getsource(SolarDeploymentAnimator._animate_sequential_deployment)
    checks_seq = {
        "sequential 使用 qpos_idx": "qpos_idx = self.model.jnt_qposadr[j]" in source_seq,
        "sequential 区分关节": "'deployment' in joint_name.lower()" in source_seq and "'hinge' in joint_name.lower()" in source_seq,
        "sequential hinge 展开": "(1 - smooth_progress) * np.pi" in source_seq,
    }

    print("\nSequential Deployment 检查:")
    for check_name, result in checks_seq.items():
        status = "✓" if result else "✗"
        print(f"{status} {check_name}: {'通过' if result else '失败'}")

    all_passed = all(checks.values()) and all(checks_seq.values())

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ 所有检查通过！修复已正确应用。")
    else:
        print("✗ 部分检查失败，请确认代码修改。")
    print("=" * 60)

    # 打印部分源代码供确认
    print("\n_simultaneous_deployment 核心代码:")
    print("-" * 60)
    for line in source.split('\n'):
        if 'deployment' in line.lower() or 'hinge' in line.lower() or 'qpos_idx' in line:
            print(line.strip())

if __name__ == '__main__':
    check_fix()
