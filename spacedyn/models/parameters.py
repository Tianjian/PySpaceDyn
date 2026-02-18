"""Parameter definitions for SpaceDyn models."""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class LinkParameters:
    """Link parameters for a single link.

    Attributes:
        mass: Mass of the link [kg]
        inertia: 3x3 inertia tensor [kg*m^2]
        center_of_mass: Center of mass position in link frame [m]
        length: Link length [m]
        name: Optional link name
    """

    mass: float
    inertia: np.ndarray
    center_of_mass: np.ndarray
    length: float
    name: Optional[str] = None

    def __post_init__(self):
        """Validate and initialize parameters."""
        if self.mass <= 0:
            raise ValueError(f"Mass must be positive, got {self.mass}")

        if self.inertia.shape != (3, 3):
            raise ValueError(f"Inertia must be 3x3, got shape {self.inertia.shape}")

        if self.center_of_mass.shape != (3,):
            raise ValueError(
                f"Center of mass must be 3-element vector, got shape {self.center_of_mass.shape}"
            )

        if self.length < 0:
            raise ValueError(f"Length must be non-negative, got {self.length}")

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "mass": self.mass,
            "inertia": self.inertia.tolist(),
            "center_of_mass": self.center_of_mass.tolist(),
            "length": self.length,
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LinkParameters":
        """Create from dictionary."""
        return cls(
            mass=data["mass"],
            inertia=np.array(data["inertia"]),
            center_of_mass=np.array(data["center_of_mass"]),
            length=data["length"],
            name=data.get("name"),
        )


@dataclass
class JointParameters:
    """Joint parameters for a single joint.

    Attributes:
        joint_type: Joint type - 'R' for revolute, 'P' for prismatic
        axis: Joint axis vector (in parent link frame)
        position: Joint position relative to parent link [m]
        limits: Tuple of (lower, upper) limits for position/angle
        name: Optional joint name
    """

    joint_type: str
    axis: np.ndarray
    position: np.ndarray
    limits: Tuple[float, float] = (-np.inf, np.inf)
    name: Optional[str] = None

    def __post_init__(self):
        """Validate and initialize parameters."""
        if self.joint_type not in ["R", "P"]:
            raise ValueError(f"Joint type must be 'R' or 'P', got {self.joint_type}")

        if self.axis.shape != (3,):
            raise ValueError(f"Axis must be 3-element vector, got shape {self.axis.shape}")

        # Normalize axis
        norm = np.linalg.norm(self.axis)
        if norm > 1e-10:
            self.axis = self.axis / norm

        if self.position.shape != (3,):
            raise ValueError(
                f"Position must be 3-element vector, got shape {self.position.shape}"
            )

        if self.limits[0] > self.limits[1]:
            raise ValueError(
                f"Lower limit {self.limits[0]} must be <= upper limit {self.limits[1]}"
            )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "joint_type": self.joint_type,
            "axis": self.axis.tolist(),
            "position": self.position.tolist(),
            "limits": list(self.limits),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "JointParameters":
        """Create from dictionary."""
        return cls(
            joint_type=data["joint_type"],
            axis=np.array(data["axis"]),
            position=np.array(data["position"]),
            limits=tuple(data["limits"]),
            name=data.get("name"),
        )


@dataclass
class ModelParameters:
    """Complete model parameters for a multi-body system.

    Attributes:
        num_links: Number of links
        link_params: List of LinkParameters for each link
        joint_params: List of JointParameters for each joint
        connectivity: Connectivity matrix (BB). BB[i] = j means link i is connected to link j
        end_effectors: List of end effector link indices (EE)
        base_params: Base body parameters
        c0: Joint positions on base frame [3 x num_joints]
        cc: Relative positions between links [3 x (num_joints+1) x (num_joints+1)]
        Qi: Initial joint orientations (RPY angles) [3 x num_joints]
        J_type: Joint type for each joint (array of 'R' or 'P')
    """

    num_links: int
    link_params: List[LinkParameters]
    joint_params: List[JointParameters]
    connectivity: np.ndarray
    end_effectors: List[int]
    base_params: LinkParameters

    # Derived arrays (computed during initialization)
    c0: np.ndarray = field(init=False)
    cc: np.ndarray = field(init=False)
    Qi: np.ndarray = field(init=False)
    J_type: np.ndarray = field(init=False)

    def __post_init__(self):
        """Compute derived arrays and validate."""
        # Convert connectivity to 0-indexed if needed
        if np.any(self.connectivity > self.num_links):
            # Assume 1-indexed, convert to 0-indexed
            self.connectivity = self.connectivity - 1

        num_joints = self.num_links

        # Initialize joint position on base frame (c0)
        self.c0 = np.zeros((3, num_joints))
        for i, joint in enumerate(self.joint_params):
            if self.connectivity[i] == -1:  # Connected to base
                self.c0[:, i] = joint.position

        # Initialize relative positions between links (cc)
        self.cc = np.zeros((3, num_joints + 1, num_joints + 1))
        for i, joint in enumerate(self.joint_params):
            parent_idx = self.connectivity[i]
            if parent_idx >= 0:
                self.cc[:, parent_idx + 1, i + 1] = joint.position
            self.cc[:, i + 1, i + 1] = self.link_params[i].center_of_mass

        # Set base center of mass
        self.cc[:, 0, 0] = self.base_params.center_of_mass

        # Initialize joint orientations (assume identity for now)
        self.Qi = np.zeros((3, num_joints))

        # Initialize joint type array
        self.J_type = np.array([j.joint_type for j in self.joint_params])

    @property
    def num_joints(self) -> int:
        """Number of joints (same as num_links)."""
        return self.num_links

    @property
    def num_q(self) -> int:
        """Number of generalized coordinates."""
        return self.num_links

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "num_links": self.num_links,
            "link_params": [lp.to_dict() for lp in self.link_params],
            "joint_params": [jp.to_dict() for jp in self.joint_params],
            "connectivity": self.connectivity.tolist(),
            "end_effectors": self.end_effectors,
            "base_params": self.base_params.to_dict(),
            "c0": self.c0.tolist(),
            "cc": self.cc.tolist(),
            "Qi": self.Qi.tolist(),
            "J_type": self.J_type.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelParameters":
        """Create from dictionary."""
        return cls(
            num_links=data["num_links"],
            link_params=[LinkParameters.from_dict(lp) for lp in data["link_params"]],
            joint_params=[JointParameters.from_dict(jp) for jp in data["joint_params"]],
            connectivity=np.array(data["connectivity"]),
            end_effectors=data["end_effectors"],
            base_params=LinkParameters.from_dict(data["base_params"]),
        )


def create_simple_2link_model() -> ModelParameters:
    """Create a simple 2-link planar robot model.

    Returns:
        ModelParameters: A 2-link robot model
    """
    # Link 1 (arm link 1)
    link1 = LinkParameters(
        mass=1.0,
        inertia=np.diag([0.01, 0.01, 0.01]),
        center_of_mass=np.array([0.5, 0, 0]),
        length=1.0,
        name="link1",
    )

    # Link 2 (arm link 2)
    link2 = LinkParameters(
        mass=0.5,
        inertia=np.diag([0.005, 0.005, 0.005]),
        center_of_mass=np.array([0.25, 0, 0]),
        length=0.5,
        name="link2",
    )

    # Joint 1 (shoulder) - connected to base
    joint1 = JointParameters(
        joint_type="R",
        axis=np.array([0, 0, 1]),
        position=np.array([0, 0, 0]),
        limits=(-np.pi, np.pi),
        name="shoulder",
    )

    # Joint 2 (elbow) - connected to link 1
    joint2 = JointParameters(
        joint_type="R",
        axis=np.array([0, 0, 1]),
        position=np.array([1.0, 0, 0]),
        limits=(-np.pi, np.pi),
        name="elbow",
    )

    # Base parameters
    base = LinkParameters(
        mass=10.0,
        inertia=np.diag([0.5, 0.5, 0.5]),
        center_of_mass=np.array([0, 0, 0]),
        length=0.0,
        name="base",
    )

    # Connectivity: link 0 (base), link 1 connected to base (index -1),
    # link 2 connected to link 1 (index 0)
    connectivity = np.array([-1, 0])

    # End effector is link 2
    end_effectors = [1]

    return ModelParameters(
        num_links=2,
        link_params=[link1, link2],
        joint_params=[joint1, joint2],
        connectivity=connectivity,
        end_effectors=end_effectors,
        base_params=base,
    )


def create_simple_spacecraft_model() -> ModelParameters:
    """Create a simple spacecraft model for attitude control.

    Returns:
        ModelParameters: A spacecraft model
    """
    # Spacecraft body (single rigid body)
    spacecraft_body = LinkParameters(
        mass=100.0,
        inertia=np.diag([50.0, 50.0, 50.0]),
        center_of_mass=np.array([0, 0, 0]),
        length=1.0,
        name="spacecraft",
    )

    # No joints for single spacecraft
    joint_params = []
    connectivity = np.array([-1])  # Single link connected to base

    # Base parameters (virtual base for coordinate frame)
    base = LinkParameters(
        mass=1.0,
        inertia=np.eye(3) * 0.1,
        center_of_mass=np.array([0, 0, 0]),
        length=0.0,
        name="virtual_base",
    )

    return ModelParameters(
        num_links=1,
        link_params=[spacecraft_body],
        joint_params=joint_params,
        connectivity=connectivity,
        end_effectors=[],
        base_params=base,
    )


def create_free_flying_robot() -> ModelParameters:
    """Create a simple free-flying space robot model.

    Returns:
        ModelParameters: A free-flying robot model
    """
    # Base satellite body
    base = LinkParameters(
        mass=100.0,
        inertia=np.diag([50.0, 50.0, 50.0]),
        center_of_mass=np.array([0, 0, 0]),
        length=1.0,
        name="satellite_body",
    )

    # Arm link 1
    link1 = LinkParameters(
        mass=2.0,
        inertia=np.diag([0.02, 0.02, 0.02]),
        center_of_mass=np.array([0.25, 0, 0]),
        length=0.5,
        name="arm_link1",
    )

    # Arm link 2
    link2 = LinkParameters(
        mass=1.5,
        inertia=np.diag([0.01, 0.01, 0.01]),
        center_of_mass=np.array([0.2, 0, 0]),
        length=0.4,
        name="arm_link2",
    )

    # Joint 1 (shoulder on satellite)
    joint1 = JointParameters(
        joint_type="R",
        axis=np.array([0, 1, 0]),
        position=np.array([0.5, 0, 0]),
        limits=(-np.pi, np.pi),
        name="shoulder",
    )

    # Joint 2 (elbow)
    joint2 = JointParameters(
        joint_type="R",
        axis=np.array([0, 1, 0]),
        position=np.array([0.5, 0, 0]),
        limits=(-np.pi, np.pi),
        name="elbow",
    )

    # Connectivity (0-based)
    connectivity = np.array([-1, 0])

    # End effector is link 2
    end_effectors = [1]

    return ModelParameters(
        num_links=2,
        link_params=[link1, link2],
        joint_params=[joint1, joint2],
        connectivity=connectivity,
        end_effectors=end_effectors,
        base_params=base,
    )
