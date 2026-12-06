"""Differentiable Physics Steering (`demotic.steer`) for Diffusion, SMC/Feynman-Kac & Hallucination Loops.

Moves Demotic from post-hoc filtering into the generative sampling loop itself: exposes GPU-native,
batched ``[B, N, 3]`` PyTorch autograd biophysical potentials (clash, interface/epitope contact,
differentiable buried-unsatisfied-polar dBUNS surrogate, and differentiable 3D hydrophobic SAP)
with exact clipped coordinate gradients and Feynman-Kac / SMC log-weights.
"""

from .kinematics import (
    BackboneKinematicsMetrics,
    BackboneKinematicsProjector,
    KinematicsProjectionReport,
    check_backbone_kinematics,
    project_atom_array_backbone,
    project_pose_backbone,
)
from .steering import (
    GradientPrecisionReport,
    PhysicsSteeringGuide,
    SteeredPoseReport,
    SteeringStepReport,
    SteeringWeights,
    certify_steering_gradient_precision,
    differentiable_buns_loss,
    differentiable_clash_loss,
    differentiable_interface_contact_loss,
    differentiable_sap_loss,
)

__all__ = [
    "BackboneKinematicsMetrics",
    "BackboneKinematicsProjector",
    "GradientPrecisionReport",
    "KinematicsProjectionReport",
    "PhysicsSteeringGuide",
    "SteeredPoseReport",
    "SteeringStepReport",
    "SteeringWeights",
    "certify_steering_gradient_precision",
    "check_backbone_kinematics",
    "differentiable_buns_loss",
    "differentiable_clash_loss",
    "differentiable_interface_contact_loss",
    "differentiable_sap_loss",
    "project_atom_array_backbone",
    "project_pose_backbone",
]
