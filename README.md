# G1 RL Whole-Body Control

Reinforcement learning for Unitree G1 29-DoF whole-body
motion tracking, fall recovery and multi-policy Sim2Sim deployment.

## Technical Roadmap

- Phase 0: Robot assets and deployment contract.
- Phase 1: Whole-body motion tracking with asymmetric PPO
  and adaptive failure sampling.
- Phase 2: Multi-contact fall recovery and policy handoff.
- Phase 3: Conditional policy distillation.

## Architecture

- Training: Isaac Lab and RSL-RL.
- Retargeting: GMR and Pinocchio.
- Deployment: C++17, MuJoCo and ONNX Runtime.
- Physics frequency: 500 Hz.
- Policy frequency: 50 Hz.

## Current Status

Phase 0: infrastructure initialization.

The locomotion controller is reused from g1-rl-locomotion.
Motion tracking and fall recovery are not yet implemented.
