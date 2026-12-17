# Frozen Asset Provenance

## Locomotion Source

- Repository: g1-rl-locomotion
- Source commit: c4ed0b92099917a0fe6d97010464bac757f5c34e
- Policy: BaselineV2
- Seed: 42
- Configured maximum iterations: 3500
- Final checkpoint index: not verified
- Number of environments: 4096

## Robot

- Unitree G1 29-DoF
- MuJoCo: 3.3.6
- Physics timestep: 0.002 s
- Policy timestep: 0.02 s
- Joint limit comparison: 29/29 matched

## Motion Retargeting

- GMR commit: 25f56db79ac411258b377b6d4ccba0c8ff3372ac
- Source dataset: LAFAN1
- Reference frequency: 50 Hz

## Known Constraints

- BaselineV2 survives the nominal zero-command test for 10 s.
- Static standing has not been established.
- Rubber hand links have no independent collision geometry.
- Full cross-engine collision equivalence is not yet established.
- URDF mesh dependencies and redistribution terms remain to be verified.
