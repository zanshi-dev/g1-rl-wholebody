# Phase 2A-1: Recovery Collision Assets and Fall Pose Pool

## Objective

Construct reproducible, physically qualified initial
states for multi-contact humanoid recovery training.

Phase 1 v1 assets, policies and deployment code remain
unchanged.

## Recovery collision assets

The original G1 assets lack active palm collision
geometry on both hands.

Separate recovery assets add bilateral palm collision
meshes without changing the original assets.

- 30 moving bodies audited.
- 39 collision geometries numerically matched.
- Bilateral isolated palm-floor contact verified.
- Compiled mass, inertia and selected dynamics
  parameters unchanged.
- Original and recovery total mass: 35.112142 kg.
- Deterministic recovery asset generation verified.

The recovery URDF is generated locally from the
original verified URDF.

These checks do not establish identical PhysX and
MuJoCo cooked collision geometry.

## Pose generation

- Simulator: MuJoCo 3.3.6.
- Physics frequency: 500 Hz.
- Passive free-fall and settling.
- Posture-conditioned initial joint proposals.
- No active recovery controller during collection.
- No post-settlement joint clipping.

Four posture classes:

- Supine
- Prone
- Left side
- Right side

Train pool: 1000 samples, 250 per class, seed 42.
Test pool: 400 samples, 100 per class, seed 9001.

The test pool is reserved for final evaluation and
must not be used for reward tuning, curriculum design,
policy training or checkpoint selection.

Both pools are independent samples from the same
generation mechanism, not out-of-distribution data.

## Sampling improvement

Pilot V1:
- 22/40 accepted.
- Acceptance rate: 2.83%.

Pilot V2:
- 40/40 accepted.
- Acceptance rate: 24.84%.

Formal collection:
- 1400/1400 accepted.
- 5864 total attempts.
- Acceptance rate: 23.87%.
- CPU wall time: approximately 19.64 minutes.
- GPU consumption: zero.

## Qualification

Static initial-state validity:
- 1400/1400 passed.
- Zero hard joint-limit violations.
- Zero within-pool near-duplicate pairs.
- Zero cross-pool near-duplicate pairs.

One-second zero-velocity passive replay:
- 1400/1400 passed the defined dynamic safety criteria.
- Maximum penetration: approximately 1.967 mm.
- Maximum pelvis height change: approximately 11.812 mm.
- Minimum target gravity alignment: approximately 0.8726.

Original strict passive-equilibrium criteria:
- 1116/1400 passed.
- 284/1400 failed.
- Pass rate: 79.71%.

The original strict reset audit remains BLOCKED.

The final qualification distinguishes mandatory
initial-state validity and dynamic reset safety from
diagnostic passive-equilibrium quality.

This is an explicitly revised acceptance contract,
not a successful rerun of the original strict gate.

No samples were removed or modified.

## Known limitations

- Side-lying states have lower effective covariance
  rank than supine and prone states.
- Passive equilibrium is not guaranteed for all states.
- Pose proposals are posture-conditioned and do not
  represent an empirical distribution of real falls.
- Isolated palm contact does not demonstrate successful
  load-bearing recovery.
- Local MuJoCo qualification does not establish
  real-robot safety or PhysX reset compatibility.

## Remaining gate

Isaac Lab Gate 0 must verify:

- Explicit recovery URDF selection.
- Recovery-only cylinder conversion configuration.
- Palm collision and contact sensing.
- Joint-order and reset-state mapping.
- PhysX penetration and reset transient behavior.

No policy training is performed in Step 2A-1.

## Evidence

See data/fall_poses/:

- collision_audit_v1_baseline.json
- collision_audit.json
- collision_verification.json
- train_pool_v1.audit.json
- test_pool_v1.audit.json
- pose_pool_static_audit.json
- pose_pool_reset_audit.json
- pose_pool_audit.json

The original strict reset report is retained as
negative evidence.
