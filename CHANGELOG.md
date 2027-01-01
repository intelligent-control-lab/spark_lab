# SPARK Lab changes

## 1.0.0 - 2026-12-31

First independent release of SPARK Lab. The optional `g1` extra targets
SPARK 3.0.0 for simulation and trajectory recording.

- Split training and export into an independent Python package. The base
  import and pretrained checkpoint verification use the standard library.
- Added CPU PPO, actor distillation, checkpoint recovery and ONNX export
  with numerical checks. The G1 recipes cover terrain, whole-body tracking,
  recovery, standing, walking and projectile avoidance.
- The CUDA preflight checks a matrix product on the selected training GPU
  and reports device or computation errors before training starts.
- Included the G1 walking and avoidance training checkpoints, their
  provenance and checksums. Runtime ONNX actors remain in SPARK.
- Added the policy-conditioned λ trainer and an optional `safety` extra.
  Missing labels terminate only the affected output's sampled horizon.
  The original shared contact trainer and export format remain available.
- Added release checks for the source archive, standalone wheel, CPU
  training and compatibility with the SPARK runtime.
