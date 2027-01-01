# SPARK Isaac locomotion training

Scope: train the built-in 29-DoF G1 for velocity tracking (`push`) and physical
ball avoidance (`avoid`), without importing either Lambda repository or
downloading a released actor. This extends the existing SPARK tensor backend;
RSL-RL remains the PPO implementation. The 37-action paper tasks and hardware
deployment are outside this change.

1. **Task configuration and events:** keep the validated training recipe in
   `training/config.py` and `recipes/`. Add seeded startup friction/torso-mass
   randomization, bounded command curriculum, configurable standing probability,
   and ball warm-up. Sample launches on the training device. Keep noisy actor
   and privileged critic histories, named-joint control, and explicit timeouts.
2. **Training lifecycle:** keep reusable PPO, fitting and export in optional
   `spark_lab`; G1-specific assembly and configuration stay in this workflow.
   Save the resolved recipe and source/asset identities,
   checkpoint task curriculum state, check resume compatibility, and export an
   ONNX actor plus the deployment configuration. Include GPU/dependency preflight
   before launching Isaac. Smoke and normal recipes must be distinguishable.
3. **Evaluation and deployment:** evaluate exported policies through the normal
   SPARK environment in Isaac or MuJoCo. Save trajectories and velocity/fall
   metrics. Custom policy execution must not resolve/download released actors.
4. **Validation:** CPU tests cover curriculum, resets, warm-up, randomization
   writes, PPO updates/checkpoint resume/export, and deployment contracts.
   Run a bounded Isaac integration test when CUDA is available, then a longer
   multi-seed learning experiment before claiming trained-policy quality.

The original recipes are read-only references: Unitree RL Lab's 29-DoF velocity
task and the research repository's 29-DoF forward/backward avoidance extension.
The SPARK robot/PhysX plant is intentionally different. Implementing a usable
training path does not establish exact learning parity with those recipes.

SPARK supplies the simulator, contact feedback, state resets and runtime
actors in `spark_policy`. Lab holds the [training checkpoints](pretrained/README.md)
and recipes. Check the built-in URDF's separate toe and heel links when
grouping foot contacts. See the [training guide](TRAINING.md) for current
setup and [validation record](VALIDATION.md) for historical results.
