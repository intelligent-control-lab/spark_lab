# G1 standing residuals in mjlab

Use this small training pilot to check whether a policy can observe and respond
to case 02 projectiles while the G1 tries to stand at the deck origin. The
actor adds bounded joint-position offsets to the existing standing controller.
Evaluate exported actions in ordinary SPARK MuJoCo before interpreting scores.

## Train, interrupt and resume

Start in the SPARK checkout. Follow the [mjlab environment setup](g1_mimic.md#install-mjlab-separately)
with CUDA and the Lab export extras. The pilot uses PyTorch directly and can
coexist with mjlab's RL dependency. Keep the terrain trainer's RSL environment
separate.

```bash
source ../spark_lab/.venv-mjlab/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trainer=spark_lab.locomotion.unitree_g1.train_standing
run=build/standing-smoke
options=(--mode depth --worlds 2 --quiet 1 --updates 2 --seed 30000 --output "$run")
python -m "$trainer" "${options[@]}" --stop-after 1
python -m "$trainer" "${options[@]}"
```

The first command publishes one complete iteration. The second verifies the
plan and all completed files, restores the policy, critic, Adam and RNG states,
then starts the next rollout. A third identical invocation verifies both
iterations without training. Choose a new output directory to change settings,
source, device type, dependencies or total iteration count. Incomplete staging
directories never count as completed iterations.

The last `--quiet` lanes have no releases. Within a rollout, a lane that
terminates restarts on its own next seed. Each iteration reserves a separate
block of `worlds × (horizon + 1)` seeds. Choose the held-out block above all
reserved training blocks. Join substep evidence by update, lane and episode
since episode numbering is local to the process.

## Understand the update

The default horizon is 325 decisions of 20 ms each. Four 5 ms physics
substeps retain projectile, self, forbidden ground and permitted sole
contacts independently. A floating-point training reset moves the pelvis up
one float32 unit to match the initial contact-free scalar sole placement.

The default policy samples a Gaussian in 12 raw output coordinates. SPARK
bounds these values through tanh, adds them to the nominal PD targets and
clips to the robot's position limits. PPO computes likelihood ratios in the
original sample coordinates and clips the ratio at 0.8 and 1.2. The critic
receives proprioception and four live-object slots. The exported actor uses
its deterministic mean and only the chosen observation channels.

| Mode | Actor input | Intended comparison |
| --- | --- | --- |
| `proprio` | 108 robot features | Response without exteroception |
| `privileged` | 140 features including live balls | Simulation state access |
| `depth` | 12,396 features including two depth frames and validity masks | Onboard camera with ideal simulated state estimation |
| `surround` | 49,260 features including two frames per camera and validity masks | Four synchronous torso cameras |

For the four-view check, set `--mode surround` and start in a fresh directory.
Each 64 × 48 camera uses the same 90° horizontal field of view. Rotate the
entire front mount about torso Z in the order front, left, rear and right.
All views share convolution weights. Their encoded features enter the action
head in camera order. The critic alone receives live object states in both
camera modes. The scalar MuJoCo runner reads the layout from the export.
The Isaac probe supports only the front camera for vision.

The reward encourages upright posture and penalizes drift, projectile impact,
forbidden contacts, large or abrupt corrections and training falls. A training
fall requires nine consecutive low or tilted control samples. Time limits and
the last partial episode bootstrap from the saved pre-reset critic observation.
Falls have zero bootstrap value. Neither case carries advantage estimates across
reset. These are training conventions. SPARK owns the benchmark verdict.

## Inspect and evaluate

- `plan.json` records source, device, versions, seeds and observation schema.
- `update-0002/report.json` records losses, actor change, capacity counters,
  rollout throughput and timing. Torch allocator peaks exclude direct Warp
  allocations. Capacity peaks span the life of a plant.
- `episodes.json` records the resolved inputs, launch enable flag, last tick
  and reason for each training episode. `evidence.npz` contains the masks,
  counts, actions, cut flags and reward components. Contact counts are sampled
  points. Several can belong to the same impact.
- `checkpoint.pt` restores the optimizer and both networks. `export/` holds
  the actor ONNX file, deployment configuration, validation hashes and real
  observation samples with their expected outputs.

Activate the ordinary SPARK MuJoCo environment in the same shell, then run
the exported actor and unmodified standing stack on identical inputs.

```bash
export_dir="$run/update-0002/export"
compare=example/unitree_g1/run_unitree_g1_standing_inference.py
python "$compare" --model "$export_dir" --samples "$export_dir/samples.npz" \
  --seed 1000000 1000001 --output build/standing-heldout
python "$compare" --model "$export_dir" --samples "$export_dir/samples.npz" \
  --seed 1000010 --quiet --output build/standing-quiet
```

Verify action parity, observed hits, stability and hold success separately.
Use the no-throw control to identify damage to the nominal pose. A finite
optimizer update or a successful ONNX export alone says nothing about safe
completion. Keep timing from shared compute separate from real-time claims.
