# FD-siMLPe / H36M implementation record

## Scope and status

This implementation is H36M-only, as requested. It implements the supplied scheme-three proposal in independent files. Original `exps/baseline_h36m/{model,mlp,config,train,test}.py`, existing checkpoints, and other dataset experiments were not edited. No formal H36M training has been launched in this task. Any values in `runs/fd_checks/` describe preflight checks, not trained prediction results.

The code root is resolved from each entry's location, independent of the project folder name. All commands below run from the project root. Activate the existing `simple_env` environment first. `--data-root` can override the default `data` folder. The adapter looks for `h36m`, then `h3.6m`, then subject directories directly under the supplied folder. This handles the existing broken `h36m` junction without modifying or deleting it.

## Architecture

```mermaid
flowchart TD
 X[Observed XYZ: B x 50 x 22 x 3] --> G[Observable forest geometry encoder]
 G --> F[Directions, angular velocities, root positions]
 F --> D[DCT / FC in / 48 temporal FC-LN residual blocks / FC out / IDCT]
 D --> U[Future driving controls]
 D --> R[Forest root displacements]
 G --> P[History scalar head: damping, coupling, preferred cosine]
 U --> I[Dissipative controlled rollout]
 P --> I
 G --> S[Initial directions and angular velocities]
 S --> I
 I --> Q[SO3 exponential direction update]
 Q --> I
 Q --> K[Fixed observed lengths and topological reconstruction]
 R --> K
 K --> Y[Future XYZ: B x H x 22 x 3]
```

Interface: `model(x_obs, horizon=H, observed_context=None)` returns `xyz`, `aux`, and reusable observed `context`. XYZ uses meters. Internal angular velocity uses rad/s and the dynamics uses `dt=0.04 s`. The flattened adapter is only at the ordinary FC backbone boundary. No outer DCT/IDCT or final all-joint residual is applied by the new training/evaluation scripts.

The original `TransMLP` is imported directly from `exps/baseline_h36m/mlp.py`. Its FC/LN/residual order and small output initialization are preserved. Ordinary spatial FC and affine LN do NOT establish end-to-end SO(3) equivariance. The new dynamics parameter head uses SiLU; this does not change the original temporal backbone.

## Verified H36M forest

Selected original indices: `[2,3,4,5,7,8,9,10,12,13,14,15,17,18,19,21,22,25,26,27,29,30]`.

The forest is derived from the actual `_some_variables()` parent/offset arrays used by `rotmat2xyz_torch`. Only missing zero-offset parents can be mapped to their own parents. Verified aliases are 20 -> 19 and 28 -> 27. Evaluation's redundant-joint copying is NOT used to infer bone geometry.

There are K=17 modeled edges, R=5 forest roots (original indices 2,7,12,17,25), and E=14 unordered neighboring-edge pairs. The roots at the arm attachment points remain independently positioned because the missing parents have nonzero offsets. No active missing joint is skipped. Input features have `6K+3R=117` channels; output has `3K+3R=66` channels. Hidden dimension is separately set to 66.

Bone lengths are lower medians from observed history only. Root normalization uses a shared original root origin and median valid bone length. CUDA deterministic median is implemented by stable sorting rather than disabling deterministic algorithms. Entire edges with a zero-length observation are conservatively masked, and excluded from coupling, driving and corresponding regularizers; fixed-length claims apply only to valid edges.

Minimum-swing increments align to frames 1..49; frame 0 is zero with invalid-increment mask. Near-antipodal pairs have no uniquely determined swing: this implementation masks that increment and uses zero angular velocity there rather than selecting an arbitrary world axis. Fractions of invalid edges/increments are reported. It does not claim reconstruction of true bone-axis twist.

## Dynamics, units and losses

For each unordered pair, `V = 0.5 * kappa * (dot(u_e,u_f)-c)^2`. Its Euclidean gradient is accumulated analytically with `index_add`. Gradient signs and continuous energy balance are checked against autograd/algebraic references.

With m=1 and substep h, the update is:

```
tau_projected = tau - dot(tau,u)*u
w_star = exp(-d*h)*w + h*(tau_projected - cross(u, gradV))
u_next = Exp(h*hat(w_star))*u
w_next = w_star
```

Small floating-point normalization and tangent projection follow the update. Direction/horizontal errors are measured BEFORE correction. Substeps 1/2/4 hold control fixed within an output frame but recompute coupling and tangent projection. The full horizon is freely predicted; future labels never enter state evolution or parameter heads.

Damping and coupling strengths are softplus outputs initialized near 0.1; preferred cosine uses tanh. The head receives mean/last angular-speed norms, bone-length ratios, and mean/last neighboring-bone cosines. Parameters are fixed per prediction block. The drive is an effective angular-acceleration quantity, not a measured muscle torque. Roots use `root_last + scale * root_delta`; no free per-joint XYZ correction bypasses the decoder.

Loss is XYZ MPJPE (meters), plus adjacent-future displacement-difference error (meters/frame; coefficient 1), plus mean squared raw drive and mean squared adjacent drive difference (coefficients 1e-6 each initially). Invalid edges are excluded. The velocity term matches the legacy training definition and does not silently introduce a last-history/first-future boundary term. Optional `*_uses_dt` switches are recorded in configuration. There is no energy loss. Discrete energy residual is diagnostic and is not expected to vanish exactly or decrease during arbitrary active motion.

## Modes and fairness

- `baseline`: original spatial/time MLP on XYZ, external behavior DCT/IDCT plus last-pose residual. Numeric equality to the original model was tested using identical weights.
- `geometry`: predicts residual direction vectors, normalizes them, and reconstructs with observed lengths; no angular dynamics.
- `lie`: predicts per-frame rotation vectors in radians and composes their exponential updates; no angular acceleration, damping or potential.
- `constant`: no trainable weights or drive, initial observed angular velocity held constant; forest roots held at their last position.
- `free_control`: learned drive, d=0 and V=0.
- `damping`: learned drive + learned nonnegative damping, V=0.
- `potential`: learned drive + learned potential, d=0.
- `full`: all three terms enabled.

All four dynamics modes keep identical parameter allocation and only zero the specified physical terms. Geometry and direct-Lie modes have no control-unit regularization because their output units differ. These differences are explicit rather than mislabeled as identical dynamics ablations.

Measured trainable parameter counts: baseline 137580; geometry/lie 140946; each dynamics mode 144991; constant 0. Full is about 5.4% larger than baseline. Parameter matching beyond this has not been implemented or tested. No accuracy improvement is asserted.

Default is 50->10 training, rolling to 25 frames with blocks 10+10+5. At each block the last 50 frames are re-encoded and angular velocity is recomputed from the last two available frames (predicted after the first block). Original observed lengths, scale and reference origin persist throughout. This is NOT a single uninterrupted 25-step control rollout. Direct 50->25 variants have separate configurations for both baseline and full.

## Dataset and evaluation protocol

Training: S1,S6,S7,S8,S9. Validation: S11. Test: S5. The adapter reuses the original H36MEval preprocessing/FK and `find_indices_256`; training uses the same selected XYZ joints and window reversal. Geometry is computed after augmentation. Each file is subsampled once (50Hz -> 25Hz), then converted from mm to m.

For each validation/test action, 128 windows are sampled from each of two sequences using the original fixed sampling seed, yielding 256/action and 3840 total. Action labels are bookkeeping only; they never enter the model. This adapter fixes the old evaluation loader's ignored split argument without editing that loader.

The main metric exactly retains the legacy 32-joint filling/copying procedure: predict 22 joints, fill them into a target-shaped 32-joint array, apply the original duplicate mapping, and evaluate all 32 entries. This use of target values belongs to the legacy scorer, never the forward model. It must not be described as a 22-joint-only metric. A separate selected22 diagnostic is labeled explicitly. Equality to the actual original scoring functions is regression-tested.

Report single-frame MPJPE in mm at 80/160/320/400/560/720/880/1000ms. The average is over samples and actions at each time, NOT an average over the time interval. All actions have equal samples, so equal-action and pooled-sample averages agree. `per_action_mm` preserves all 15 actions. Diagnostic selected22/velocity/hand-foot errors are horizon averages, distinct from the main single-frame metrics. Hand/foot indices are explicitly 5,10,21,22,29,30.

Validation selects the lowest mean of the eight timepoint errors. Only after freezing the checkpoint should S5 be evaluated. Other recorded diagnostics include edge-length drift, initial historical reconstruction, raw/projected/discarded control norms, active/dissipated power and absolute discrete energy-balance residual. Timed inference includes geometric encoding, network, integration, reconstruction and rolling; GPU is synchronized for timing. It excludes CPU file loading and tensor transfers. Peak allocated CUDA memory is an allocation statistic, not total system GPU use.

## Configuration, checkpoints and commands

Default: Adam, 35000 optimizer updates, microbatch32 x accumulation8, workers0, weight decay1e-4. Learning rate is 3e-4 through update30000, then 1e-5 from update30001. This removes the old incidental first-step LR inconsistency; the new pure baseline and FD model use the SAME schedule. One iteration always means one optimizer update (8 microbatches).

Checkpoint contains config, model, Adam state, iteration, best validation score, random states, shuffled permutation/cursor, and source hashes. Exact resume is supported with workers0 and unchanged source; this was tested on temporary synthetic updates. Other workers may prefetch and are rejected for exact resume. Fresh output directories must not exist. Source snapshots and dependency versions are saved at training start. Existing original pure-MLP weight dictionaries can be scored via `--legacy-model-pth` (48 layers, original dimensions).

The following checks are safe and do NOT train an experiment:

```powershell
python -B tests/test_fd_h36m.py -v
python -B exps/fd_simlpe_h36m/preflight.py
python -B exps/fd_simlpe_h36m/check_data.py
```

Preflight uses a real S1 walking clip on CPU/GPU. It runs eight backward passes without optimizer.step and checks a 25-frame rollout. The checkpoint regression test uses a tiny synthetic dataset in a temporary folder, not real H36M training.

Candidate JSONs have already been generated in `exps/fd_simlpe_h36m/configs`. There are 33 candidates, not 33 completed experiments. They include seeds 888/304/2026, same-horizon variants, and separate control/smoothness weight changes (0,1e-7,1e-6,1e-5). The manifest is an index, not a training config. Generating the candidates does not authorize or launch them.

AFTER the user approves training, these are the first controlled comparison commands:

```powershell
python -u exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/baseline_seed888.json
python -u exps/fd_simlpe_h36m/train.py --config exps/fd_simlpe_h36m/configs/full_seed888.json
```

For long runs on Windows launch the approved command using a hidden background process, for example:

```powershell
New-Item -ItemType Directory -Force runs/launch_logs | Out-Null
$pythonExe = (Get-Command python).Source
$projectRoot = (Get-Location).Path
Start-Process -FilePath $pythonExe -ArgumentList '-u','exps/fd_simlpe_h36m/train.py','--config','exps/fd_simlpe_h36m/configs/baseline_seed888.json' -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput 'runs/launch_logs/baseline_stdout.log' -RedirectStandardError 'runs/launch_logs/baseline_stderr.log' -PassThru
```

Run the second experiment only after the first process exits successfully. Check actual process state and `status.json`, not merely checkpoint age. No monitor or scheduled training task has been created yet.

After completion, use the checkpoint recorded in `best.json`, for example (the iteration here is only a path example, not a selection claim):

```powershell
python exps/fd_simlpe_h36m/test.py --model-pth runs/fd_simlpe_h36m/full_seed888/model-iter-35000.pth --output runs/fd_simlpe_h36m/full_seed888/test.json
python exps/fd_simlpe_h36m/test.py --constant --output runs/fd_constant_test.json
python exps/fd_simlpe_h36m/train.py --resume runs/fd_simlpe_h36m/full_seed888/model-iter-10000.pth
```

Testing writes JSON plus readable TXT, including eight values and per-action errors. Use `summarize.py results1.json results2.json results3.json --output combined.json` for distinct seeds of the same configuration; it produces mean and sample standard deviation and rejects mixed configurations/duplicate seeds.

## Verification and outstanding work

Passed: rotation orthogonality/determinant; Exp/Log away from branches; finite small-angle/zero-length gradients; conservative near-pi handling; native FK/forest reconstruction; analytic potential gradient; continuous energy balance; static and constant-angular-velocity limits; damping and active-drive behavior; substep refinement; shapes/backpropagation across modes; fixed lengths through autoregression; original-history context reuse; future-label independence; original baseline/output and evaluator equivalence; gradient accumulation; checkpoint resume consistency. See `runs/fd_checks/unit_tests.log`.

Real-data preflight found 210 required files, no invalid bones/increments in the inspected S1 windows, and observed-history reconstruction error approximately 0.000032 mm. S11 parsing/256-action sampling verified separately. Full real-dataset training, complete S5 trained-model evaluation, three-seed statistics, regularization tuning, and long-horizon (>1s) experiments remain NOT RUN.

These checks establish implementation consistency, not superiority to the paper. Ordinary FC/LN is not globally equivariant; the model is not full rigid-body dynamics; the modeled energy excludes forest-root translations; the explicit discretization has no unconditional-stability guarantee. If strong geometric/Lie baselines explain any improvement, or learned controls cancel the proposed priors, report that result directly.

## Lie-plus extension (2026-11-20)
See [lie_plus.md](lie_plus.md) for the implemented grouped interleaved multi-hypothesis model, acceptance results, and unexecuted experiment plan. Original modes retain their semantics.
