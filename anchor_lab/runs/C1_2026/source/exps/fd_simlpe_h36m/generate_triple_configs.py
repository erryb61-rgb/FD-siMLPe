"""Generate paired velocity-control and acceleration runs for the three-branch model."""
import argparse
import json
import math
from pathlib import Path

import torch

if __package__:
    from .config import DEFAULT
else:
    from config import DEFAULT


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path("exps/fd_simlpe_h36m/configs")
SEEDS = {"screen": (2026,), "confirm": (304, 888), "smooth": (2026,)}
TIMES = [80, 160, 320, 400, 560, 720, 880, 1000]


def verify_completed_run(directory, config):
    expected = dict(DEFAULT, **config)
    if expected.get("grad_clip") == float("inf"):
        expected["grad_clip"] = "Infinity"
    ignored = {"device", "output_dir"}
    expected = {k: v for k, v in expected.items() if k not in ignored}
    try:
        def read(name):
            return json.loads((directory / name).read_text(encoding="utf-8"))

        status = read("status.json")
        if status["state"] != "completed" or status["iteration"] != config["iterations"]:
            raise ValueError("training incomplete")
        best, test = read("best.json"), read("test.json")
        for name, cfg in (("config.json", read("config.json")), ("test.json config", test["config"])):
            actual = {k: v for k, v in cfg.items() if k not in ignored}
            if actual != expected:
                keys = sorted(k for k in actual.keys() | expected.keys() if k not in actual
                              or k not in expected or actual[k] != expected[k])
                raise ValueError(f"{name} differs in {', '.join(keys)}")
        checkpoint = test["checkpoint"].replace("\\", "/").rsplit("/", 1)[-1]
        if (test["split"] != "test" or test["aggregate"] != "mean" or test["time_ms"] != TIMES
                or test["iteration"] != best["iteration"] or checkpoint != best["checkpoint"]):
            raise ValueError("test split, aggregation, horizons or selected checkpoint differ")
        errors = test["mpjpe_mm"]
        if len(errors) != len(TIMES) or not all(math.isfinite(v) and v >= 0 for v in errors):
            raise ValueError("expected eight finite MPJPE values")
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Cannot reuse existing run {directory}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=SEEDS)
    parser.add_argument("--gpus", help="Comma-separated CUDA indices visible to PyTorch (default: all)")
    parser.add_argument("--smoothed", action="store_true",
                        help="For confirm, pair raw acceleration with smoothed acceleration")
    args = parser.parse_args()
    if args.smoothed and args.stage != "confirm":
        parser.error("--smoothed is only available with confirm")

    count = torch.cuda.device_count()
    if not count:
        parser.error("No CUDA GPU visible. Generate the queue on the training machine.")
    gpus = list(range(count))
    if args.gpus is not None:
        try:
            gpus = [int(index) for index in args.gpus.split(",")]
        except ValueError:
            parser.error("--gpus expects comma-separated integer CUDA indices")
        if any(index < 0 or index >= count for index in gpus):
            parser.error(f"CUDA indices must be in 0..{count - 1}")

    base_path = ROOT / CONFIG_DIR / "dual_seed2026.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    base.update(triple_branch=True, dual_branch=False, hybrid_xyz=False)
    jobs = []
    variants = [("velocity", False), ("acceleration", False)]
    if args.stage == "smooth":
        variants = [("acceleration", True)]
    elif args.smoothed:
        variants = [("acceleration", False), ("acceleration", True)]
    for seed in SEEDS[args.stage]:
        for third_input, smooth in variants:
            variant = f"{third_input}_smooth" if smooth else third_input
            tag = f"triple_{variant}_seed{seed}"
            config_path = CONFIG_DIR / f"{tag}.json"
            run_dir = f"runs/triple/{tag}"
            cfg = dict(base, third_branch_input=third_input, acceleration_smoothing=smooth,
                       seed=seed, output_dir=run_dir)
            directory = ROOT / run_dir
            if args.stage == "confirm" and directory.exists():
                try:
                    verify_completed_run(directory, cfg)
                except ValueError as exc:
                    parser.error(str(exc))
                print(f"Reusing completed run: {run_dir}")
                continue
            (ROOT / config_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            gpu = gpus[len(jobs) % len(gpus)]
            jobs.append(dict(config=config_path.as_posix(), output_dir=run_dir, gpu=gpu))
            print(f"{tag}: cuda:{gpu}")
    queue_name = "confirm_smooth" if args.smoothed else args.stage
    queue_path = CONFIG_DIR / f"triple_{queue_name}_queue.json"
    (ROOT / queue_path).write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    print(f"Queue: {queue_path.as_posix()}")


if __name__ == "__main__":
    main()
