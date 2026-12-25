"""训练结束后（iter>=TARGET）自动评估 CMU KinematicsMLP。"""
import glob
import os
import re
import subprocess
import sys
import time

WORKDIR = os.path.dirname(os.path.abspath(__file__))
STDERR_LOG = os.path.join(WORKDIR, "train_cmu_stderr.log")
TRAIN_LOG_GLOB = os.path.join(WORKDIR, "log", "log_kinematics_*.log")
SNAP_DIR = os.path.join(WORKDIR, "log", "snapshot_cmu_kinematics")
RESULT_FILE = os.path.join(WORKDIR, "eval_cmu_results.txt")
TARGET_ITERS = 60000
POLL_SEC = 120


def read_tail(path, n=12000):
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()[-n:]


def latest_train_log_tail(n=12000):
    logs = glob.glob(TRAIN_LOG_GLOB)
    if not logs:
        return ""
    logs.sort(key=os.path.getmtime)
    return read_tail(logs[-1], n)


def latest_pth():
    files = glob.glob(os.path.join(SNAP_DIR, "model-iter-*.pth"))
    if not files:
        return None, None

    def iter_num(p):
        m = re.search(r"model-iter-(\d+)\.pth", os.path.basename(p))
        return int(m.group(1)) if m else 0

    files.sort(key=iter_num)
    return files[-1], iter_num(files[-1])


def find_train_pid():
    try:
        out = subprocess.check_output(
            [
                "powershell", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Where-Object { $_.CommandLine -match 'baseline_amass.*train\\.py' } | "
                "Select-Object -ExpandProperty ProcessId",
            ],
            text=True,
            cwd=WORKDIR,
        )
        pids = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return pids[0] if pids else None
    except Exception:
        return None


def kill_pid(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)


def run_eval(pth):
    return subprocess.run(
        [sys.executable, "test.py", "--model-pth", pth],
        cwd=WORKDIR,
        capture_output=True,
        text=True,
    )


def main():
    while True:
        combined = read_tail(STDERR_LOG) + latest_train_log_tail()
        if "Training loss: nan" in combined:
            pid = find_train_pid()
            if pid:
                kill_pid(pid)
            with open(RESULT_FILE, "w", encoding="utf-8") as f:
                f.write("FAILED: loss became nan\n")
            return 1

        pth, it = latest_pth()
        train_alive = find_train_pid() is not None
        if pth and it is not None and it >= TARGET_ITERS and not train_alive:
            proc = run_eval(pth)
            with open(RESULT_FILE, "w", encoding="utf-8") as f:
                f.write(f"checkpoint: {pth}\n")
                f.write(f"exit_code: {proc.returncode}\n")
                f.write("--- stdout ---\n")
                f.write(proc.stdout)
                f.write("\n--- stderr ---\n")
                f.write(proc.stderr)
            return 0 if proc.returncode == 0 else proc.returncode

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    sys.exit(main())
