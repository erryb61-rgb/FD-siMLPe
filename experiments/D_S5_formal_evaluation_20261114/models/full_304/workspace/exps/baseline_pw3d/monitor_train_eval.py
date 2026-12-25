"""每 120s 检查训练日志；结束后自动 test.py 并写入 eval_results.txt"""
import glob
import os
import re
import subprocess
import sys
import time

WORKDIR = os.path.dirname(os.path.abspath(__file__))
STDOUT_LOG = os.path.join(WORKDIR, "train_stdout.log")
STDERR_LOG = os.path.join(WORKDIR, "train_stderr.log")
TRAIN_LOG_GLOB = os.path.join(WORKDIR, "log", "log_kinematics_*.log")
SNAP_DIR = os.path.join(WORKDIR, "log", "snapshot_3dpw_kinematics")
RESULT_FILE = os.path.join(WORKDIR, "eval_results.txt")
TARGET_ITERS = 60000
POLL_SEC = 120
STABLE_ROUNDS = 3


def read_tail(path, n=8000):
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = f.read()
    return data[-n:]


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
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                "Where-Object { $_.CommandLine -match 'train\\.py' -and $_.CommandLine -match 'baseline_pw3d' } | "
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
    proc = subprocess.run(
        [sys.executable, "test.py", "--model-pth", pth],
        cwd=WORKDIR,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def main():
    last_pth_mtime = None
    stable = 0
    nan_killed = False

    while True:
        err = read_tail(STDERR_LOG)
        out = read_tail(STDOUT_LOG)
        combined = out + err + latest_train_log_tail()

        if "Training loss: nan" in combined or re.search(
            r"Training loss:\s*nan", combined, re.I
        ):
            pid = find_train_pid()
            if pid:
                kill_pid(pid)
                nan_killed = True
            with open(RESULT_FILE, "w", encoding="utf-8") as f:
                f.write("FAILED: loss became nan\n")
            return 1

        pth, it = latest_pth()
        if pth:
            mtime = os.path.getmtime(pth)
            if last_pth_mtime == mtime:
                stable += 1
            else:
                stable = 0
                last_pth_mtime = mtime

        finished_iter = it is not None and it >= TARGET_ITERS
        train_alive = find_train_pid() is not None
        done = finished_iter or (not train_alive and pth is not None)

        if done and stable >= STABLE_ROUNDS and pth:
            code, stdout, stderr = run_eval(pth)
            with open(RESULT_FILE, "w", encoding="utf-8") as f:
                f.write(f"checkpoint: {pth}\n")
                f.write(f"exit_code: {code}\n")
                f.write("--- stdout ---\n")
                f.write(stdout)
                f.write("\n--- stderr ---\n")
                f.write(stderr)
            return 0 if code == 0 else code

        if nan_killed:
            return 1

        time.sleep(POLL_SEC)


if __name__ == "__main__":
    sys.exit(main())
