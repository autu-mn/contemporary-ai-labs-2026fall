"""简单的多卡任务队列：jobs 文件每行是一条 train.py / evaluate.py 的参数，按 GPU 槽位并发执行。

python code/scripts/run_queue.py jobs.txt --gpus 0,1,2,3,4,5,7 --per-gpu 1
（时间对比类实验用 --per-gpu 1，保证计时不受同卡其他任务干扰）
"""
import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,7")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--log-dir", type=Path, default=ROOT / "outputs" / "logs")
    args = ap.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [l.strip() for l in args.jobs.read_text().splitlines() if l.strip() and not l.startswith("#")]
    slots = [g for g in args.gpus.split(",") for _ in range(args.per_gpu)]
    running = {}
    queue = list(enumerate(jobs))
    while queue or running:
        for slot in list(running):
            if running[slot][0].poll() is not None:
                p, jid = running.pop(slot)
                print(f"[done {jid}] rc={p.returncode} {jobs[jid][:100]}", flush=True)
        free = [i for i in range(len(slots)) if i not in running]
        while queue and free:
            i = free.pop(0)
            jid, cmd = queue.pop(0)
            log = open(args.log_dir / f"{args.jobs.stem}_{jid:03d}.log", "w")
            env = {"CUDA_VISIBLE_DEVICES": slots[i]}
            p = subprocess.Popen([sys.executable] + shlex.split(cmd), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 env={**__import__("os").environ, **env})
            running[i] = (p, jid)
            print(f"[start {jid}] gpu{slots[i]} {cmd[:100]}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
