#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
from datetime import datetime
from pathlib import Path


def render_script(
    *, artifact: Path, tasks: list[str], gpus: int, time: str, workdir: Path
) -> str:
    task_override = "[" + ",".join(tasks) + "]"
    device = "cuda" if gpus else "cpu"
    gpu_directive = f"#SBATCH --gres=gpu:{gpus}\n" if gpus else ""
    return f"""#!/bin/bash
#SBATCH --job-name=hear-{artifact.name[:80]}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
{gpu_directive}#SBATCH --time={time}
#SBATCH --output={workdir}/logs/slurm/hear-%j.out
#SBATCH --error={workdir}/logs/slurm/hear-%j.err

set -euo pipefail
cd {shlex.quote(str(workdir))}
uv run --group hear src/evaluate_hear.py \\
  artifact={shlex.quote(str(artifact))} \\
  'tasks={task_override}' \\
  device={device} \\
  wandb.mode=offline
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit a pinned HEAR evaluation.")
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--time", default="20:00:00")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workdir = Path.cwd().resolve()
    script = render_script(
        artifact=args.artifact.resolve(),
        tasks=args.tasks,
        gpus=args.gpus,
        time=args.time,
        workdir=workdir,
    )
    if args.dry_run:
        print(script)
        return
    generated = workdir / "slurm_scripts" / ".generated"
    generated.mkdir(parents=True, exist_ok=True)
    path = generated / f"submit_hear_{datetime.now():%Y%m%d_%H%M%S}.slurm"
    path.write_text(script)
    result = subprocess.run(
        ["sbatch", str(path)], check=True, capture_output=True, text=True
    )
    print(result.stdout.strip())


if __name__ == "__main__":
    main()
