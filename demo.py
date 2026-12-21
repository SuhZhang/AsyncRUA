"""Run selected project-page episodes from their original LIBERO initial states."""

import asyncio
import subprocess
import sys
from pathlib import Path

from evaluate import evaluate, options

CASES = {
    "drawer": ("libero_goal", 0, 32),
    "stove": ("libero_goal", 7, 6),
    "basket": ("libero_object", 1, 22),
    "bowl": ("libero_spatial", 9, 38),
}


def main() -> None:
    parser = options(__doc__, demo=True)
    parser.add_argument("--case", choices=[*CASES, "all"], default="drawer")
    args = parser.parse_args()
    if args.method == "both":
        # Let each vLLM process release the GPU before starting the next schedule.
        command = [sys.executable, str(Path(__file__).resolve()), "--case", args.case]
        command.extend(["--work-dir", str(args.work_dir), "--output", str(args.output)])
        command.extend(["--adapter", args.adapter])
        if args.model:
            command.extend(["--model", args.model])
        for method in ("SyncRUA", "AsyncRUA"):
            subprocess.run([*command, "--method", method], check=True)
        return
    videos = {episode: name for name, episode in CASES.items() if args.case in (name, "all")}
    directory = args.output / "demo" / args.case / args.method
    asyncio.run(evaluate(args, "libero", list(videos), directory, videos=videos))


if __name__ == "__main__":
    main()
