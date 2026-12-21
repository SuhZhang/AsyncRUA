"""Trial selection and the isolated simulator process for the three LIBERO benchmarks."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from .adapters import load_simulator_backend
from .controller import ActionController
from .native_rua import Command

REPOSITORIES = {"libero": "LIBERO", "libero_plus": "LIBERO-plus", "libero_pro": "LIBERO-PRO"}
BUDGETS = {"libero_spatial": 330, "libero_object": 420, "libero_goal": 450, "libero_10": 780}
PLUS_TASKS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591, "libero_10": 2519}
PERTURBATIONS = ("lan", "object", "swap", "task")
CAMERAS = ("agentview", "wrist")
SIZE = 512


Episode = tuple[str, int, int]  # Suite, task ID, trial ID.
SimulatorCall = Callable[..., dict[str, Any]]


def base_suite(suite: str) -> str:
    """Group LIBERO-PRO perturbations under their original suite."""
    return next(name for name in BUDGETS if suite == name or suite.startswith(name + "_"))


def episodes(benchmark: str) -> Iterator[Episode]:
    """Enumerate all (suite, task, initial state) triples in the main comparison."""
    for suite in BUDGETS:
        variants = [f"{suite}_{p}" for p in PERTURBATIONS] if benchmark == "libero_pro" else [suite]
        tasks, trials = (PLUS_TASKS[suite], 1) if benchmark == "libero_plus" else (10, 50)
        for name in variants:
            for task in range(tasks):
                for trial in range(trials):
                    yield name, task, trial


class Simulator:
    """One simulator per process. The three checkouts all expose the same Python package."""

    def __init__(self, repo: Path, directory: Path) -> None:
        root = repo / "libero/libero"
        sys.path.insert(0, str(repo))
        os.environ["LIBERO_CONFIG_PATH"] = str(directory)
        paths = {
            "benchmark_root": root,
            "bddl_files": root / "bddl_files",
            "init_states": root / "init_files",
            "datasets": directory,
            "assets": root / "assets",
        }
        (directory / "config.yaml").write_text(json.dumps({k: str(v) for k, v in paths.items()}))
        if repo.name == REPOSITORIES["libero_plus"]:
            import wand.api  # noqa: F401  Load ImageMagick before OpenCV.
        import mujoco  # noqa: F401
        import robosuite.utils.binding_utils  # noqa: F401
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import env_wrapper

        # The default 256 px noise map in LIBERO-Plus cannot cover a 512 px frame.
        if hasattr(env_wrapper, "plasma_fractal"):
            env_wrapper.plasma_fractal = functools.partial(env_wrapper.plasma_fractal, SIZE)
        self.backend = load_simulator_backend()
        self.suites = get_benchmark_dict()
        self.benchmarks = {}
        self.episode = self.video = None

    def _benchmark(self, suite: str) -> Any:
        if suite not in self.benchmarks:
            # LIBERO-Plus prints thousands of task indices at construction.
            with redirect_stdout(None):
                self.benchmarks[suite] = self.suites[suite]()
        return self.benchmarks[suite]

    def check_data(self, benchmark: str) -> None:
        """Check the registry and resolve all BDDL and initial-state files without inference."""
        import torch

        def check_path(path: str) -> np.ndarray:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            # Plus reshapes some initial states after loading.
            return np.empty(1)

        with patch.object(torch, "load", check_path):
            for suite, task, trial in episodes(benchmark):
                if trial:
                    continue
                registry = self._benchmark(suite)
                expected = PLUS_TASKS[suite] if benchmark == "libero_plus" else 10
                if registry.get_num_tasks() != expected:
                    raise ValueError(f"{suite} expects {expected} tasks, found {registry.get_num_tasks()}")
                bddl = registry.get_task_bddl_file_path(task)
                # Plus encodes camera parameters in a virtual filename.
                if benchmark == "libero_plus" and "_view_" in bddl and "_initstate_" in bddl:
                    bddl = bddl.split("_view_")[0] + ".bddl"
                check_path(bddl)
                registry.get_task_init_states(task)

    def open_episode(self, suite: str, task: int, trial: int, video: str | None = None) -> dict[str, Any]:
        self.close()
        base = base_suite(suite)
        self.episode = self.backend.LiberoScene(base, suite, task, trial)
        observation = self.episode.start()
        self.remaining = BUDGETS[base]
        self.residual_ms, self.setpoint = 0.0, None
        if video:
            import imageio.v2 as imageio

            self.video = imageio.get_writer(video, fps=20, codec="libx264", quality=8)
            self.video.append_data(observation["frames"][0])
        return observation

    def step(self, action: Command, **schedule: Any) -> dict[str, Any]:
        with self.episode.motion() as frame:

            def record() -> None:
                self.video.append_data(frame())

            robot = self.backend.Panda(self.episode.scene, action, record if self.video else None)
            control = ActionController(robot, self.remaining, self.residual_ms, self.setpoint)
            outcome = control.execute(**schedule)
        self.residual_ms = control.residual_ms
        self.setpoint = robot.target
        self.remaining = control.remaining
        done = control.done or self.remaining == 0
        result = {
            "done": done,
            "success": bool(done and control.reward > 0.0),
            "outcome": outcome,
            "execution_steps": control.execution_steps,
            "idle_steps": control.idle_steps,
            "provisional_steps": control.provisional_steps,
            "braking_steps": control.braking_steps,
            "idle_before_ms": control.idle_before_ms,
            "idle_after_ms": control.idle_after_ms,
        }
        if done:
            self.close()
        else:
            result.update(self.episode.observe())
        return result

    def close(self) -> None:
        if self.video is not None:
            self.video.close()
            self.video = None
        if self.episode is not None:
            self.episode.close()
            self.episode = None


def _worker() -> None:
    # Reserve stdout for the request protocol, including when a native library prints.
    channel = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    directory = Path(os.environ["XDG_RUNTIME_DIR"])
    sim = Simulator(Path(sys.argv[1]), directory)
    try:
        print('{"ready": true}', file=channel)
        for line in sys.stdin:
            request = json.loads(line)
            if "check" in request:
                sim.check_data(request["check"])
                print("{}", file=channel)
                continue
            result = sim.open_episode(**request) if "suite" in request else sim.step(**request)
            frames = result.pop("frames", None)
            if frames is not None:
                np.save(directory / "frames.npy", frames)
            print(json.dumps(result), file=channel)
    finally:
        sim.close()


@contextmanager
def simulator(work_dir: Path, benchmark: str) -> Iterator[SimulatorCall]:
    """Start the selected benchmark in its own Python environment with software EGL."""
    root = Path(work_dir).expanduser().resolve()
    python = root / "envs" / benchmark / "bin/python"
    repo = root / "src" / REPOSITORIES[benchmark]
    mesa = root / "envs/mesa"
    if not python.is_file() or not (repo / "libero/libero").is_dir():
        raise FileNotFoundError(f"Install {benchmark} under {root} with bash setup.sh {benchmark}")
    with tempfile.TemporaryDirectory() as directory:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(
            XDG_RUNTIME_DIR=directory,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            MUJOCO_GL="egl",
            EGL_PLATFORM="device",
            PYOPENGL_PLATFORM="egl",
            MUJOCO_EGL_DEVICE_ID="0",
            LD_LIBRARY_PATH=str(mesa / "lib")
            + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa / "share/glvnd/egl_vendor.d/50_mesa.json"),
            LIBGL_DRIVERS_PATH=str(mesa / "lib/dri"),
            GALLIUM_DRIVER="llvmpipe",
            LIBGL_ALWAYS_SOFTWARE="1",
            LP_NUM_THREADS="4",
        )
        if benchmark == "libero_plus":
            env["MAGICK_HOME"] = str(root / "envs/imagemagick")
        command = [str(python), "-B", "-m", "asyncrua.libero", str(repo)]
        with subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as process:

            def receive() -> dict[str, Any]:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("Simulator stopped. See the worker error above.")
                return json.loads(line)

            def request(**payload: Any) -> dict[str, Any]:
                print(json.dumps(payload), file=process.stdin, flush=True)
                result = receive()
                if "state" in result:
                    images = np.load(Path(directory) / "frames.npy", allow_pickle=False)
                    result["frames"] = list(zip(CAMERAS, images, strict=True))
                return result

            try:
                if not receive().get("ready"):
                    raise RuntimeError("Simulator did not initialize")
                yield request
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    _worker()
