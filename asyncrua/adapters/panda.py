"""Bridge the upstream LIBERO environment and Panda controller to the 20 Hz simulation."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stdout
from functools import partial
from typing import Any

import numpy as np
from spar.rl_engine.envs.libero.controller import MotionController
from spar.rl_engine.envs.libero.env import LiberoEnv

from ..controller import Setpoint
from ..native_rua import Command


def sensors(scene: Any) -> dict[str, np.ndarray]:
    """Read the current MuJoCo pose and fingers even when image rendering is suspended."""
    from robosuite.utils.transform_utils import convert_quat

    robot = scene.robots[0]
    data = scene.sim.data
    orientation = data.get_body_xquat(robot.robot_model.eef_name)
    return {
        "robot0_eef_pos": data.site_xpos[robot.eef_site_id].copy(),
        "robot0_eef_quat": convert_quat(np.array(orientation), to="xyzw"),
        "robot0_gripper_qpos": np.array([data.qpos[i] for i in robot._ref_gripper_joint_pos_indexes]),
    }


class LiberoScene(LiberoEnv):
    """One persistent scene for an episode, including waits between commands."""

    def __init__(self, base: str, suite: str, task: int, trial: int) -> None:
        super().__init__(base, task, trial)
        self.suite = suite  # PRO registers each perturbation under its own suite name.
        self._scene_cls = partial(self._scene_cls, ignore_done=True)

    def start(self) -> dict[str, Any]:
        # Plus prints every task index while constructing its benchmark.
        with redirect_stdout(None):
            observation = self._open_scene()
        registry = self._benchmark()
        if self.suite.endswith(("_lan", "_task")):
            from libero.libero.envs.bddl_utils import get_problem_info

            bddl = registry.get_task_bddl_file_path(self.task_id)
            language = get_problem_info(bddl)["language_instruction"]
        else:
            language = registry.get_task(self.task_id).language
        # The two images are rotated by 180 degrees.
        instruction = re.sub(r"\b(left|right)\b", lambda m: self.MIRRORED_SIDE_BY_SIDE[m[0]], str(language))
        return {"instruction": instruction, **self.observe(observation)}

    def observe(self, observation: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
        if observation is None:
            observation = self.scene.env._get_observations(force_update=True)
        frames = [
            np.ascontiguousarray(observation[self.OBSERVATION_KEY_BY_CAMERA[c]][::-1, ::-1])
            for c in self.CAMERAS
        ]
        return {"state": MotionController.state(self.scene, sensors(self.scene)), "frames": frames}

    @contextmanager
    def motion(self) -> Iterator[Callable[[], np.ndarray]]:
        """Skip unused sensor images during motion. Demos can still render the external view."""
        render = self.scene.sim.render

        def video_frame() -> np.ndarray:
            frame = render(width=self.FRAME_SIZE, height=self.FRAME_SIZE, camera_name="agentview")
            return np.ascontiguousarray(frame[::-1, ::-1])

        noise = getattr(self.scene, "noise", 0)
        if noise:
            self.scene.noise = 0
        try:
            with self._no_render():
                yield video_frame
        finally:
            if noise:
                self.scene.noise = noise

    def close(self) -> None:
        self._close_scene()


class Panda:
    """Supply up-to-date sensors to the official controller at every simulation step."""

    max_steps = MotionController.MAX_ACTION_STEP_N

    def __init__(self, scene: Any, action: Command, record: Callable[[], None] | None) -> None:
        self.scene = scene
        self.sim, self.robots = scene.sim, scene.robots
        self.record = record
        self.initial = sensors(scene)
        self.control = MotionController(self, self.initial, action)

    def step(self, offsets: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, Any]:
        """Called by MotionController.move for each native action."""
        _, reward, done, info = self.scene.step(offsets)
        if self.record:
            self.record()
        return sensors(self.scene), float(reward), bool(done), info

    def advance(self, *, updated: bool) -> tuple[float, str | None]:
        if updated:
            # Run one tick so blending can switch targets between successive steps.
            _, _, rewards, _, outcome = self.control.move(1)
            return rewards[0], None if outcome == "budget" else outcome

        # During a wait or provisional motion the gripper holds its command.
        c = self.control
        c.observation, reward, done, _ = self.step(np.append(c._arm_offsets(), 0.0))
        c.pos, c.quat, c.gap = c._tool(c.observation)
        c.vel, c.ang_vel = c._velocity()
        return reward, "done" if done else None

    @property
    def pose(self) -> Setpoint:
        return self.control.pos.copy(), self.control.quat.copy()

    @property
    def target(self) -> Setpoint:
        return self.control.pos_target.copy(), self.control.quat_target.copy()

    @target.setter
    def target(self, pose: Setpoint) -> None:
        self.control.pos_target, self.control.quat_target = pose

    def relative_target(self, arm: dict[str, float]) -> Setpoint:
        """Both provisional and updated targets share the pose at observation time."""
        action = {"arm": arm, "gripper": {"width": 0.0}}
        provisional = MotionController(self, self.initial, action)
        return provisional.pos_target, provisional.quat_target

    def world_position(self, origin: dict[str, float], displacement: dict[str, float]) -> np.ndarray:
        point_cm = np.array([origin[k] + displacement[k] for k in ("x", "y", "z")])
        position, rotation = self.control._base(self)
        return position + rotation @ (point_cm / 100.0)

    def switch_position(self, position: np.ndarray) -> None:
        self.control.pos_target = position.copy()
        self.control.least_pos_err = math.inf

    @property
    def at_rest(self) -> bool:
        c = self.control
        return bool(np.linalg.norm(c.vel) < c.REST_MPS and np.linalg.norm(c.ang_vel) < c.REST_RADPS)

    @property
    def stalled(self) -> bool:
        return self.control.is_stopping or self.control.stall_step_n > 0

    @property
    def aligned(self) -> bool:
        c = self.control
        return bool(np.linalg.norm(c._rotation(c.quat_target, c.quat)) < c.ROT_TOL_RAD)

    @property
    def velocity(self) -> np.ndarray:
        return self.control.vel

    def braking_distance(self, speed_mps: float, lookahead_s: float = 0.0) -> float:
        return self.control.SPAN_M + (self.control.LEAD_S + lookahead_s) * speed_mps
