"""Scripted top-down pick for the pick task: 6D inverse kinematics plus a fixed sequence
(above the cube, down, close, lift, hold). Not a learned policy; it checks that the
simulated gripper can actually hold the cube, and it can supply demonstrations.

Drives SO101PickEnv through its normal actions, so whatever it achieves a policy can too.
"""

from __future__ import annotations

import mujoco
import numpy as np

from so101_rl.pick_env import CUBE_HALF, SO101PickEnv

# Cube centre in the fingertip site's frame when gripped: 6 mm up the fingers from the
# tips, resting against the fixed finger's pad (whose inner face is at z = -2 mm).
CUBE_IN_SITE = np.array([-0.006, 0.0, -0.002 + CUBE_HALF])
# (stage, height above the cube [m], gripper action, control steps)
STAGES = (("above", 0.06, 1.0, 35), ("down", 0.0, 1.0, 25), ("close", 0.0, -1.0, 15), ("lift", 0.08, -1.0, 40))


class ScriptedPicker:
    def __init__(self, env: SO101PickEnv):
        self.env = env
        self._kd = mujoco.MjData(env.model)
        self.waypoints: list[tuple[np.ndarray, float]] = []

    def ik(self, pos: np.ndarray, finger_dir: np.ndarray, open_dir: np.ndarray, q0: np.ndarray) -> np.ndarray:
        """Joint angles putting the fingertip site at `pos`, fingers along `finger_dir`
        and the jaws opening along `open_dir` (damped least squares, 6 rows, 5 joints)."""
        e, m, kd = self.env, self.env.model, self._kd
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(300):
            kd.qpos[:] = e.data.qpos
            kd.qpos[e.qpos_adr] = q
            mujoco.mj_kinematics(m, kd)
            mujoco.mj_comPos(m, kd)
            rot = kd.site_xmat[e.ee_site].reshape(3, 3)
            err = np.r_[
                pos - kd.site_xpos[e.ee_site], 0.3 * (np.cross(rot[:, 0], finger_dir) + np.cross(rot[:, 2], open_dir))
            ]
            if np.linalg.norm(err) < 1e-4:
                break
            mujoco.mj_jacSite(m, kd, jp, jr, e.ee_site)
            jac = np.r_[jp[:, e.arm_dofs], 0.3 * jr[:, e.arm_dofs]]
            q = np.clip(q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err), e.q_low, e.q_high)
        return q

    def plan(self) -> None:
        """Waypoints for the cube where it is now. Call right after env.reset()."""
        e = self.env
        cube = e.cube_pos()
        rot = e.data.xmat[e.cube_body].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        down = np.array([0.0, 0.0, -1.0])
        radial = np.array([*cube[:2], 0.0]) / np.linalg.norm(cube[:2])
        # Grip across the pair of faces whose normal is most sideways to the arm.
        faces = [np.array([np.cos(yaw + k * np.pi / 2), np.sin(yaw + k * np.pi / 2), 0.0]) for k in range(4)]
        open_dir = min(faces, key=lambda f: abs(f @ radial) - 1e-3 * f[1])
        site_rot = np.column_stack([down, np.cross(open_dir, down), open_dir])
        q = e.data.qpos[e.qpos_adr].copy()
        self.waypoints = []
        for _, height, grip, steps in STAGES:
            q = self.ik(cube + [0.0, 0.0, height] - site_rot @ CUBE_IN_SITE, down, open_dir, q)
            self.waypoints += [(q.copy(), grip)] * steps

    def action(self, t: int) -> np.ndarray:
        q, grip = self.waypoints[min(t, len(self.waypoints) - 1)]
        e = self.env
        return np.r_[np.clip((q - e.q_target) / e.cfg.max_delta, -1.0, 1.0), grip].astype(np.float32)


def run_scripted(env: SO101PickEnv, seed: int) -> dict:
    env.reset(seed=seed)
    picker = ScriptedPicker(env)
    picker.plan()
    info = {}
    for t in range(env.cfg.episode_steps):
        *_, info = env.step(picker.action(t))
    return info
