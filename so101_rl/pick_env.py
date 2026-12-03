"""Gymnasium environment: SO-101 picks up a 2.5 cm cube and lifts it.

The first task that uses the gripper. Actions are the reach task's 5 delta joint targets
plus a 6th value that sets the gripper opening directly (-1 = closed, +1 = open). Success
means the cube is lifted at least `lift_height` above the table and held there.

See pick_scene.xml for why the jaws get extra "finger pads" when the scene is loaded.
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from so101_rl.config import PickConfig
from so101_rl.env import DELTA_SCALE, VEL_SCALE, apply_action
from so101_rl.kinematics import ARM_JOINTS, ASSET_DIR, EE_SITE, GRIPPER_JOINT, Kinematics

PICK_SCENE_XML = ASSET_DIR / "pick_scene.xml"
CUBE_HALF = 0.0125  # [m], matches pick_scene.xml
JAW_MESHES = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
JAW_CONTYPE = 4  # jaw meshes: collide with the floor only (floor conaffinity has bit 4)
PAD_HALF = (0.023, 0.007, 0.003)  # [m] along the finger, across it, thickness
# Pad centres in the gripperframe site's axes (x: along the fingers toward the tips,
# z: the opening direction, moving jaw on +z), with the gripper joint at 0. Measured from
# the jaw meshes: both fingers' inner faces over their last 4.6 cm, to the tips.
PAD_FIXED_SITE = (-0.017, 0.0, -0.005)
PAD_MOVING_SITE = (-0.017, 0.0, 0.021)
PAD_FRICTION = (1.0, 0.005, 0.0001)
# Contact stiffness/damping in absolute units (negative solref): MuJoCo's default contact
# softness scales with the bodies' masses, and a 20 g cube squeezed by the gripper servo
# (up to ~40 N) sank 4+ mm into the pads. 50 kN/m keeps it under about 1 mm.
PAD_SOLREF = (-50000.0, -100.0)


def _quat(mat: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(mat).ravel())
    return q


def load_pick_model() -> mujoco.MjModel:
    """The pick scene with jaw meshes limited to table contact and finger pads added."""
    spec = mujoco.MjSpec.from_file(str(PICK_SCENE_XML))
    for g in spec.geoms:
        if g.meshname in JAW_MESHES and g.contype != 0:
            g.contype, g.conaffinity = JAW_CONTYPE, JAW_CONTYPE

    # Where the site and the moving jaw are, from a compiled copy at gripper q = 0.
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    site = m.site(EE_SITE).id
    site_body = m.site_bodyid[site]
    jaw_body = m.body("moving_jaw_so101_v1").id
    rs, ps = d.site_xmat[site].reshape(3, 3), d.site_xpos[site]

    def pad_in(body_id: int, p_site) -> tuple[np.ndarray, np.ndarray]:
        rb, pb = d.xmat[body_id].reshape(3, 3), d.xpos[body_id]
        return rb.T @ (ps + rs @ np.asarray(p_site) - pb), _quat(rb.T @ rs)

    for name, body_id, p_site in (
        ("pad_fixed", site_body, PAD_FIXED_SITE),
        ("pad_moving", jaw_body, PAD_MOVING_SITE),
    ):
        pos, quat = pad_in(body_id, p_site)
        spec.body(m.body(body_id).name).add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=PAD_HALF,
            pos=pos,
            quat=quat,
            friction=PAD_FRICTION,
            condim=4,
            solref=PAD_SOLREF,
            contype=1,
            conaffinity=1,
            rgba=(0.9, 0.1, 0.1, 1.0),
            group=3,
        )
    return spec.compile()


N_ARM = len(ARM_JOINTS)
N_ACT = N_ARM + 1  # + gripper

PICK_OBS_LAYOUT: dict[str, slice] = {
    "qpos": slice(0, 5),
    "qvel": slice(5, 10),  # finite-difference joint velocity * VEL_SCALE
    "gripper_q": slice(10, 11),
    "ee_pos": slice(11, 14),  # fingertip site, FK of the observed joint angles
    "grip_pos": slice(14, 17),  # point between the two finger pads
    "cube_pos": slice(17, 20),
    "cube_yaw": slice(20, 22),  # sin, cos of 4 * yaw: a cube looks the same every 90 degrees
    "cube_up": slice(22, 25),  # cube's local z axis in the world (tipped over or not)
    "grip_to_cube": slice(25, 28),  # (cube - grip point) * DELTA_SCALE
    "lift": slice(28, 29),  # cube bottom height above the table * 10 (0.05 m -> 0.5)
    "grasped": slice(29, 30),  # 1 if both finger pads touch the cube
    "prev_action": slice(30, 36),
}
PICK_OBS_DIM = 36


class SO101PickEnv(gym.Env):
    """Pick up a cube. No cube velocity in the observation: the push task showed that a
    velocity finite-differenced from noisy positions is mostly noise."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, config: PickConfig | None = None, render_mode: str | None = None):
        self.cfg = config if config is not None else PickConfig()
        self.render_mode = render_mode
        self.model = load_pick_model()
        self.data = mujoco.MjData(self.model)
        self.kin = Kinematics(self.model)

        m = self.model
        self.n_substeps = int(round(1.0 / (self.cfg.control_hz * m.opt.timestep)))
        self.dt = self.n_substeps * m.opt.timestep
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self.dt))}

        jids = [m.joint(n).id for n in ARM_JOINTS]
        self.qpos_adr = np.array([m.jnt_qposadr[j] for j in jids])
        self.arm_dofs = np.array([m.jnt_dofadr[j] for j in jids])
        self.act_ids = np.array([m.actuator(n).id for n in ARM_JOINTS])
        self.gripper_qadr = m.jnt_qposadr[m.joint(GRIPPER_JOINT).id]
        self.gripper_act = m.actuator(GRIPPER_JOINT).id
        self.ee_site = m.site(EE_SITE).id
        self.cube_qadr = m.jnt_qposadr[m.joint("cube_joint").id]
        self.cube_body = m.body("cube").id
        self.cube_geom = m.geom("cube_geom").id
        self.pads = (m.geom("pad_fixed").id, m.geom("pad_moving").id)
        self.marker_mocap = m.body_mocapid[m.body("lift_marker").id]
        self.friction_geoms = np.array([m.geom("floor").id, self.cube_geom, *self.pads])
        self._nominal = {
            "damping": m.dof_damping.copy(),
            "armature": m.dof_armature.copy(),
            "frictionloss": m.dof_frictionloss.copy(),
            "gainprm": m.actuator_gainprm.copy(),
            "biasprm": m.actuator_biasprm.copy(),
            "cube_mass": float(m.body_mass[self.cube_body]),
            "cube_inertia": m.body_inertia[self.cube_body].copy(),
            "geom_friction": m.geom_friction.copy(),
        }
        self.latency = 0
        self._action_queue: deque[np.ndarray] = deque()

        lim = m.jnt_range[jids]
        self.q_low = lim[:, 0] + self.cfg.limit_margin
        self.q_high = lim[:, 1] - self.cfg.limit_margin

        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_ACT,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(PICK_OBS_DIM,), dtype=np.float32)

        self._renderer: mujoco.Renderer | None = None
        self.q_target = np.zeros(N_ARM)
        self.prev_action = np.zeros(N_ACT)
        self.q_prev = np.zeros(N_ARM)
        self.step_count = 0

    # ------------------------------------------------------------------ physics
    def _randomize_physics(self) -> None:
        m, nom, dr, rng = self.model, self._nominal, self.cfg.dr, self.np_random
        m.dof_damping[:] = nom["damping"]
        m.dof_armature[:] = nom["armature"]
        m.dof_frictionloss[:] = nom["frictionloss"]
        m.actuator_gainprm[:] = nom["gainprm"]
        m.actuator_biasprm[:] = nom["biasprm"]
        m.body_mass[self.cube_body] = nom["cube_mass"]
        m.body_inertia[self.cube_body] = nom["cube_inertia"]
        m.geom_friction[:] = nom["geom_friction"]
        self.latency = 0
        if not dr.enabled:
            return
        d, n = self.arm_dofs, len(self.arm_dofs)
        m.dof_damping[d] = nom["damping"][d] * rng.uniform(*dr.damping_scale, size=n)
        m.dof_armature[d] = nom["armature"][d] * rng.uniform(*dr.armature_scale, size=n)
        m.dof_frictionloss[d] = nom["frictionloss"][d] * rng.uniform(*dr.frictionloss_scale, size=n)
        g = rng.uniform(*dr.actuator_gain_scale, size=m.nu)  # gripper included: grip force varies
        m.actuator_gainprm[:, 0] = nom["gainprm"][:, 0] * g
        m.actuator_biasprm[:, 1] = nom["biasprm"][:, 1] * g
        m.actuator_biasprm[:, 2] = nom["biasprm"][:, 2] * g
        s = rng.uniform(*dr.block_mass_scale)
        m.body_mass[self.cube_body] = nom["cube_mass"] * s
        m.body_inertia[self.cube_body] = nom["cube_inertia"] * s
        # MuJoCo uses the larger friction of two touching geoms, so scale all of them.
        fg = self.friction_geoms
        m.geom_friction[fg, 0] = nom["geom_friction"][fg, 0] * rng.uniform(*dr.surface_friction_scale)
        lo, hi = dr.action_latency_steps
        self.latency = int(rng.integers(lo, hi + 1))

    # ------------------------------------------------------------------ state
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.ee_site].copy()

    def grip_pos(self) -> np.ndarray:
        """Midpoint of the two finger pads."""
        return 0.5 * (self.data.geom_xpos[self.pads[0]] + self.data.geom_xpos[self.pads[1]])

    def cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def cube_lift(self) -> float:
        """Height of the cube's centre above where it rests on the table [m]."""
        return float(self.data.xpos[self.cube_body][2] - CUBE_HALF)

    def _touching(self) -> tuple[bool, bool, bool]:
        """(fixed pad touches cube, moving pad touches cube, any other robot part touches cube)."""
        pf = pm = other = False
        cube, pads = self.cube_geom, self.pads
        for c in self.data.contact[: self.data.ncon]:
            if cube not in (c.geom1, c.geom2):
                continue
            g = c.geom2 if c.geom1 == cube else c.geom1
            if g == pads[0]:
                pf = True
            elif g == pads[1]:
                pm = True
            elif self.model.geom_bodyid[g] != 0:
                other = True
        return pf, pm, other

    def grasped(self) -> bool:
        pf, pm, _ = self._touching()
        return pf and pm

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_adr].copy()
        gq = float(self.data.qpos[self.gripper_qadr])
        dr = self.cfg.dr
        if dr.enabled and dr.obs_noise_std > 0:
            q = q + self.np_random.normal(0.0, dr.obs_noise_std, size=q.shape)
            gq += float(self.np_random.normal(0.0, dr.obs_noise_std))
        ee = self.kin.fk(q) if dr.enabled and dr.obs_noise_std > 0 else self.ee_pos()
        grip, cube = self.grip_pos(), self.cube_pos()
        rot = self.data.xmat[self.cube_body].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        obs = np.concatenate(
            [
                q,
                (q - self.q_prev) / self.dt * VEL_SCALE,
                [gq],
                ee,
                grip,
                cube,
                [np.sin(4 * yaw), np.cos(4 * yaw)],
                rot[:, 2],
                (cube - grip) * DELTA_SCALE,
                [self.cube_lift() * 10.0],
                [float(self.grasped())],
                self.prev_action,
            ]
        ).astype(np.float32)
        self.q_prev = q
        return obs

    def gripper_target(self, a: float) -> float:
        c = self.cfg
        return c.gripper_closed + (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (c.gripper_open - c.gripper_closed)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        rng, c = self.np_random, self.cfg
        self._randomize_physics()
        for _ in range(100):
            mujoco.mj_resetData(self.model, self.data)
            home = np.asarray(c.home_qpos, dtype=np.float64)
            q0 = np.clip(home + rng.uniform(-c.home_noise, c.home_noise, N_ARM), self.q_low, self.q_high)
            g0 = float(rng.uniform(0.3, c.gripper_open))
            self.data.qpos[self.qpos_adr] = q0
            self.data.qpos[self.gripper_qadr] = g0
            self.data.ctrl[self.act_ids] = q0
            self.data.ctrl[self.gripper_act] = g0
            if "cube_xy" in options:
                xy = np.asarray(options["cube_xy"], dtype=np.float64)
            else:
                r = rng.uniform(*c.cube_radius)
                b = np.radians(rng.uniform(-c.cube_max_bearing_deg, c.cube_max_bearing_deg))
                xy = np.array([r * np.cos(b), r * np.sin(b)])
            yaw = float(options.get("cube_yaw", np.radians(rng.uniform(-c.cube_yaw_range_deg, c.cube_yaw_range_deg))))
            self.data.qpos[self.cube_qadr : self.cube_qadr + 7] = [
                *xy,
                CUBE_HALF,
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2),
            ]
            self.data.mocap_pos[self.marker_mocap] = [*xy, CUBE_HALF + c.lift_height]
            mujoco.mj_forward(self.model, self.data)
            if not any(self._touching()):
                break
        self.q_target = q0.copy()
        self.step_count = 0
        self.prev_action = np.zeros(N_ACT)
        self._action_queue = deque([np.zeros(N_ACT)] * self.latency)
        self.q_prev = self.data.qpos[self.qpos_adr].copy()
        obs = self._get_obs()
        self.q_prev = obs[PICK_OBS_LAYOUT["qpos"]].astype(np.float64)  # zero velocity on the first observation
        obs[PICK_OBS_LAYOUT["qvel"]] = 0.0
        return obs, self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._action_queue.append(a)
        applied = self._action_queue.popleft()  # delayed by `latency` steps
        self.q_target = apply_action(self.q_target, applied[:N_ARM], self.cfg.max_delta, self.q_low, self.q_high)
        self.data.ctrl[self.act_ids] = self.q_target
        self.data.ctrl[self.gripper_act] = self.gripper_target(applied[N_ARM])
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        mujoco.mj_kinematics(self.model, self.data)
        self.step_count += 1
        info = self._info()
        reward = self.compute_reward(info, a)
        self.prev_action = a
        truncated = self.step_count >= self.cfg.episode_steps
        return self._get_obs(), reward, False, truncated, info

    def compute_reward(self, info: dict, action: np.ndarray) -> float:
        c = self.cfg
        reach = c.reach_weight * (1.0 - np.tanh(info["grip_to_cube"] / c.reach_scale))
        grasp = c.grasp_weight * float(info["grasped"])
        lift = c.lift_weight * min(max(info["lift"], 0.0) / c.lift_height, 1.0) * float(info["grasped"])
        bonus = c.success_bonus * float(info["is_success"])
        return float(reach + grasp + lift + bonus - c.action_penalty * float(np.sum(np.square(action))))

    def _info(self) -> dict:
        pf, pm, other = self._touching()
        lift = self.cube_lift()
        grasped = pf and pm
        return {
            "distance": max(0.0, self.cfg.lift_height - lift),  # how far from success [m]
            "is_success": bool(grasped and lift >= self.cfg.lift_height),
            "grasped": grasped,
            "lift": lift,
            "grip_to_cube": float(np.linalg.norm(self.cube_pos() - self.grip_pos())),
            "pad_contacts": int(pf) + int(pm),
            "other_contact": other,
            "latency": self.latency,
        }

    # ----------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._camera = mujoco.MjvCamera()
            self._camera.lookat[:] = [0.2, 0.0, 0.05]
            self._camera.distance, self._camera.azimuth, self._camera.elevation = 0.6, 150, -30
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
