"""Vision reach: the reach task, but the target is a coloured object the policy must see.

The student policy gets a small camera image plus what the real arm reports about itself
(joint angles, their finite-difference velocity, the tip position from FK of those angles,
and its previous action). It never gets the target position: it has to find the object in
the image. The environment still computes the full state observation, which the state-based
teacher policy uses to label actions during distillation (see distill.py).

Each episode randomizes what the camera sees, so the policy doesn't latch onto one exact
picture: camera position, aim and field of view, light, table colour, arm shading, and the
object's size and shade. The physics and the success test are the reach task's.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from so101_rl.config import EnvConfig
from so101_rl.env import OBS_LAYOUT, SO101ReachEnv
from so101_rl.kinematics import ASSET_DIR

VISION_SCENE_XML = ASSET_DIR / "vision_reach_scene.xml"

# Proprioception: the parts of the reach observation the real arm can provide on its own.
PROPRIO_KEYS = ("qpos", "qvel", "ee_pos", "prev_action")
PROPRIO_DIM = sum(OBS_LAYOUT[k].stop - OBS_LAYOUT[k].start for k in PROPRIO_KEYS)


def proprio_from_obs(obs: np.ndarray) -> np.ndarray:
    """Student proprioception from a reach observation (works on a batch too)."""
    return np.concatenate([obs[..., OBS_LAYOUT[k]] for k in PROPRIO_KEYS], axis=-1).astype(np.float32)


@dataclass
class VisionConfig:
    image_size: int = 96  # square images, pixels
    # Camera ("webcam") nominal pose in the base frame [m]; lookat is the point it aims at.
    cam_pos: tuple[float, float, float] = (0.55, 0.0, 0.45)
    cam_lookat: tuple[float, float, float] = (0.17, 0.0, 0.06)
    cam_fovy: float = 55.0  # vertical field of view [deg]
    # Per-episode jitter (uniform +/-).
    cam_pos_jitter: float = 0.03  # [m]
    cam_lookat_jitter: float = 0.03  # [m]
    cam_fovy_jitter: float = 4.0  # [deg]
    # Target object: a cylinder standing on the table; the tip must reach its top centre.
    object_height: tuple[float, float] = (0.05, 0.08)  # [m], also the target height
    object_radius: tuple[float, float] = (0.015, 0.03)  # [m]
    # Where objects are placed: distance from the base axis and bearing from straight ahead,
    # kept inside the camera's view.
    object_dist: tuple[float, float] = (0.14, 0.32)  # [m]
    object_max_bearing_deg: float = 50.0
    object_rgb: tuple[float, float, float] = (0.9, 0.35, 0.1)  # orange
    object_rgb_jitter: float = 0.08
    table_rgb: tuple[float, float, float] = (0.55, 0.5, 0.45)
    table_rgb_jitter: float = 0.15
    light_diffuse: tuple[float, float] = (0.35, 0.9)
    light_pos_jitter: float = 0.4  # [m]
    arm_shade: tuple[float, float] = (0.7, 1.3)  # brightness scale on the arm's materials
    # The arm's colour is blended this far toward a random colour (the real arm's print
    # colour may differ from the model's yellow).
    arm_color_mix: tuple[float, float] = (0.0, 0.8)
    randomize: bool = True  # False = nominal look every episode (for checks and figures)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> VisionConfig:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def look_at_quat(pos: np.ndarray, lookat: np.ndarray) -> np.ndarray:
    """MuJoCo camera orientation (it looks along its -z, with +y up in the image)."""
    f = np.asarray(lookat, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).ravel())
    return quat


class SO101VisionReachEnv(SO101ReachEnv):
    SCENE_XML = VISION_SCENE_XML

    def __init__(self, config: EnvConfig | None = None, vision: VisionConfig | None = None, render_mode=None):
        super().__init__(config, render_mode=render_mode)
        self.vcfg = vision if vision is not None else VisionConfig()
        m = self.model
        self.cam_id = m.camera("webcam").id
        self.target_geom = m.geom("target_geom").id
        self.floor_geom = m.geom("floor").id
        self.light_id = m.light("key").id
        self._nominal_light_pos = m.light_pos[self.light_id].copy()
        self._nominal_mat_rgba = m.mat_rgba.copy()
        self._cam_renderer: mujoco.Renderer | None = None

        # Object tops: reachable, collision-free workspace points at object heights,
        # spread evenly over 3 cm cells in the table plane.
        ws = self._workspace_sampler
        lo, hi = self.vcfg.object_height
        dist = np.hypot(ws.p[:, 0], ws.p[:, 1])
        bearing = np.abs(np.degrees(np.arctan2(ws.p[:, 1], ws.p[:, 0])))
        keep = (ws.p[:, 2] >= lo) & (ws.p[:, 2] <= hi) & (bearing <= self.vcfg.object_max_bearing_deg)
        keep &= (dist >= self.vcfg.object_dist[0]) & (dist <= self.vcfg.object_dist[1])
        self._top_p, self._top_q = ws.p[keep], ws.q[keep]
        _, cell = np.unique(np.floor(self._top_p[:, :2] / 0.03).astype(np.int64), axis=0, return_inverse=True)
        cell = cell.ravel()
        order = np.argsort(cell, kind="stable")
        self._top_cells = np.split(order, np.cumsum(np.bincount(cell))[:-1])

    # ---------------------------------------------------------------- sampling
    def _sample_object_top(self, rng: np.random.Generator) -> np.ndarray:
        for _ in range(1000):
            members = self._top_cells[rng.integers(len(self._top_cells))]
            i = members[rng.integers(len(members))]
            if not self.kin.in_collision(self._top_q[i]):
                return self._top_p[i].copy()
        raise RuntimeError("Could not sample an object position.")

    def _randomize_look(self, rng: np.random.Generator, radius: float) -> None:
        m, v = self.model, self.vcfg
        r = v.randomize

        def jit(x, s, n=None):
            return np.asarray(x, float) + (rng.uniform(-s, s, size=n) if r else 0.0)

        pos = jit(v.cam_pos, v.cam_pos_jitter, 3)
        lookat = jit(v.cam_lookat, v.cam_lookat_jitter, 3)
        m.cam_pos[self.cam_id] = pos
        m.cam_quat[self.cam_id] = look_at_quat(pos, lookat)
        m.cam_fovy[self.cam_id] = float(jit(v.cam_fovy, v.cam_fovy_jitter))
        m.geom_rgba[self.floor_geom, :3] = np.clip(jit(v.table_rgb, v.table_rgb_jitter, 3), 0, 1)
        m.geom_rgba[self.target_geom, :3] = np.clip(jit(v.object_rgb, v.object_rgb_jitter, 3), 0, 1)
        diffuse = rng.uniform(*v.light_diffuse) if r else float(np.mean(v.light_diffuse))
        m.light_diffuse[self.light_id] = diffuse
        m.light_pos[self.light_id] = jit(self._nominal_light_pos, v.light_pos_jitter, 3)
        shade = rng.uniform(*v.arm_shade) if r else 1.0
        mix = rng.uniform(*v.arm_color_mix) if r else 0.0
        tint = rng.uniform(0.05, 0.95, size=3)
        base = self._nominal_mat_rgba[:, :3]
        m.mat_rgba[:, :3] = np.clip(((1 - mix) * base + mix * tint) * shade, 0, 1)
        height = self.target_pos[2]
        m.geom_size[self.target_geom, :2] = [radius, height / 2]
        m.geom_pos[self.target_geom] = [0.0, 0.0, -height / 2]

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        options = dict(options or {})
        super(SO101ReachEnv, self).reset(seed=seed)  # gym.Env.reset: seed self.np_random first
        rng = self.np_random
        if "target_pos" not in options:
            options["target_pos"] = self._sample_object_top(rng)
        radius = (
            float(rng.uniform(*self.vcfg.object_radius))
            if self.vcfg.randomize
            else float(np.mean(self.vcfg.object_radius))
        )
        obs, info = super().reset(seed=None, options=options)
        self._randomize_look(rng, radius)
        mujoco.mj_forward(self.model, self.data)
        return obs, info

    def camera_image(self) -> np.ndarray:
        """(H, W, 3) uint8 image from the webcam camera."""
        if self._cam_renderer is None:
            s = self.vcfg.image_size
            self._cam_renderer = mujoco.Renderer(self.model, s, s)
        self._cam_renderer.update_scene(self.data, camera=self.cam_id)
        return self._cam_renderer.render()

    def close(self):
        if self._cam_renderer is not None:
            self._cam_renderer.close()
            self._cam_renderer = None
        super().close()
