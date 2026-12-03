import json

import mujoco
import numpy as np
import pytest

import train
from so101_rl.config import DomainRandomization, PickConfig
from so101_rl.pick_env import CUBE_HALF, JAW_CONTYPE, PICK_OBS_DIM, PICK_OBS_LAYOUT, SO101PickEnv, load_pick_model
from so101_rl.pick_script import run_scripted
from so101_rl.tasks import config_from_dict, config_to_dict, env_class_for


@pytest.fixture(scope="module")
def env():
    e = SO101PickEnv()
    yield e
    e.close()


def test_model_jaw_meshes_only_touch_table_and_pads_exist():
    m = load_pick_model()
    pads = [m.geom("pad_fixed").id, m.geom("pad_moving").id]
    cube = m.geom("cube_geom").id
    floor = m.geom("floor").id
    for p in pads:
        assert m.geom_contype[p] & m.geom_conaffinity[cube]  # pads grip the cube
    jaws = [g for g in range(m.ngeom) if m.geom_contype[g] == JAW_CONTYPE]
    assert len(jaws) == 2
    for g in jaws:
        assert not (m.geom_contype[g] & m.geom_conaffinity[cube] or m.geom_contype[cube] & m.geom_conaffinity[g])
        assert m.geom_contype[g] & m.geom_conaffinity[floor]  # jaws still can't go through the table
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC


def test_reset_places_cube_on_table_untouched(env):
    for s in range(10):
        obs, info = env.reset(seed=s)
        assert obs.shape == (PICK_OBS_DIM,)
        c = env.cube_pos()
        assert c[2] == pytest.approx(CUBE_HALF)
        r, b = np.hypot(*c[:2]), np.degrees(np.arctan2(c[1], c[0]))
        assert env.cfg.cube_radius[0] <= r <= env.cfg.cube_radius[1] and abs(b) <= env.cfg.cube_max_bearing_deg
        assert info["pad_contacts"] == 0 and not info["other_contact"] and not info["is_success"]
        np.testing.assert_array_equal(obs[PICK_OBS_LAYOUT["qvel"]], 0.0)
    a = SO101PickEnv()
    np.testing.assert_array_equal(a.reset(seed=3)[0], env.reset(seed=3)[0])


def test_gripper_action_maps_to_range(env):
    c = env.cfg
    assert env.gripper_target(-1) == pytest.approx(c.gripper_closed)
    assert env.gripper_target(1) == pytest.approx(c.gripper_open)


def test_lift_without_grip_earns_nothing(env):
    env.reset(seed=0)
    # Teleport the cube up: lifted but not held -> no lift reward, no success.
    env.data.qpos[env.cube_qadr + 2] = CUBE_HALF + 0.08
    mujoco.mj_forward(env.model, env.data)
    info = env._info()
    assert info["lift"] > env.cfg.lift_height and not info["grasped"] and not info["is_success"]
    r = env.compute_reward(info, np.zeros(6))
    assert r <= env.cfg.reach_weight


def test_scripted_pick_succeeds_through_env_actions(env):
    """The simulated gripper can really hold and lift the cube (so a policy can learn to)."""
    results = [run_scripted(env, s) for s in range(6)]
    assert sum(r["is_success"] for r in results) >= 3
    best = max(results, key=lambda r: r["lift"])
    assert best["grasped"] and best["lift"] > env.cfg.lift_height


def test_domain_randomization_varies_cube_and_restores():
    e = SO101PickEnv(PickConfig(dr=DomainRandomization.sim2real()))
    masses = set()
    for s in range(5):
        e.reset(seed=s)
        masses.add(round(float(e.model.body_mass[e.cube_body]), 6))
    assert len(masses) > 1
    e.cfg.dr = DomainRandomization()
    e.reset(seed=0)
    assert e.model.body_mass[e.cube_body] == pytest.approx(0.02)


def test_config_round_trip_and_train_smoke(tmp_path):
    cfg = config_from_dict(json.loads(json.dumps(config_to_dict(PickConfig()))))
    assert isinstance(cfg, PickConfig) and env_class_for(cfg) is SO101PickEnv
    run_dir = train.main(
        ["--task", "pick", "--dr", "--timesteps", "128", "--n-envs", "1", "--n-steps", "64", "--batch-size", "64",
         "--n-epochs", "1", "--eval-freq", "1000000", "--checkpoint-freq", "1000000",
         "--logdir", str(tmp_path), "--run-name", "pick"]
    )  # fmt: skip
    saved = json.loads((run_dir / "env_config.json").read_text())
    assert saved["task"] == "pick" and saved["dr"]["enabled"]
