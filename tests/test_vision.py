import json

import mujoco
import numpy as np
import pytest
import torch

import distill
import train
from so101_rl.env import OBS_LAYOUT
from so101_rl.student import StudentPolicy, augment, load_student, save_student
from so101_rl.vision import PROPRIO_DIM, PROPRIO_KEYS, SO101VisionReachEnv, VisionConfig, look_at_quat, proprio_from_obs


@pytest.fixture(scope="module")
def env():
    e = SO101VisionReachEnv(vision=VisionConfig(image_size=64))
    yield e
    e.close()


def test_image_and_proprio(env):
    obs, _ = env.reset(seed=0)
    img = env.camera_image()
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8
    assert img.std() > 5  # not a blank frame
    prop = proprio_from_obs(obs)
    assert prop.shape == (PROPRIO_DIM,) == (18,)
    np.testing.assert_array_equal(prop[:5], obs[OBS_LAYOUT["qpos"]])
    np.testing.assert_array_equal(prop[-5:], obs[OBS_LAYOUT["prev_action"]])
    # The student never gets the target position.
    assert "target_pos" not in PROPRIO_KEYS and "ee_to_target" not in PROPRIO_KEYS


def test_object_stands_on_table_and_is_reachable_placement(env):
    for s in range(10):
        env.reset(seed=s)
        top = env.target_pos
        g = env.target_geom
        r, half = env.model.geom_size[g, :2]
        bottom = env.data.geom_xpos[g][2] - half
        assert bottom == pytest.approx(0.0, abs=1e-6)
        assert top[2] == pytest.approx(2 * half)
        lo, hi = env.vcfg.object_height
        assert lo <= top[2] <= hi
        assert abs(np.degrees(np.arctan2(top[1], top[0]))) <= env.vcfg.object_max_bearing_deg


def test_seeding_is_deterministic_and_look_varies():
    a = SO101VisionReachEnv(vision=VisionConfig(image_size=32))
    b = SO101VisionReachEnv(vision=VisionConfig(image_size=32))
    a.reset(seed=5)
    b.reset(seed=5)
    np.testing.assert_array_equal(a.camera_image(), b.camera_image())
    np.testing.assert_array_equal(a.target_pos, b.target_pos)
    b.reset(seed=6)
    assert not np.array_equal(a.camera_image(), b.camera_image())


def test_camera_looks_at_its_lookat_point():
    pos, lookat = np.array([0.55, 0.1, 0.45]), np.array([0.17, -0.05, 0.06])
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, look_at_quat(pos, lookat))
    view = -mat.reshape(3, 3)[:, 2]  # MuJoCo cameras look along their -z axis
    np.testing.assert_allclose(view, (lookat - pos) / np.linalg.norm(lookat - pos), atol=1e-9)
    assert mat.reshape(3, 3)[2, 1] > 0  # image "up" points upward in the world


def test_student_shapes_and_save_load(tmp_path):
    model = StudentPolicy(PROPRIO_DIM)
    imgs = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8)
    x = StudentPolicy.image_to_input(imgs)
    assert augment(x).shape == x.shape
    a, t = model(x, torch.zeros(4, PROPRIO_DIM))
    assert a.shape == (4, 5) and t.shape == (4, 3)
    assert torch.all(a.abs() <= 1)
    save_student(model, tmp_path / "s.pt")
    back = load_student(tmp_path / "s.pt")
    img, prop = imgs[0].numpy(), np.zeros(PROPRIO_DIM, np.float32)
    model.eval()
    np.testing.assert_allclose(back.act(img, prop), model.act(img, prop), atol=1e-6)


def test_distill_runs_end_to_end(tmp_path):
    teacher_dir = train.main(
        ["--task", "reach", "--timesteps", "128", "--n-envs", "1", "--n-steps", "64", "--batch-size", "64",
         "--n-epochs", "1", "--eval-freq", "1000000", "--checkpoint-freq", "1000000",
         "--logdir", str(tmp_path), "--run-name", "teacher"]
    )  # fmt: skip
    run_dir = distill.main(
        ["--teacher", str(teacher_dir / "final_model.zip"), "--logdir", str(tmp_path), "--run-name", "student",
         "--rounds", "1", "--round0-episodes", "2", "--episodes-per-round", "2", "--steps-per-round", "3",
         "--batch-size", "8", "--eval-episodes", "2", "--image-size", "32", "--n-workers", "1", "--device", "cpu"]
    )  # fmt: skip
    hist = json.loads((run_dir / "history.json").read_text())
    assert [r["round"] for r in hist["rounds"]] == [0, 1]
    assert hist["rounds"][-1]["frames"] == 4 * 100
    assert (run_dir / "student_best.pt").exists()
    load_student(run_dir / "student_best.pt")
