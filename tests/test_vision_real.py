"""run_vision_real.py logic, without hardware or a webcam."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import run_real
import run_vision_real as rv
from so101_rl.config import EnvConfig
from so101_rl.mapping import SimRealMapping
from so101_rl.student import StudentPolicy, save_student
from so101_rl.vision import PROPRIO_DIM, SO101VisionReachEnv, VisionConfig


def test_preprocess_center_crop_and_rgb():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :80] = (255, 0, 0)  # blue in BGR, outside the centred 480x480 square
    frame[:, 80:560] = (0, 0, 255)  # red in BGR
    img = rv.preprocess(frame, 32)
    assert img.shape == (32, 32, 3) and img.dtype == np.uint8
    np.testing.assert_array_equal(img[0, 0], [255, 0, 0])  # red in RGB; blue edge cropped away
    assert rv.preprocess(frame, 16, crop=(0, 0, 100))[0, 0, 2] == 255  # explicit crop keeps the blue edge
    with pytest.raises(ValueError):
        rv.preprocess(frame, 16, crop=(600, 0, 100))


class DownStudent:
    """Stub student: always pushes shoulder and elbow toward the table."""

    image_to_input = staticmethod(StudentPolicy.image_to_input)

    def __call__(self, img, proprio):
        assert proprio.shape == (1, PROPRIO_DIM)
        return torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]]), torch.zeros(1, 3)


def test_tip_floor_and_safety_limits(calibration):
    mapping = SimRealMapping(calibration)
    env = SO101VisionReachEnv(EnvConfig(), VisionConfig(image_size=32))
    arm = run_real.FakeArm(mapping, start_q=np.array([0.0, -1.2, 1.2, 0.8, 0.0]), env=env)
    max_step = np.radians(1.5)
    r = rv.VisionRunner(arm, mapping, EnvConfig(control_hz=1000), max_step, False, log=lambda s: None, min_tip_z=0.08)
    r.move_to(np.asarray(EnvConfig().home_qpos), "home")
    n_before = len(arm.sent)
    out = r.run_student(DownStudent(), rv.SimCamera(env), steps=80)
    sent = np.array([mapping.real_to_sim(a) for a in arm.sent])
    assert np.all(sent >= r.safety.low - 1e-9) and np.all(sent <= r.safety.high + 1e-9)
    assert np.abs(np.diff(sent, axis=0)).max() <= max_step + 1e-9
    assert min(r.kin.fk(q)[2] for q in sent[n_before:]) >= 0.08 - 1e-9  # never commanded below the floor
    assert out["blocked_steps"] > 0
    env.close()


class NoSendArm:
    def __init__(self, mapping):
        self.mapping = mapping

    def read(self):
        return self.mapping.sim_to_real(np.zeros(5)) | {"gripper.pos": 10.0}

    def send(self, action):
        raise AssertionError("dry run must never send")


def test_dry_run_never_sends(calibration):
    mapping = SimRealMapping(calibration)
    env = SO101VisionReachEnv(EnvConfig(), VisionConfig(image_size=32))
    env.reset(seed=0)
    logs = []
    r = rv.VisionRunner(NoSendArm(mapping), mapping, EnvConfig(control_hz=1000), np.radians(1.5), True, logs.append)
    r.run_student(DownStudent(), rv.SimCamera(env), steps=5)
    assert any(s.startswith("DRY-RUN would send") for s in logs)
    env.close()


@pytest.fixture
def student_run(tmp_path):
    save_student(StudentPolicy(PROPRIO_DIM), tmp_path / "student_best.pt")
    (tmp_path / "vision_config.json").write_text(json.dumps(VisionConfig(image_size=32).to_dict()))
    (tmp_path / "env_config.json").write_text(json.dumps(EnvConfig(control_hz=100).to_dict()))
    return tmp_path / "student_best.pt"


def test_fake_run_end_to_end(student_run, tmp_path):
    report = tmp_path / "report.json"
    frames = tmp_path / "frames"
    calib = str(Path(__file__).parent / "data" / "my_follower.json")  # not the local LeRobot cache
    args = ["--student", str(student_run), "--fake", "--trials", "2", "--steps", "5", "--calibration", calib]
    assert rv.main([*args, "--report", str(report), "--save-frames", str(frames)]) == 0
    rep = json.loads(report.read_text())
    assert rep["mode"] == "fake" and len(rep["results"]) == 2
    assert all("est_error_cm" in r and "object_guess_ruler_cm" in r for r in rep["results"])
    assert (frames / "trial00.mp4").exists()


def test_cli_gates(student_run):
    s = ["--student", str(student_run)]
    assert rv.main([*s, "--live", "--fake"]) == 2
    assert rv.main([*s, "--max-step-deg", "10"]) == 2
    assert rv.main([*s, "--min-tip-cm", "1"]) == 2
    assert rv.main([*s, "--camera-check", "--fake"]) == 2
    assert rv.main(["--student", "missing.pt"]) == 2
    assert rv.parse_args([]).live is False  # dry run by default
