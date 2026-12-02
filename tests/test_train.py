"""End-to-end smoke tests: train.py runs for each task and writes a loadable model."""

import json

import pytest

import train
from so101_rl.config import DomainRandomization


@pytest.mark.parametrize(
    "extra",
    [
        ["--task", "reach"],
        ["--task", "push"],
        ["--task", "push", "--curriculum"],
        ["--task", "push", "--reward", "v1"],
        ["--task", "push", "--dr"],
        ["--task", "push", "--dr", "--dr-off", "block_noise", "arm"],
    ],
)
def test_train_runs_and_saves(tmp_path, extra):
    argv = [
        *extra,
        "--timesteps", "128",
        "--n-envs", "1",
        "--n-steps", "64",
        "--batch-size", "64",
        "--n-epochs", "1",
        "--eval-freq", "1000000",
        "--checkpoint-freq", "1000000",
        "--logdir", str(tmp_path),
        "--run-name", "smoke",
    ]  # fmt: skip
    run_dir = train.main(argv)
    assert (run_dir / "final_model.zip").exists()
    saved = json.loads((run_dir / "env_config.json").read_text())
    assert saved["task"] == extra[1]
    if "v1" in extra:
        assert saved["reward_version"] == "v1" and saved["push_linear"] == 3.0
    if "--curriculum" in extra:
        assert json.loads((run_dir / "curriculum.json").read_text())[0]["stage"] == 0
    assert saved.get("dr", {}).get("enabled", False) == ("--dr" in extra)
    if "--dr-off" in extra:
        assert saved["dr"]["block_pos_noise_std"] == 0.0 and saved["dr"]["obs_noise_std"] == 0.0
        assert saved["dr"]["block_mass_scale"] == list(DomainRandomization.sim2real().block_mass_scale)


def test_dr_groups_cover_every_randomized_item():
    from dataclasses import asdict

    full = asdict(DomainRandomization.sim2real())
    off = asdict(DomainRandomization.sim2real().without(*DomainRandomization.GROUPS))
    assert off == asdict(DomainRandomization(enabled=True))  # all groups off = nothing randomized
    for g in DomainRandomization.GROUPS:
        changed = {k for k, v in asdict(DomainRandomization.sim2real().without(g)).items() if v != full[k]}
        assert changed == set(DomainRandomization.GROUPS[g])


def test_dr_off_needs_dr(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--task", "push", "--dr-off", "arm", "--logdir", str(tmp_path)])


def test_curriculum_rejected_for_reach(tmp_path):
    with pytest.raises(SystemExit):
        train.main(["--task", "reach", "--curriculum", "--logdir", str(tmp_path)])
