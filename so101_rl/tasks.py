"""Task registry: which config and env class belong to each task name."""

from __future__ import annotations

from so101_rl.config import EnvConfig, PickConfig, PushConfig
from so101_rl.env import SO101ReachEnv
from so101_rl.pick_env import SO101PickEnv
from so101_rl.push_env import SO101PushEnv

TASKS = {
    "reach": (EnvConfig, SO101ReachEnv),
    "push": (PushConfig, SO101PushEnv),
    "pick": (PickConfig, SO101PickEnv),
}


def config_to_dict(cfg) -> dict:
    return {**cfg.to_dict(), "task": _task_of(cfg)}


def _task_of(cfg) -> str:
    return next(name for name, (cls, _) in TASKS.items() if isinstance(cfg, cls))


def config_from_dict(d: dict):
    """Rebuild a saved env_config.json. Files without a "task" key are reach configs."""
    task = d.get("task", "reach")
    return TASKS[task][0].from_dict(d)


def env_class_for(cfg):
    return TASKS[_task_of(cfg)][1]
