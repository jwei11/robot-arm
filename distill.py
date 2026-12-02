"""Distill the state-based reach policy (teacher) into an image-based policy (student).

The teacher sees the exact target position; the student sees only a camera image plus the
arm's own joint readings, so it has to find the target object in the image. Training is
DAgger (Ross et al., 2011):

  round 0   the teacher drives (with a little action noise for variety); every frame is
            recorded with the teacher's clean action as the label
  round k   the student drives (the teacher takes over for whole episodes with
            probability beta_k = 0.5**k); the teacher labels every frame the student
            visits, so the student learns to recover from its own mistakes

After each round the student is retrained on all data so far and scored on held-out
targets (success = tip within 2 cm of the object's top, as in the reach task).

Example (PowerShell):
  .\\.venv\\Scripts\\python.exe distill.py --teacher runs\\ppo_reach_ws\\best_model.zip --run-name vision_reach
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from so101_rl.student import StudentPolicy, augment, load_student, save_student
from so101_rl.vision import PROPRIO_DIM, SO101VisionReachEnv, VisionConfig, proprio_from_obs

EVAL_SEED = 100_000  # held-out episodes; data collection uses seeds below this

# ---------------------------------------------------------------- worker side
_W: dict = {}


def _init_worker(teacher_path: str, env_cfg: dict, vision_cfg: dict) -> None:
    from stable_baselines3 import PPO

    from so101_rl.tasks import config_from_dict

    torch.set_num_threads(1)
    _W["env"] = SO101VisionReachEnv(config_from_dict(env_cfg), VisionConfig.from_dict(vision_cfg))
    _W["teacher"] = PPO.load(teacher_path, device="cpu")
    _W["student_path"], _W["student"] = None, None


def _student(path: str | None):
    if path is not None and _W["student_path"] != path:
        _W["student"], _W["student_path"] = load_student(path, "cpu"), path
    return _W["student"]


def run_episode(job: dict) -> dict:
    """job: seed, mode ("teacher" | "student"), student_path, beta, noise, record."""
    env, teacher = _W["env"], _W["teacher"]
    rng = np.random.default_rng(job["seed"] + 7)
    student = _student(job.get("student_path"))
    use_teacher = job["mode"] == "teacher" or rng.random() < job.get("beta", 0.0)
    obs, info = env.reset(seed=job["seed"])
    imgs, props, labels = [], [], []
    for _ in range(env.cfg.episode_steps):
        img, prop = env.camera_image(), proprio_from_obs(obs)
        label = None
        if job["record"] or use_teacher:
            label = np.clip(teacher.predict(obs, deterministic=True)[0], -1.0, 1.0)
        if use_teacher:
            act = np.clip(label + rng.normal(0.0, job.get("noise", 0.0), label.shape), -1.0, 1.0)
        else:
            act = student.act(img, prop)
        if job["record"]:
            imgs.append(img)
            props.append(prop)
            labels.append(label)
        obs, _, _, _, info = env.step(act)
    out = {"success": bool(info["is_success"]), "distance": float(info["distance"])}
    if job["record"]:
        out.update(
            images=np.stack(imgs),
            proprio=np.stack(props),
            actions=np.stack(labels).astype(np.float32),
            target=np.repeat(env.target_pos[None].astype(np.float32), len(imgs), axis=0),
        )
    return out


# ------------------------------------------------------------------ main side
class Dataset:
    def __init__(self):
        self.parts: dict[str, list[np.ndarray]] = {k: [] for k in ("images", "proprio", "actions", "target")}
        self.cache: dict[str, np.ndarray] | None = None

    def add(self, ep: dict) -> None:
        for k in self.parts:
            self.parts[k].append(ep[k])
        self.cache = None

    def arrays(self) -> dict[str, np.ndarray]:
        if self.cache is None:
            self.cache = {k: np.concatenate(v) for k, v in self.parts.items()}
            self.parts = {k: [a] for k, a in self.cache.items()}  # keep one copy only
        return self.cache

    def __len__(self) -> int:
        return sum(len(a) for a in self.parts["actions"])


def collect(pool, jobs: list[dict], data: Dataset | None) -> dict:
    succ, dist = [], []
    for ep in pool.imap_unordered(run_episode, jobs, chunksize=4):
        succ.append(ep["success"])
        dist.append(ep["distance"])
        if data is not None:
            data.add(ep)
    return {"success_rate": float(np.mean(succ)), "median_final_distance_cm": float(np.median(dist) * 100)}


def train_round(model, opt, data: Dataset, steps: int, batch: int, aux_weight: float, device: str, gen) -> float:
    arr = data.arrays()
    n = len(arr["actions"])
    model.train()
    losses = []
    for _ in range(steps):
        idx = np.sort(gen.integers(0, n, batch))
        img = StudentPolicy.image_to_input(torch.from_numpy(arr["images"][idx]).to(device, non_blocking=True))
        img = augment(img)
        prop = torch.from_numpy(arr["proprio"][idx]).to(device)
        act = torch.from_numpy(arr["actions"][idx]).to(device)
        tgt = torch.from_numpy(arr["target"][idx]).to(device)
        pred_a, pred_t = model(img, prop)
        loss = F.mse_loss(pred_a, act) + aux_weight * F.mse_loss(pred_t * 10, tgt * 10)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    return float(np.mean(losses[-200:]))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--run-name", default="vision_reach")
    p.add_argument("--logdir", type=Path, default=Path("runs"))
    p.add_argument("--rounds", type=int, default=8, help="DAgger rounds after round 0")
    p.add_argument("--round0-episodes", type=int, default=1500)
    p.add_argument("--episodes-per-round", type=int, default=600)
    p.add_argument("--teacher-noise", type=float, default=0.2, help="action noise while the teacher drives")
    p.add_argument("--steps-per-round", type=int, default=8000, help="gradient steps after each round")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aux-weight", type=float, default=1.0, help="weight of the target-position head")
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--n-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv=None) -> Path:
    args = parse_args(argv)
    run_dir = args.logdir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    gen = np.random.default_rng(args.seed)

    teacher_dir = args.teacher.parent
    env_cfg = json.loads((teacher_dir / "env_config.json").read_text())
    vision = VisionConfig(image_size=args.image_size)
    (run_dir / "env_config.json").write_text(json.dumps(env_cfg, indent=2))
    (run_dir / "vision_config.json").write_text(json.dumps(vision.to_dict(), indent=2))
    (run_dir / "train_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    model = StudentPolicy(PROPRIO_DIM).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    data = Dataset()
    history, best = [], -1.0
    seed_base = args.seed * 1_000_000  # different --seed values never share episodes
    next_seed = seed_base
    eval_jobs = [{"seed": EVAL_SEED + i, "mode": "student", "record": False} for i in range(args.eval_episodes)]
    t0 = time.time()

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.n_workers, _init_worker, (str(args.teacher), env_cfg, vision.to_dict())) as pool:
        teacher_eval = collect(pool, [{**j, "mode": "teacher"} for j in eval_jobs], None)
        print(f"teacher on held-out targets: {teacher_eval}", flush=True)
        for rnd in range(args.rounds + 1):
            n_eps = args.round0_episodes if rnd == 0 else args.episodes_per_round
            # A new file per round: workers reload the student only when the path changes.
            student_path = str(run_dir / f"student_round{rnd - 1}.pt") if rnd > 0 else None
            jobs = [
                {
                    "seed": next_seed + i,
                    "mode": "teacher" if rnd == 0 else "student",
                    "student_path": student_path,
                    "beta": 0.5**rnd,
                    "noise": args.teacher_noise,
                    "record": True,
                }
                for i in range(n_eps)
            ]
            next_seed += n_eps
            tc = time.time()
            driving = collect(pool, jobs, data)
            tc = time.time() - tc
            tt = time.time()
            loss = train_round(
                model, opt, data, args.steps_per_round, args.batch_size, args.aux_weight, args.device, gen
            )
            tt = time.time() - tt
            save_student(model, run_dir / "student_latest.pt")
            save_student(model, run_dir / f"student_round{rnd}.pt")
            ev = collect(
                pool, [{**j, "student_path": str(run_dir / f"student_round{rnd}.pt")} for j in eval_jobs], None
            )
            row = {
                "round": rnd,
                "frames": len(data),
                "collect_success": driving["success_rate"],
                "loss": loss,
                "eval": ev,
                "collect_s": round(tc, 1),
                "train_s": round(tt, 1),
                "elapsed_min": round((time.time() - t0) / 60, 1),
            }
            history.append(row)
            (run_dir / "history.json").write_text(json.dumps({"teacher": teacher_eval, "rounds": history}, indent=2))
            if ev["success_rate"] >= best:
                best = ev["success_rate"]
                save_student(model, run_dir / "student_best.pt")
            print(json.dumps(row), flush=True)
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best held-out success {best * 100:.1f}%. Saved to {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
