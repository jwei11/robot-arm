"""Run the vision reach student (distill.py) on the real SO-101 with a webcam.

The student sees only the webcam image plus the arm's own joint readings, and moves the
tip to the top of the object it sees. You place the object; the script never gets told
where it is.

DEFAULT IS DRY RUN: it connects, reads the arm and the webcam, and prints every command it
WOULD send, but sends nothing. Moving the arm requires --live plus typing YES. It uses the
same safety layers as run_real.py, plus a floor on the tip height (--min-tip-cm).

Examples (PowerShell, from the project folder):
  # 1. camera only, the arm is not touched: saves camera_check.png (webcam view next to
  #    the sim camera view) and prints where the student thinks the object is
  .\\.venv\\Scripts\\python.exe run_vision_real.py --camera-check
  # 2. no hardware at all: simulated arm and simulated camera, for testing this script
  .\\.venv\\Scripts\\python.exe run_vision_real.py --fake --trials 5
  # 3. dry run with the real arm and webcam (the arm doesn't move)
  .\\.venv\\Scripts\\python.exe run_vision_real.py
  # 4. real motion
  .\\.venv\\Scripts\\python.exe run_vision_real.py --live --trials 10

Use an object 5-8 cm tall, 3-6 cm wide, in a plain strong colour, that is fine to knock
over (in sim the object never collides, so the policy has not learned to avoid it).

Every run writes a report (--report): per trial, where the student thinks the object is,
where the tip ended up (from the measured joint angles), and with --measure, the object
top you measured by hand. Frames the student saw are saved with --save-frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

import run_real
from so101_rl.config import EnvConfig
from so101_rl.env import apply_action, build_observation
from so101_rl.kinematics import ARM_JOINTS
from so101_rl.mapping import DEFAULT_CALIBRATION, SimRealMapping, load_calibration
from so101_rl.vision import PROPRIO_DIM, SO101VisionReachEnv, VisionConfig, proprio_from_obs

FAKE_SEED = 200_000  # fake-mode object placements: unseen in training and in distill's eval


# ----------------------------------------------------------------------------- cameras
def preprocess(frame_bgr: np.ndarray, size: int, crop: tuple[int, int, int] | None = None) -> np.ndarray:
    """Webcam frame (H, W, 3) BGR -> (size, size, 3) RGB uint8, like the sim camera.
    crop = (x, y, side) in pixels; default is the centred square."""
    import cv2

    h, w = frame_bgr.shape[:2]
    if crop is None:
        side = min(h, w)
        x, y = (w - side) // 2, (h - side) // 2
    else:
        x, y, side = crop
        if x < 0 or y < 0 or x + side > w or y + side > h:
            raise ValueError(f"--crop {crop} does not fit in a {w}x{h} frame")
    sq = frame_bgr[y : y + side, x : x + side]
    return np.ascontiguousarray(
        cv2.cvtColor(cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    )


class Webcam:
    """OpenCV webcam. A background thread keeps only the newest frame, so the policy never
    acts on a stale buffered one."""

    def __init__(self, index: int, size: int, crop=None, width: int = 640, height: int = 480):
        import cv2

        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam {index}. Try --camera 1 (or 2).")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.size, self.crop = size, crop
        self._frame, self._lock, self._stop = None, threading.Lock(), False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        t_end = time.time() + 5.0
        while self.raw() is None:
            if time.time() > t_end:
                self.close()
                raise RuntimeError("Webcam opened but sent no frames.")
            time.sleep(0.05)

    def _loop(self) -> None:
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame

    def raw(self) -> np.ndarray | None:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def image(self) -> np.ndarray:
        return preprocess(self.raw(), self.size, self.crop)

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cap.release()


class SimCamera:
    """--fake: the sim camera of the vision env the fake arm lives in."""

    def __init__(self, env: SO101VisionReachEnv):
        self.env = env

    def image(self) -> np.ndarray:
        import mujoco

        mujoco.mj_forward(self.env.model, self.env.data)
        return self.env.camera_image()

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------- runner
class VisionRunner(run_real.Runner):
    def __init__(self, *args, min_tip_z: float = 0.04, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_tip_z = min_tip_z

    def run_student(self, student, camera, steps: int, frames: list | None = None) -> dict:
        """One reach. Returns the tip position and the student's guess of the object top
        (target head, averaged over the last 10 steps)."""
        import torch

        q_target = self.q_cmd.copy()
        prev_action = np.zeros(len(ARM_JOINTS))
        q_prev = self.read_q()
        guesses, blocked = [], 0
        for t in range(steps):
            img = camera.image()
            q_obs = self.read_q()
            ee = self.kin.fk(q_obs)
            obs = build_observation(q_obs, q_prev, self.dt, ee, np.zeros(3), prev_action)
            q_prev = q_obs
            with torch.no_grad():
                x = student.image_to_input(torch.as_tensor(img).unsqueeze(0))
                a, guess = student(x, torch.as_tensor(proprio_from_obs(obs)).unsqueeze(0))
            action = np.clip(a[0].numpy(), -1.0, 1.0)
            guesses.append(guess[0].numpy().astype(float))
            if frames is not None:
                frames.append(img)
            proposal = apply_action(q_target, action, self.cfg.max_delta, self.safety.low, self.safety.high)
            if self.kin.fk(proposal)[2] < self.min_tip_z:
                proposal = q_target  # tip-height floor: refuse the step, keep the last target
                blocked += 1
            q_target = self.command(proposal)
            prev_action = action
            if t % 10 == 0 or t == steps - 1:
                g = run_real.to_ruler_cm(guesses[-1]).round(1)
                tip = run_real.to_ruler_cm(self.kin.fk(self.read_q())).round(1)
                self.log(f"    step {t:3d}  object guess {g} cm  tip {tip} cm")
        if blocked:
            self.log(f"    tip-height floor refused {blocked} step(s)")
        guess = np.mean(guesses[-10:], axis=0)
        tip = self.kin.fk(self.read_q())
        return {"guess": guess, "tip": tip, "blocked_steps": blocked}


# ----------------------------------------------------------------------------- helpers
def load_run(student_path: Path):
    from so101_rl.student import load_student

    run_dir = student_path.parent
    vcfg = VisionConfig.from_dict(json.loads((run_dir / "vision_config.json").read_text()))
    cfg = run_real.find_env_config(student_path)
    return load_student(student_path, "cpu"), vcfg, cfg


def place_fake_object(env: SO101VisionReachEnv, seed: int) -> None:
    """New object placement and look, keeping the fake arm where it is."""
    import mujoco

    q = env.data.qpos[env.qpos_adr].copy()
    ctrl = env.data.ctrl[env.act_ids].copy()
    env.reset(seed=seed)
    env.data.qpos[env.qpos_adr] = q
    env.data.qvel[:] = 0.0
    env.data.ctrl[env.act_ids] = ctrl
    mujoco.mj_forward(env.model, env.data)


def camera_check(student, vcfg: VisionConfig, camera, seconds: float, image: Path, log=print) -> np.ndarray:
    """No arm: print the student's object guess and save the webcam view next to the sim view."""
    import imageio
    import torch

    t_end = time.time() + seconds
    img, guess = None, None
    log("Put the object in view. Ctrl+C to stop early.")
    try:
        while time.time() < t_end:
            img = camera.image()
            with torch.no_grad():
                _, g = student(student.image_to_input(torch.as_tensor(img).unsqueeze(0)), torch.zeros(1, PROPRIO_DIM))
            guess = g[0].numpy()
            log(f"student thinks the object top is at {run_real.to_ruler_cm(guess).round(1)} cm (ruler frame)")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    env = SO101VisionReachEnv(EnvConfig(), VisionConfig(**{**vcfg.to_dict(), "randomize": False, "image_size": 240}))
    env.reset(seed=0)
    sim = env.camera_image()
    env.close()
    if img is not None:
        import cv2

        web = cv2.resize(img, (240, 240), interpolation=cv2.INTER_NEAREST)
        imageio.imwrite(image, np.concatenate([web, sim], axis=1))
        log(
            f"Saved {image}: left = what the student sees from the webcam, right = the sim camera "
            "(arm at its start pose). Move the webcam until the two framings roughly match."
        )
    return guess


# ----------------------------------------------------------------------------- CLI
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", type=Path, default=Path("runs/vision_reach/student_best.pt"))
    p.add_argument("--camera", type=int, default=0, help="OpenCV webcam index")
    p.add_argument("--crop", type=int, nargs=3, metavar=("X", "Y", "SIDE"), help="square crop in webcam pixels")
    p.add_argument("--camera-check", action="store_true", help="webcam only, the arm is not used")
    p.add_argument("--seconds", type=float, default=30.0, help="--camera-check duration")
    p.add_argument("--port", default="COM20")
    p.add_argument("--robot-id", default="my_follower")
    p.add_argument("--calibration", type=Path, default=None, help=f"default: {DEFAULT_CALIBRATION}")
    p.add_argument("--live", action="store_true", help="actually move the arm (default: dry run)")
    p.add_argument("--fake", action="store_true", help="simulated arm and camera, no hardware")
    p.add_argument("--trials", type=int, default=5, help="reaches (you move the object between them)")
    p.add_argument("--steps", type=int, default=None, help="policy steps per reach (default: training episode)")
    p.add_argument(
        "--max-step-deg", type=float, default=1.5, help=f"per-step joint change (<= {run_real.HARD_MAX_STEP_DEG})"
    )
    p.add_argument("--max-relative-deg", type=float, default=5.0, help="LeRobot max_relative_target (deg)")
    p.add_argument("--min-tip-cm", type=float, default=4.0, help="the tip is never commanded below this height")
    p.add_argument("--measure", action="store_true", help="type in the measured object top after each reach")
    p.add_argument("--settle", type=float, default=0.5, help="seconds to hold before reading the final pose")
    p.add_argument("--save-frames", type=Path, default=None, help="folder for the frames the student saw")
    p.add_argument("--report", type=Path, default=Path("vision_report.json"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.max_step_deg <= 0 or args.max_step_deg > run_real.HARD_MAX_STEP_DEG:
        print(f"--max-step-deg must be in (0, {run_real.HARD_MAX_STEP_DEG}]")
        return 2
    if args.live and args.fake:
        print("--live and --fake are exclusive")
        return 2
    if args.min_tip_cm < 2.0:
        print("--min-tip-cm must be at least 2 (the table is at 0)")
        return 2
    if args.camera_check and (args.live or args.fake):
        print("--camera-check uses only the webcam; drop --live/--fake")
        return 2
    if not args.student.exists():
        print(f"student checkpoint not found: {args.student}")
        return 2

    student, vcfg, cfg = load_run(args.student)
    crop = tuple(args.crop) if args.crop else None

    if args.camera_check:
        cam = Webcam(args.camera, vcfg.image_size, crop)
        try:
            camera_check(student, vcfg, cam, args.seconds, Path("camera_check.png"))
        finally:
            cam.close()
        return 0

    dry_run = not args.live and not args.fake
    print(
        f"MODE: {'FAKE (simulated arm + camera)' if args.fake else 'LIVE - THE ARM WILL MOVE' if args.live else 'DRY RUN'}"
    )
    if args.live:
        print("Clear the workspace except the object, keep a hand near the power switch.")
        if input("Type YES to move the real arm: ").strip() != "YES":
            print("Aborted.")
            return 1

    fake_env = None
    if args.fake:
        cal = load_calibration(args.calibration or DEFAULT_CALIBRATION)
        mapping = SimRealMapping(cal)
        fake_env = SO101VisionReachEnv(cfg, vcfg)
        arm = run_real.FakeArm(mapping, start_q=np.array([0.0, -1.2, 1.2, 0.8, 0.0]), env=fake_env)
        camera = SimCamera(fake_env)
    else:
        camera = Webcam(args.camera, vcfg.image_size, crop)
        try:
            arm = run_real.LeRobotArm(args.port, args.robot_id, True, args.max_relative_deg, live=args.live)
        except Exception:
            camera.close()
            raise
        cal = arm.calibration() if args.calibration is None else load_calibration(args.calibration)
        mapping = SimRealMapping(cal)

    runner = VisionRunner(
        arm, mapping, cfg, max_step=np.radians(args.max_step_deg), dry_run=dry_run, min_tip_z=args.min_tip_cm / 100
    )
    steps = args.steps or cfg.episode_steps
    home = np.asarray(cfg.home_qpos, float)
    print(
        f"Start pose (sim deg): {np.degrees(runner.q_start).round(1)}  control {cfg.control_hz:.0f} Hz, {steps} steps"
    )
    if dry_run:
        print("Dry run: the arm stays still, so the webcam shows it not moving; only the printed commands matter.")
    if args.save_frames:
        args.save_frames.mkdir(parents=True, exist_ok=True)

    mode = "fake" if args.fake else "live" if args.live else "dry_run"
    report = {"mode": mode, "student": str(args.student), "steps": steps, "results": []}
    disable_torque_at_end = True
    try:
        runner.move_to(home, "home")
        for trial in range(args.trials):
            if args.fake:
                place_fake_object(fake_env, FAKE_SEED + trial)
            elif input(f"\nTrial {trial + 1}/{args.trials}: place the object, then Enter (q = quit): ").strip() == "q":
                break
            frames = [] if args.save_frames else None
            out = runner.run_student(student, camera, steps, frames)
            if not dry_run and args.settle > 0:
                time.sleep(args.settle)
                out["tip"] = runner.kin.fk(runner.read_q())
            r = {
                "trial": trial,
                "object_guess_ruler_cm": run_real.to_ruler_cm(out["guess"]).round(2).tolist(),
                "est_tip_ruler_cm": run_real.to_ruler_cm(out["tip"]).round(2).tolist(),
                "tip_to_guess_cm": round(float(np.linalg.norm(out["tip"] - out["guess"])) * 100, 2),
                "blocked_steps": out["blocked_steps"],
            }
            if fake_env is not None:
                true = fake_env.target_pos
                r["object_true_ruler_cm"] = run_real.to_ruler_cm(true).round(2).tolist()
                r["est_error_cm"] = round(float(np.linalg.norm(out["tip"] - true)) * 100, 2)
                r["guess_error_cm"] = round(float(np.linalg.norm(out["guess"] - true)) * 100, 2)
            print(
                f"    object guess {r['object_guess_ruler_cm']} cm, tip {r['est_tip_ruler_cm']} cm"
                + (f", error to the true object {r['est_error_cm']:.1f} cm" if "est_error_cm" in r else "")
            )
            if args.measure and not dry_run:
                while True:
                    try:
                        m = run_real.parse_measurement(input("    measured object top x y z [cm] (Enter = skip): "))
                        break
                    except ValueError as e:
                        print(f"    {e}")
                if m is not None:
                    true = run_real.from_ruler_cm(m)
                    r["object_measured_ruler_cm"] = m.round(2).tolist()
                    r["est_error_cm"] = round(float(np.linalg.norm(out["tip"] - true)) * 100, 2)
                    r["guess_error_cm"] = round(float(np.linalg.norm(out["guess"] - true)) * 100, 2)
                    print(f"    tip error {r['est_error_cm']:.1f} cm, object guess off by {r['guess_error_cm']:.1f} cm")
            if frames:
                import imageio

                path = args.save_frames / f"trial{trial:02d}.mp4"
                imageio.mimsave(path, frames, fps=cfg.control_hz)
                r["frames"] = str(path)
            report["results"].append(r)
            errs = [x["est_error_cm"] for x in report["results"] if "est_error_cm" in x]
            if errs:
                report["summary"] = {
                    "trials_with_error": len(errs),
                    "median_error_cm": round(float(np.median(errs)), 2),
                    "within_2cm": int(sum(e <= 2.0 for e in errs)),
                }
            args.report.write_text(json.dumps(report, indent=2))  # after every trial: survives Ctrl+C
            runner.move_to(home, "home")
        runner.move_to(runner.q_start, "start pose")
        print(f"\nReport: {args.report}")
        if "summary" in report:
            print(json.dumps(report["summary"], indent=2))
    except KeyboardInterrupt:
        print("\nCtrl+C: stopping policy, returning slowly to the start pose (Ctrl+C again to hold here).")
        try:
            runner.move_to(runner.q_start, "start pose")
        except KeyboardInterrupt:
            print("\nSecond Ctrl+C: holding current pose; torque stays ON. Power the arm off when ready.")
            if not dry_run:
                try:
                    arm.send(mapping.sim_to_real(runner.read_q()) | {"gripper.pos": runner.gripper_hold})
                except Exception as e:  # noqa: BLE001 - best effort hold
                    print(f"hold command failed: {e}")
            disable_torque_at_end = False
    finally:
        arm.close(disable_torque=disable_torque_at_end)
        camera.close()
        if fake_env is not None:
            fake_env.close()
        print("Disconnected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
