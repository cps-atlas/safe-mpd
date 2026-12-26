#!/usr/bin/env python3
"""Run cells of Table I of the Safe MPD paper and save every trajectory.

The trials, environments and success test come from the authors' tests/stat_mbd.py
(functions sample_initial_conditions, create_trial_environment and
evaluate_trial_result) with the configuration of its main(). Only the model and the
safety method change, with the switches listed in the README. SAFE_MPD_ROOT selects the
code: /workspace as released, /opt/patched with docker/osrr/shield.patch.
"""
import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("SAFE_MPD_ROOT", "/workspace"))
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import jax  # noqa: E402
import stat_mbd  # noqa: E402
from mbd.planners import mbd_planner  # noqa: E402

MODELS = {
    "bicycle": {"env_name": "kinematic_bicycle2d", "num_trailers": 0},
    "tt": {"env_name": "tt2d", "num_trailers": 1},
    "acc_tt": {"env_name": "acc_tt2d", "num_trailers": 1},
}
METHODS = {
    "naive": (False, False, False),
    "guidance": (False, False, True),
    "safe": (True, False, False),
}
# "release": main() of tests/stat_mbd.py at ff8d2b7. "september": the same function at commit
# aa09d8d (13 September 2025, before the ICRA deadline); values changed on 16 September.
WEIGHTS = {
    "release": {"terminal_reward_weight": 5.0, "terminal_reward_threshold": 20.0,
                "temp_sample": 0.00001, "k_switch": 3.0, "d_thr_factor": 1.0},
    "september": {"terminal_reward_weight": 10.0, "terminal_reward_threshold": 10.0,
                  "temp_sample": 0.0011091, "k_switch": 0.1, "d_thr_factor": 0.5},
}


def make_config(model, method, samples, seed=42, weights="release"):
    """Configuration of stat_mbd.main() for one model and one safety method."""
    shield, projection, guidance = METHODS[method]
    return mbd_planner.MBDConfig(
        seed=seed, case="parking", motion_preference=0, enable_demo=False,
        Nsample=samples, Hsample=50, Ndiffuse=100,
        render=False, save_animation=False, show_animation=False,
        save_denoising_animation=False, verbose=False,
        enable_shielded_rollout_collision=shield,
        enable_shielded_rollout_hitch=shield,
        enable_projection=projection, enable_guidance=guidance,
        steering_weight=0.01, reward_threshold=50.0, hitch_angle_weight=0.01,
        **WEIGHTS[weights], **MODELS[model])


def run_cell(model, method, trials, args, out):
    """Run all trials of one table cell; return its summary."""
    config = make_config(model, method, args.samples, args.planner_seed, args.weights)
    original_clear = mbd_planner.clear_jit_cache
    original_clear()  # the authors' cache key does not contain the method
    if not args.keep_cache_clearing:
        # With guidance the planner clears its cache after every trial, only for a
        # comparison plot. Keeping the cache saves the recompilation.
        mbd_planner.clear_jit_cache = lambda: None
    states, actions, rows = [], [], []
    for trial in trials:
        env = stat_mbd.create_trial_environment(config, trial)
        reward, controls, trajectory, timing = mbd_planner.run_diffusion(args=config, env=env)
        trajectory = np.asarray(trajectory)
        result = stat_mbd.evaluate_trial_result(trajectory, env)
        rows.append({
            "trial": trial.trial_id,
            "success": result["success"],
            "collision": result["collision"],
            "jackknife": result["jackknife"],
            "position_error": result["position_error"],
            "reward": float(reward),
            "time": timing["pure_diffusion_time"],
        })
        states.append(trajectory)
        actions.append(np.asarray(controls))
        print(f"[trial] {model} {method} {trial.trial_id} success={result['success']} "
              f"collision={result['collision']} jackknife={result['jackknife']} "
              f"error={result['position_error']:.2f} m time={rows[-1]['time']:.3f} s", flush=True)
    mbd_planner.clear_jit_cache = original_clear
    np.savez_compressed(
        out / f"{model}_{method}.npz", states=np.stack(states), actions=np.stack(actions),
        circles=np.asarray(env.obs_circles), rectangles=np.asarray(env.obs_rectangles),
        goal=np.asarray(env.xg))
    times = [r["time"] for r in rows]
    summary = {
        "model": model, "method": method, "trials": len(rows), "samples": args.samples,
        "planner_seed": args.planner_seed, "code": str(REPO),
        "weights": args.weights,
        "success": 100.0 * float(np.mean([r["success"] for r in rows])),
        "violations": 100.0 * float(np.mean([r["collision"] or r["jackknife"] for r in rows])),
        "time_mean": float(np.mean(times)), "time_std": float(np.std(times)),
        "time_median": float(np.median(times)), "device": str(jax.devices()[0]),
        "rows": rows,
    }
    (out / f"{model}_{method}.json").write_text(json.dumps(summary, indent=1))
    print(f"[cell] {model} {method}: success {summary['success']:.0f} %, violations "
          f"{summary['violations']:.0f} %, time {summary['time_mean']:.3f} +/- "
          f"{summary['time_std']:.3f} s, {len(rows)} trials on {summary['device']}", flush=True)


def main():
    """Parse the arguments and run the chosen cells."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--only", type=int, nargs="+", help="run only these trial numbers")
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42, help="seed of the initial conditions")
    parser.add_argument("--planner-seed", type=int, default=42, help="seed of the diffusion noise")
    parser.add_argument("--weights", default="release", choices=list(WEIGHTS),
                        help="cost weights and temperature")
    parser.add_argument("--keep-cache-clearing", action="store_true",
                        help="recompile after every guidance trial, as upstream does")
    parser.add_argument("--out", default=os.environ.get("OUT_DIR"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    out = Path(args.out or tempfile.mkdtemp(prefix="safe_mpd_"))
    out.mkdir(parents=True, exist_ok=True)
    trials = stat_mbd.sample_initial_conditions(args.trials, args.seed)
    if args.only:
        trials = [t for t in trials if t.trial_id in args.only]
    start = time.time()
    for model in args.models:
        for method in args.methods:
            run_cell(model, method, trials, args, out)
    print(f"[table1] finished in {time.time() - start:.0f} s, results in {out}")


if __name__ == "__main__":
    main()
