#!/usr/bin/env python3
"""Test the shield of the acceleration-controlled tractor-trailer without the planner.

Random control sequences (constant for 1.25 s, plus noise) start from the 100 initial poses of
tests/stat_mbd.py and go through the authors' step function with the shield on. With
Theorem 1 of the paper no rollout can leave the safe set. The collision and hitch flags
are the authors' own; the depth of an overlap comes from check_safety.py. A GPU is not needed.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("SAFE_MPD_ROOT", "/workspace"))
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import check_safety  # noqa: E402
import jax  # noqa: E402
import run_table1  # noqa: E402
import stat_mbd  # noqa: E402

HORIZON, BLOCK = 50, 5


def main():
    """Run the random rollouts and print the share that leaves the safe set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-start", type=int, default=400, help="rollouts for each start")
    args = parser.parse_args()
    config = run_table1.make_config("acc_tt", "safe", 100)
    trials = stat_mbd.sample_initial_conditions(100, 42)
    env = stat_mbd.create_trial_environment(config, trials[0])
    first = env.reset(jax.random.PRNGKey(0))
    circles, rectangles = np.asarray(env.obs_circles, float), np.asarray(env.obs_rectangles, float)

    def rollout(start, controls):
        def step(state, control):
            state = env.step(state, control)
            q = state.pipeline_state
            unsafe = (env.check_obstacle_collision(q[:4], env.obs_circles, env.obs_rectangles)
                      | env.check_hitch_violation(q[:4]))
            return state, (unsafe, q)
        _, (unsafe, path) = jax.lax.scan(
            step, first.replace(pipeline_state=start, obs=start), controls)
        return unsafe.any(), path

    run = jax.jit(jax.vmap(rollout))
    total, unsafe_total, own, speed, begin = 0, 0, [], 0.0, time.time()
    for trial in trials:
        start = np.asarray(stat_mbd.create_trial_environment(config, trial).x0, np.float32)
        rng = np.random.default_rng(1000 + trial.trial_id)
        blocks = rng.uniform(-1, 1, (args.per_start, HORIZON // BLOCK, 2)) * np.array([1.5, 1.0])
        noise = rng.normal(0, 0.3, (args.per_start, HORIZON, 2))
        controls = np.clip(np.repeat(blocks, BLOCK, axis=1) + noise, -1, 1).astype(np.float32)
        unsafe, paths = map(np.asarray, run(np.tile(start, (args.per_start, 1)), controls))
        total += len(unsafe)
        unsafe_total += int(unsafe.sum())
        speed = max(speed, float(np.abs(paths[..., 4]).max()))
        own += [check_safety.violations(p.astype(float), circles, rectangles) for p in paths[unsafe]]
    depth, hitch = np.array(own).reshape(-1, 2).T
    print(f"[shield] {REPO}: {unsafe_total} of {total} shielded random rollouts leave the safe set "
          f"({100 * unsafe_total / total:.2f} %), overlap above 1 cm in "
          f"{int(np.sum(depth > 0.01))}, hitch angle more than 1 degree over the limit in "
          f"{int(np.sum(hitch > np.deg2rad(1.0)))}, largest speed in the state {speed:.1f} m/s, "
          f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
