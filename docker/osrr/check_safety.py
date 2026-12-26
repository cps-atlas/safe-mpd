#!/usr/bin/env python3
"""Independent safety check of saved trajectories (NumPy only, no planner code).

The vehicle outlines follow from the dimensions in MBDConfig. Overlap depth is
computed from exact rectangle-circle signed distances and a separating-axis test,
so an obstacle completely inside a vehicle outline is also found. Prints the numbers
next to Table I of the paper and, with --judge, the result line.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

L1, L2, LH = 3.23, 2.9, 1.15          # wheelbase, trailer length, hitch offset [m]
LF1, LR1, LF2, LR2 = 0.9, 1.848, 1.42, 3.225  # overhangs [m]
W1, W2 = 2.0, 2.5                     # widths [m]
HITCH_MAX = np.deg2rad(40.0)
TOL = 1e-3
V_MAX, DELTA_MAX, A_MAX, OMEGA_MAX, DT = 3.0, np.deg2rad(55.0), 2.0, 1.0, 0.25

# Table I: success %, safety violations %, computation time s (RTX 4090)
PAPER = {
    ("bicycle", "naive"): (100, 0, 0.327), ("tt", "naive"): (64, 36, 0.554),
    ("acc_tt", "naive"): (81, 19, 0.575), ("bicycle", "guidance"): (89, 4, 0.568),
    ("tt", "guidance"): (51, 43, 0.998), ("acc_tt", "guidance"): (80, 20, 0.991),
    ("bicycle", "safe"): (100, 0, 0.315), ("tt", "safe"): (100, 0, 0.579),
    ("acc_tt", "safe"): (98, 0, 1.631),
}


def outlines(states):
    """Vehicle rectangles as (centre, heading, half length, half width)."""
    pos, th1 = states[:, :2], states[:, 2]
    e1 = np.stack([np.cos(th1), np.sin(th1)], axis=1)
    boxes = [(pos + 0.5 * (L1 + LF1 - LR1) * e1, th1, 0.5 * (L1 + LF1 + LR1), 0.5 * W1)]
    if states.shape[1] > 3:
        th2 = states[:, 3]
        e2 = np.stack([np.cos(th2), np.sin(th2)], axis=1)
        axle = pos - LH * e1 - L2 * e2
        boxes.append((axle + 0.5 * (LF2 - LR2) * e2, th2, 0.5 * (LF2 + LR2), 0.5 * W2))
    return boxes


def circle_depth(box, circles):
    """Largest overlap depth of a moving rectangle with any circle, per state."""
    centre, heading, half_l, half_w = box
    rel = circles[None, :, :2] - centre[:, None, :]
    cos, sin = np.cos(heading)[:, None], np.sin(heading)[:, None]
    dx = np.abs(cos * rel[..., 0] + sin * rel[..., 1]) - half_l
    dy = np.abs(-sin * rel[..., 0] + cos * rel[..., 1]) - half_w
    outside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    signed = outside + np.minimum(np.maximum(dx, dy), 0)
    return np.max(circles[None, :, 2] - signed, axis=1)


def rectangle_depth(box, rectangle):
    """Overlap depth of a moving rectangle with a fixed one (separating axes)."""
    centre, heading, half_l, half_w = box
    ox, oy, width, height, angle = rectangle
    rel = np.array([ox, oy]) - centre
    depth = np.full(len(centre), np.inf)
    for base in (heading, heading + np.pi / 2, np.full_like(heading, angle),
                 np.full_like(heading, angle + np.pi / 2)):
        gap = np.abs(rel[:, 0] * np.cos(base) + rel[:, 1] * np.sin(base))
        reach = (half_l * np.abs(np.cos(base - heading)) + half_w * np.abs(np.sin(base - heading))
                 + 0.5 * width * np.abs(np.cos(base - angle))
                 + 0.5 * height * np.abs(np.sin(base - angle)))
        depth = np.minimum(depth, reach - gap)
    return depth


def violations(states, circles, rectangles):
    """Largest overlap depth [m] and largest hitch angle excess [rad]."""
    depth = -np.inf
    for box in outlines(states):
        depth = max(depth, circle_depth(box, circles).max())
        for rectangle in rectangles:
            depth = max(depth, rectangle_depth(box, rectangle).max())
    excess = -np.inf
    if states.shape[1] > 3:
        hitch = (states[:, 2] - states[:, 3] + np.pi) % (2 * np.pi) - np.pi
        excess = float(np.max(np.abs(hitch)) - HITCH_MAX)
    return float(depth), excess


def interpolate(states, parts=10):
    """Straight lines between time steps (constant velocities, as in an Euler step)."""
    fractions = np.arange(parts) / parts
    fine = states[:-1, None] + fractions[None, :, None] * np.diff(states, axis=0)[:, None]
    return np.concatenate([fine.reshape(-1, states.shape[1]), states[-1:]])


def euler_residual(states, actions):
    """Largest difference between the saved states and our own rollout step."""
    x = states[:-1]
    if x.shape[1] == 6:
        v, delta = np.clip(x[:, 4], -V_MAX, V_MAX), np.clip(x[:, 5], -DELTA_MAX, DELTA_MAX)
    else:
        v, delta = actions[:, 0] * V_MAX, actions[:, 1] * DELTA_MAX
    rates = [v * np.cos(x[:, 2]), v * np.sin(x[:, 2]), v / L1 * np.tan(delta)]
    if x.shape[1] > 3:
        phi = x[:, 2] - x[:, 3]
        rates.append(v / L2 * (np.sin(phi) - LH / L1 * np.cos(phi) * np.tan(delta)))
    if x.shape[1] == 6:
        rates += [actions[:, 0] * A_MAX, actions[:, 1] * OMEGA_MAX]
    error = np.abs(x + DT * np.stack(rates, axis=1) - states[1:])
    if x.shape[1] == 6:  # shield.patch keeps the speed in the state within V_MAX
        limited = np.clip(v + DT * rates[4], -V_MAX, V_MAX)
        error[:, 4] = np.minimum(error[:, 4], np.abs(limited - states[1:, 4]))
    return float(np.max(error))


def check_cell(path):
    """Compare the authors' flags of one cell with our own geometry."""
    data = np.load(path)
    summary = json.loads(path.with_suffix(".json").read_text())
    own, fine, worst, worst_fine, residual = [], [], -np.inf, -np.inf, 0.0
    for states, actions in zip(data["states"].astype(float), data["actions"].astype(float)):
        depth, excess = violations(states, data["circles"], data["rectangles"])
        own.append(depth > TOL or excess > TOL)
        worst = max(worst, depth)
        depth, excess = violations(interpolate(states), data["circles"], data["rectangles"])
        fine.append(depth > TOL or excess > TOL)
        worst_fine = max(worst_fine, depth)
        residual = max(residual, euler_residual(states, actions))
    flags = [r["collision"] or r["jackknife"] for r in summary["rows"]]
    summary.update(
        own=100.0 * float(np.mean(own)), fine=100.0 * float(np.mean(fine)),
        disagree=int(np.sum(np.array(own) != np.array(flags))),
        worst=worst, worst_fine=worst_fine, residual=residual)
    return summary


def judge(cells):
    """Pass criterion for the full table (see the replication log)."""
    problems = []
    for key, (success, _, _) in PAPER.items():
        cell = cells.get(key)
        if cell is None or cell["trials"] < 100:
            problems.append(f"{key} not run with 100 trials")
            continue
        model, method = key
        if method == "safe":
            if cell["violations"] > 0 or cell["own"] > 0:
                problems.append(f"C1 {key}")
            if cell["success"] < 95:
                problems.append(f"C2 {key}")
            continue
        safe = cells.get((model, "safe"))
        if model != "bicycle" and safe is not None and (
                safe["success"] - cell["success"] < 10 or cell["violations"] < 10):
            problems.append(f"C3 {key}")
        if abs(cell["success"] - success) > 15:
            problems.append(f"C4 {key}")
    return problems


def judge_demo(cells):
    """Short demo: every shielded plan is safe and at least 80 % reach the goal."""
    safe = {k: c for k, c in cells.items() if k[1] == "safe"}
    problems = [str(k) for k, c in safe.items()
                if c["violations"] > 0 or c["own"] > 0 or c["success"] < 80]
    return problems if safe else ["no shielded cell"]


def main():
    """Check all cells in a folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--judge", choices=["demo", "full"])
    args = parser.parse_args()
    cells = {}
    print("model    method    n   success (paper)  violations (paper)  own check  between steps"
          "  disagree  worst overlap  worst between  dyn. residual  time s (paper, RTX 4090)")
    for path in sorted(args.folder.glob("*.npz")):
        cell = check_cell(path)
        key = (cell["model"], cell["method"])
        cells[key] = cell
        paper = PAPER[key]
        print(f"{key[0]:8s} {key[1]:9s} {cell['trials']:3d} {cell['success']:5.0f} % ({paper[0]:3d} %)"
              f"   {cell['violations']:5.0f} % ({paper[1]:3d} %)     {cell['own']:5.0f} %"
              f"      {cell['fine']:5.0f} %       {cell['disagree']:3d}      {cell['worst']:8.4f} m"
              f"     {cell['worst_fine']:8.4f} m      {cell['residual']:.1e}"
              f"   {cell['time_mean']:.3f} +/- {cell['time_std']:.3f} ({paper[2]:.3f})")
    if args.judge is None:
        return 0
    problems = judge(cells) if args.judge == "full" else judge_demo(cells)
    print(f"[demo] RESULT: {'FAIL: ' + ', '.join(problems) if problems else 'PASS'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
