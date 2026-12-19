"""Level 13.6 - Diagnostic plots from verified results."""

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from verify_level12_inputs import (
    ROOT, RUNS, require, sha256, relative, read_json,
)

PINS = {
    "normalization": (
        RUNS / "coordinate-normalization-20261219-110102-313471"
        / "summary.json",
        "595567db9797f04ec784dcf3fb89123a6ee1e32bbeaf84721ffea0ec870c28ec"
    ),
    "alignment": (
        RUNS / "cross-branch-alignment-20261219-110424-132205"
        / "summary.json",
        "b3b2e78e768248e24c3074d69ea84f2bab948e7572d68b6069a37ee2b2c6a32b"
    ),
    "audit": (
        RUNS / "coordinate-alignment-audit-20261219-110828-680270"
        / "summary.json",
        "75888aa8104f6e302368bec9d298b119d1b15e70dc5e93d8b1b0b2fb284185bf"
    ),
}

data = {}

for name, (path, digest) in PINS.items():
    require(sha256(path) == digest,
            f"Source fingerprint mismatch: {name}")

    data[name] = read_json(path)

    require(data[name]["status"] == "PASS",
            f"Source not verified: {name}")

out = RUNS / (
    "coordinate-alignment-plots-"
    + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
)

out.mkdir(exist_ok=False)

# Plot 1: camera trajectory alignment comparison.

names = ["Learned", "SIFT"]
branches = ["learned", "sift"]

alignment = data["alignment"]["branches"]

before = [
    alignment[b]["before_center_errors"]["rmse"]
    for b in branches
]

after = [
    alignment[b]["after_center_errors"]["rmse"]
    for b in branches
]

relative_error = [
    100 * alignment[b]["relative_center_rmse"]
    for b in branches
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

x = np.arange(len(names))

axes[0].bar(x - 0.18, before, 0.36,
            label="Before", color="#94A3B8")

axes[0].bar(x + 0.18, after, 0.36,
            label="After", color="#178F78")

axes[0].set_xticks(x, names)
axes[0].set_yscale("log")
axes[0].set_ylabel("Camera-center RMSE (relative units)")
axes[0].set_title("Camera-center alignment")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.2)

axes[1].bar(names, relative_error,
            color=["#477DC0", "#94A3B8"])

axes[1].set_ylabel("RMSE / reference RMS spread (%)")
axes[1].set_title("Relative alignment residual")
axes[1].grid(axis="y", alpha=0.2)

fig.tight_layout()

plot1 = out / "camera_alignment_comparison.png"
fig.savefig(plot1, dpi=200)
plt.close(fig)

# Plot 2: normalization extent and reprojection invariance.

branches = ["sift", "learned", "hybrid"]

ratios = [
    100 * data["normalization"]["branches"][b]
    ["percentile_extent_over_full_extent"]
    for b in branches
]

audit = data["audit"]["transformation_results"]

labels = [
    "Hybrid norm.",
    "Learned norm.",
    "SIFT norm.",
    "Learned align.",
    "SIFT align.",
]

keys = [
    "original_to_normalized_hybrid",
    "original_to_normalized_learned",
    "original_to_normalized_sift",
    "normalized_to_aligned_learned",
    "normalized_to_aligned_sift",
]

errors = [
    audit[k]["max_projection_discrepancy_px"]
    for k in keys
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].bar(
    ["SIFT", "Learned", "Hybrid"],
    ratios,
    color=["#94A3B8", "#477DC0", "#178F78"],
)

axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Central/full extent (%)")
axes[0].set_title("Sensitivity to extreme point locations")
axes[0].grid(axis="y", alpha=0.2)

axes[1].barh(labels, errors, color="#178F78")

axes[1].set_xscale("log")
axes[1].axvline(
    1e-7, linestyle="--", color="#CB4545",
    label="Acceptance tolerance"
)

axes[1].set_xlabel("Maximum projection discrepancy (px)")
axes[1].set_title("Independent reprojection verification")
axes[1].legend()
axes[1].grid(axis="x", alpha=0.2)

fig.tight_layout()

plot2 = out / "normalization_invariance.png"
fig.savefig(plot2, dpi=200)
plt.close(fig)

hashes = {}

for path in (plot1, plot2):
    with Image.open(path) as image:
        image.verify()

    with Image.open(path) as image:
        image.load()

    hashes[relative(path)] = sha256(path)

summary = {
    "stage": "13.6",
    "status": "PASS",
    "source_summaries": {
        relative(p): digest for p, digest in PINS.values()
    },
    "plot_sha256": hashes,
    "plots_decoded": len(hashes),
    "runner_sha256": sha256(Path(__file__)),
}

summary_path = out / "summary.json"

with summary_path.open("x", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
    f.write("\n")

print("===== LEVEL 13 DIAGNOSTIC PLOTS: PASS =====")
print("Plots generated and decoded:", len(hashes))
print("Run:", relative(out))
print("Summary SHA256:", sha256(summary_path))
