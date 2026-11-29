#!/usr/bin/env python3
"""Experiment S3: degree-two target plus 10% degree-four L2 energy.
Default: d=5, width 64, one hidden layer, 12000 training points, 65536 test points,
12000 full-batch Adam updates, tau={1,2,5,10}, four paired repeats (148 tasks).
Y3=sqrt(0.9)*Y_S2+sqrt(0.1)*sqrt(3465)*x1*x2*x3*x4 has L2 norm one.
Train g against Y3. Report f=c*g with c=(0.9/xi2+0.1/xi4)^(-1/2).
Free hidden weights/biases and every output parameter remain unconstrained.
Data, initialization, Adam, test evaluation, bootstrap and plots retain S2 rules.

python -u sphere_relu_S3.py
python -u sphere_relu_S3.py --smoke-test
python -u sphere_relu_S3.py --resume RUN_DIR
python -u sphere_relu_S3.py --analyze-only RUN_DIR
python -u sphere_relu_S3.py --verify-run RUN_DIR

load_best_model(path) restores g; load_s3_model(path) restores the scaled f.
load_s1_model and load_s2_model remain compatibility aliases.
Only numpy, matplotlib and torch are required; no local helper modules.
--legacy exposes the unchanged embedded reference implementation.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import copy
import hashlib
import json
import math
import shutil
import sys
import time
import warnings
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
# ================== 实际两层实验配置：优先只修改这里 ==================
# --widths / --epochs 等命令行参数会覆盖这里的默认值。
# --smoke-test 使用小规模自检；--legacy 使用独立保留的参考实现。
CONFIG = {
    "experiment_id": "S3",
    "widths": [64],
    "trainable_lists": {64: [0,1,2,3,4,5,6,7, 8,9,10,11, 12,13,14,15, 16,17,18,19, 20, 24, 32, 48, 64]},
    "depths": [2],  # TOTAL depth: one hidden layer plus output.
    "targets": ["mixed_2_4"],
    "initializations": ["leverage"],
    "input_dim": 5,
    "tau_list": [1.2, 7.0,7.5, 8.0],
    #"tau_list": [1.0,1.5, 2.0, 2.5, 3.0, 3.5,4.0, 5.0,8.0,9.0, 10.0],
    "repeats": 21,
    "n_data": 12000,  # Full-batch training samples.
    "n_test": 65536,
    "epochs": 12000,  # Adam updates, independent of n_data.
    "base_seed": 42,  # Model seed = 43 + 100 * repeat.
    "dataset_seed": 20261010,
    "test_seed": 20261011,
    "first_layer_seed_offset": 200000,
    "init_gain": math.sqrt(2.0),
    "first_layer_radius": 1.0,
    "lr": 1e-3, "min_lr": 1e-6,
    "lr_factor": 0.5, "lr_patience": 400, "lr_threshold": 1e-6,
    "gradient_clip_norm": 10.0,
    "log_every": 100, "print_every": 2000,
    "test_every": 500, "test_batch_size": 4096,
    "max_workers": 4, "device": "cuda", "gpu_index": 0,
    "deterministic": True, "precision": "float32",
    "bootstrap_samples": 500, "bootstrap_seed": 20261009,
    "lambda0": None,  # Automatic: d_eff(lambda0) approximately m / log(m).
    "leverage_uniform_floor": 1e-3,  # Numerical sampler's reference mixture.
    "spectral_degree": 32, "bias_grid_size": 4097, "quadrature": 160,
    "theory_contrast_multiplier": 4.0 * math.sqrt(2.0),
    "plot_formats": ["pdf", "png"],
    "save_curve_plots": True,
}
# S3 first round: agreed pilot grid; 148 unique trainings.
# mixed_2_4 has FIXED L2 energy weights: degree 2 -> 0.9, degree 4 -> 0.1.
# P=1 is trained once per repeat and shared across tau.
# =====================================================================

import numpy as np
import torch
import torch.multiprocessing as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# 下方引号内完整保留参考代码；S3 的实际参数只修改上方 CONFIG。
# Embedded legacy implementation is kept in its own namespace to preserve globals.
import types
old = types.ModuleType("sphere_relu_legacy_embedded")
old.__file__ = __file__
sys.modules[old.__name__] = old
_LEGACY_SOURCE = r'''
#!/usr/bin/env python3
"""Paired spherical ReLU initialization-mismatch experiment.

Run: python 10-10-tau-sphere.py
CPU pipeline check: python 10-10-tau-sphere.py --smoke-test
Network depth counts hidden layers plus the output layer.
Each tau folder retains the original summary/trajectory output schemas.
This pilot tests a trend; it does not assume it occurs.
Inputs: Uniform(S^(d-1)), d=20. Target: sqrt(d*(d+2))*x_1*x_2.
Reference (w,b): Uniform on the unit sphere of each hidden layer input plus bias.
Only frozen rows receive tau, in EVERY hidden layer.
Default depth 2 matches the reference kernel; --depths 2 5 adds a deep extension.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import copy
import csv
import json
import hashlib
import shutil
import math
from functools import lru_cache
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp

CONFIG = {
    "run_id_prefix": "relu_tau_sphere_d20",
    "code_version": "v2.0_spherical_quadratic_all_P_adam",
    "activation_list": ["relu"],
    "n_data": 2048,
    "input_dim": 5,
    "dataset_seed": 20261010,
    "hidden": 64,
    # Original field 'layer' remains the number of HIDDEN layers.
    "layer_list": [1,2,3,5],  # Two-layer default; --depths 2 5 enables deep comparison.
    "tau_list": [1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0],
    #"trainable_list": [0,3,5,64],
    "trainable_list": [0, 1, 2,3, 4,5, 6,7, 8, 9, 10, 12, 16, 32, 48, 64],
    "repeats": 12,
    "base_seed": 42,
    "first_layer_seed_offset": 200000,
    "init_gain": math.sqrt(2.0),
    "first_layer_radius": 1.0,
    "target_name": "sqrt(d*(d+2))*x_1*x_2",
    "x_range": [-1.0, 1.0],  # Coordinate bounds only; sampling is on the sphere.
    "epochs": 12000,
    "lr": 1e-3,
    "min_lr": 1e-6,
    "lr_factor": 0.5,
    "lr_patience": 400,
    "lr_threshold": 1e-6,
    "batch_size": 2048,
    "print_every": 2000,
    "log_every": 100,
    "gradient_clip_norm": 10.0,
    "deterministic": True,
    "precision": "float32",
    "device": "cuda",
    "max_workers": 4,
    "gpu_index": 0,
    "bootstrap_samples": 500,
    "bootstrap_seed": 20261009,
    "save_trajectory_data": True,
    "save_curve_plots": True,
    "save_summary_json": True,
    "save_summary_txt": True,
    # Additions only: existing experiment settings and legacy outputs are retained.
    "save_best_model": True,
    "save_extended_analysis": True,
}


def set_seed(seed):
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if CONFIG["deterministic"]:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def experiment_seed(repeat_idx, layer_num):
    """
    Return one seed shared by all P values AND all activations
    for the same repeat and depth.

    Seed formula:
        base_seed + repeat_idx * 100 + layer_num

    It only depends on (repeat_idx, layer_num) and is therefore
    independent of P. This seed drives the dedicated torch.Generator
    that produces the shared initialization pool.
    """
    return (
        CONFIG["base_seed"]
        + repeat_idx * 100
        + layer_num
    )

def get_activation(name):
    """Create the requested activation module."""
    name = name.lower()

    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()

    raise ValueError(f"Unsupported activation: {name}")

def xavier_bound(fan_in, fan_out, gain):
    """
    Gain-scaled Xavier-uniform bound:
        gain * sqrt(6 / (fan_in + fan_out))
    """
    return gain * math.sqrt(6.0 / (fan_in + fan_out))

def draw_weight(fan_in, fan_out, generator, gain):
    """
    Draw a gain-scaled Xavier-uniform weight tensor of shape
    (fan_out, fan_in).
    """
    tensor = torch.empty((fan_out, fan_in), dtype=torch.float32)
    nn.init.xavier_uniform_(tensor, gain=gain, generator=generator)
    return tensor

def draw_bias(num_features, bound, generator):
    """
    Draw a bias vector of shape (num_features,) using the SAME
    gain-scaled Xavier-uniform bound as its corresponding weight
    tensor.
    """
    tensor = torch.empty((num_features,), dtype=torch.float32)
    tensor.uniform_(-bound, bound, generator=generator)
    return tensor

class HybridLayer(nn.Module):
    """
    One hidden layer containing frozen and trainable neuron groups.

    The two groups receive the full output from the previous layer.
    """

    def __init__(self, in_dim, out_fixed, out_train, activation="tanh"):
        super().__init__()

        self.act = get_activation(activation)

        self.fixed_linear = (
            nn.Linear(in_dim, out_fixed) if out_fixed > 0 else None
        )

        self.train_linear = (
            nn.Linear(in_dim, out_train) if out_train > 0 else None
        )

        if self.fixed_linear is not None:
            for parameter in self.fixed_linear.parameters():
                parameter.requires_grad = False

    def forward(self, x):
        fixed_out = (
            self.act(self.fixed_linear(x))
            if self.fixed_linear is not None
            else None
        )
        train_out = (
            self.act(self.train_linear(x))
            if self.train_linear is not None
            else None
        )
        return fixed_out, train_out

class HybridNet1D(nn.Module):
    """
    Hybrid network (legacy class name) with TRAINABLE-neuron ratio controlled by
    trainable_k.

    P = trainable_k / hidden  ->  fraction of trainable neurons
    fixed_k = hidden - trainable_k
    """

    def __init__(
        self,
        input_dim=20,
        hidden=64,
        trainable_k=32,
        layers=4,
        activation="tanh",
    ):
        super().__init__()

        if layers < 1:
            raise ValueError("layers must be >= 1")

        if not 0 <= trainable_k <= hidden:
            raise ValueError(
                "trainable_k must satisfy 0 <= trainable_k <= hidden"
            )

        self.trainable_k = trainable_k
        self.fixed_k = hidden - trainable_k
        self.train_k = trainable_k

        self.hidden = hidden
        self.num_layers = layers
        self.activation_name = activation

        self.layers = nn.ModuleList()

        self.layers.append(
            HybridLayer(
                in_dim=input_dim,
                out_fixed=self.fixed_k,
                out_train=self.trainable_k,
                activation=activation,
            )
        )

        for _ in range(layers - 1):
            self.layers.append(
                HybridLayer(
                    in_dim=hidden,
                    out_fixed=self.fixed_k,
                    out_train=self.trainable_k,
                    activation=activation,
                )
            )

        self.out = nn.Linear(hidden, 1)

    def forward_features(self, x):
        for layer in self.layers:
            fixed_x, train_x = layer(x)

            if fixed_x is None:
                x = train_x
            elif train_x is None:
                x = fixed_x
            else:
                x = torch.cat([fixed_x, train_x], dim=1)

        return x

    def forward(self, x):
        return self.out(self.forward_features(x))

def count_parameters(model):
    """Return total, trainable, and frozen parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    frozen = total - trainable

    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "frozen_parameters": int(frozen),
    }

def get_hardware_info(device):
    """Collect hardware and numerical-precision information."""
    info = {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "precision": CONFIG["precision"],
    }

    if torch.cuda.is_available():
        current_gpu_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(current_gpu_index)
        info["gpu_name"] = torch.cuda.get_device_name(current_gpu_index)
        info["gpu_memory_gb"] = properties.total_memory / (1024 ** 3)

    return info

def check_stability(trajectory, window=10, relative_std_threshold=0.01):
    """Diagnostic check of the final-window relative std."""
    losses = np.asarray(trajectory["loss"], dtype=np.float64)

    if len(losses) < window:
        return {
            "stable": False,
            "relative_std": None,
            "reason": "Not enough trajectory points for stability check.",
        }

    final_window = losses[-window:]
    mean_value = np.mean(final_window)

    if abs(mean_value) < 1e-15:
        relative_std = float(np.std(final_window))
    else:
        relative_std = float(np.std(final_window) / abs(mean_value))

    return {
        "stable": bool(relative_std <= relative_std_threshold),
        "relative_std": relative_std,
        "threshold": relative_std_threshold,
        "reason": "Final-window relative standard deviation check.",
    }

def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

def save_config_trajectory_data_txt(config_results, save_dir):
    first = config_results[0]
    activation = first["activation"]
    layer = first["layer"]
    k = first["actual_k"]
    P = first["actual_P"]

    curve_dir = os.path.join(
        save_dir, "training_curves", activation,
        f"layers_{layer:02d}", f"P_{P:.6f}",
    )
    os.makedirs(curve_dir, exist_ok=True)

    path = os.path.join(curve_dir, f"k_trainable_{k:03d}_trajectory_data.txt")

    sorted_results = sorted(config_results, key=lambda r: r["repeat"])

    with open(path, "w", encoding="utf-8") as file:
        file.write("=" * 140 + "\n")
        file.write(
            f"Trajectory data for Activation={activation}, "
            f"Layers={layer}, P_trainable={P:.6f}, "
            f"trainable_k={k}, fixed_k={CONFIG['hidden'] - k}\n"
        )
        file.write(f"Number of repeats: {len(sorted_results)}\n")
        file.write("=" * 140 + "\n\n")

        file.write("Raw trajectory per repeat\n")
        file.write("-" * 140 + "\n")
        file.write(
            f"{'repeat':>8} {'step':>8} {'learning_rate':>16} "
            f"{'training_loss':>20} {'cumulative_time_sec':>22}\n"
        )
        file.write("-" * 140 + "\n")

        for result in sorted_results:
            traj = result["trajectory"]
            for i in range(len(traj["step"])):
                file.write(
                    f"{result['repeat']:>8d} "
                    f"{traj['step'][i]:>8d} "
                    f"{traj['learning_rate'][i]:>16.8e} "
                    f"{traj['loss'][i]:>20.12e} "
                    f"{traj['cumulative_training_time_sec'][i]:>22.6f}\n"
                )

        file.write("\n" + "=" * 140 + "\n")
        file.write("Aggregate statistics across repeats (per logged step)\n")
        file.write("=" * 140 + "\n\n")

        steps = sorted_results[0]["trajectory"]["step"]
        losses = np.array(
            [r["trajectory"]["loss"] for r in sorted_results],
            dtype=np.float64,
        )

        mean_loss = losses.mean(axis=0)
        std_loss = losses.std(axis=0)
        min_loss = losses.min(axis=0)
        max_loss = losses.max(axis=0)

        file.write(
            f"{'step':>8} {'mean_loss':>20} {'std_loss':>20} "
            f"{'min_loss':>20} {'max_loss':>20}\n"
        )
        file.write("-" * 140 + "\n")

        for i, step in enumerate(steps):
            file.write(
                f"{step:>8d} "
                f"{mean_loss[i]:>20.12e} "
                f"{std_loss[i]:>20.12e} "
                f"{min_loss[i]:>20.12e} "
                f"{max_loss[i]:>20.12e}\n"
            )

    return path

def save_config_trajectory_plot(config_results, save_dir):
    first = config_results[0]
    activation = first["activation"]
    layer = first["layer"]
    k = first["actual_k"]
    P = first["actual_P"]

    plot_dir = os.path.join(
        save_dir, "training_curve_plots", activation,
        f"layers_{layer:02d}", f"P_{P:.6f}",
    )
    os.makedirs(plot_dir, exist_ok=True)

    sorted_results = sorted(config_results, key=lambda r: r["repeat"])

    fig, ax = plt.subplots(figsize=(12, 7))

    for result in sorted_results:
        traj = result["trajectory"]
        ax.plot(traj["step"], traj["loss"],
                linewidth=0.6, alpha=0.35, color="tab:blue",
                marker="o" if len(traj["step"]) == 1 else None)

    steps = sorted_results[0]["trajectory"]["step"]
    losses = np.array(
        [r["trajectory"]["loss"] for r in sorted_results],
        dtype=np.float64,
    )
    mean_loss = losses.mean(axis=0)

    ax.plot(steps, mean_loss, linewidth=2.5, color="tab:red",
            marker="o" if len(steps) == 1 else None,
            label="Mean across repeats")

    ax.set_yscale("log")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Training Loss")
    ax.set_title(
        f"Loss Curves - All {len(sorted_results)} Repeats Overlaid | "
        f"Activation={activation}, Layers={layer}, "
        f"P_trainable={P:.4f}, trainable_k={k}"
    )
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best")

    fig.tight_layout()
    path = os.path.join(plot_dir, "loss_all_repeats.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return path

def save_config_std_plot(config_results, save_dir):
    first = config_results[0]
    activation = first["activation"]
    layer = first["layer"]
    k = first["actual_k"]
    P = first["actual_P"]

    plot_dir = os.path.join(
        save_dir, "training_curve_plots", activation,
        f"layers_{layer:02d}", f"P_{P:.6f}",
    )
    os.makedirs(plot_dir, exist_ok=True)

    sorted_results = sorted(config_results, key=lambda r: r["repeat"])

    steps = np.array(sorted_results[0]["trajectory"]["step"])
    losses = np.array(
        [r["trajectory"]["loss"] for r in sorted_results],
        dtype=np.float64,
    )
    std_loss = losses.std(axis=0)
    std_plot = np.where(std_loss <= 0, np.nan, std_loss)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(steps, std_plot, linewidth=2.0, color="tab:orange",
            marker="o" if len(steps) == 1 else None,
            label="Loss std across repeats")
    if not np.any(std_loss > 0):
        ax.text(0.5, 0.5, "Zero variance across repeats", transform=ax.transAxes,
                ha="center", va="center")

    ax.set_yscale("log")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Std of Training Loss")
    ax.set_title(
        f"Loss Std Across {len(sorted_results)} Repeats | "
        f"Activation={activation}, Layers={layer}, "
        f"P_trainable={P:.4f}, trainable_k={k}"
    )
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best")

    fig.tight_layout()
    path = os.path.join(plot_dir, "loss_std_all_repeats.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return path

def flatten_result_for_summary(result):
    return {k: v for k, v in result.items() if k != "trajectory"}

def save_summary_txt(results, save_dir):
    path = os.path.join(save_dir, "experiment_summary.txt")
    rows = [flatten_result_for_summary(r) for r in results]
    if not rows:
        return path
    fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as file:
        file.write("\t".join(fieldnames) + "\n")
        for row in rows:
            file.write(
                "\t".join(str(row.get(n, "")) for n in fieldnames) + "\n"
            )
    return path

def save_summary_json(results, save_dir):
    path = os.path.join(save_dir, "experiment_results.json")
    flattened = [flatten_result_for_summary(r) for r in results]
    write_json(path, flattened)
    return path

def aggregate_results(results):
    grouped = {}
    for result in results:
        key = (result["activation"], result["layer"], result["actual_k"])
        grouped.setdefault(key, []).append(result)

    summary = []
    for (activation, layer, k), group in sorted(grouped.items()):
        losses = np.array([it["best_loss"] for it in group], dtype=np.float64)
        durations = np.array([it["training_time_sec"] for it in group],
                             dtype=np.float64)
        summary.append({
            "activation": activation,
            "layer": layer,
            "trainable_k": k,
            "P_trainable": k / CONFIG["hidden"],
            "fixed_k": CONFIG["hidden"] - k,
            "repeats": len(group),
            "mean_best_loss": float(losses.mean()),
            "std_best_loss": float(losses.std()),
            "min_best_loss": float(losses.min()),
            "max_best_loss": float(losses.max()),
            "mean_training_time_sec": float(durations.mean()),
            "std_training_time_sec": float(durations.std()),
        })
    return summary

def save_aggregate_summary_txt(summary, save_dir):
    path = os.path.join(save_dir, "aggregate_summary.txt")
    if not summary:
        return path
    fieldnames = list(summary[0].keys())
    with open(path, "w", encoding="utf-8") as file:
        file.write("\t".join(fieldnames) + "\n")
        for row in summary:
            file.write(
                "\t".join(str(row.get(n, "")) for n in fieldnames) + "\n"
            )
    return path

def build_spherical_dataset(n=None, input_dim=None, seed=None):
    """Uniform iid points on S^(d-1); fixed data shared across P, tau and repeats.

    The target has population squared L2 norm 1. This is not a claim that
    its RKHS norm is 1: for the reference degree-two eigenvalue xi_2,
    its RKHS norm is 1/sqrt(xi_2), provided xi_2 > 0.
    """
    n = CONFIG["n_data"] if n is None else n
    d = CONFIG["input_dim"] if input_dim is None else input_dim
    seed = CONFIG["dataset_seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    x64 = rng.standard_normal((n, d))
    x64 /= np.linalg.norm(x64, axis=1, keepdims=True)
    x = x64.astype(np.float32)
    y = math.sqrt(d * (d + 2)) * x[:, 0].astype(np.float64) * x[:, 1].astype(np.float64)
    return x, y.astype(np.float32)[:, None]


def build_1d_dataset(n=None):
    """Legacy entry point retained; returns the new (n,d) spherical dataset."""
    return build_spherical_dataset(n=n)


@lru_cache(maxsize=128)
def predicted_crossing_fraction(tau, input_dim):
    """P(|tau*b| < ||w||) for (w,b) uniform on S^d.

    Equals I_[1/(1+tau^2)](1/2,d/2). The angular integral avoids adding
    SciPy as a runtime dependency. For d=1 it reduces to 2/pi*atan(1/tau).
    'active' in legacy output fields means sign-changing/nonlinear on
    the sphere, rather than merely positive at some data point.
    """
    d = int(input_dim)
    if d < 1 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("Crossing probability requires d >= 1 and finite tau > 0.")
    angle = math.atan(1.0 / tau)
    nodes, weights = np.polynomial.legendre.leggauss(max(64, d))
    theta = (nodes + 1.0) * angle / 2.0
    integral = angle / 2.0 * np.sum(weights * np.cos(theta) ** (d - 1))
    normalizer = 2.0 * math.exp(math.lgamma((d + 1) / 2) - math.lgamma(d / 2)) / math.sqrt(math.pi)
    return float(np.clip(normalizer * integral, 0.0, 1.0))


def create_shared_init_pool(hidden=64, input_dim=20, layers=4, seed=42, gain=1.0):
    """Reference pool shared across P and tau, with canonical neuron order.

    All hidden-layer rows use uniform joint (weight, bias) directions on
    the unit sphere: S^input_dim in layer 1 and S^hidden thereafter.
    The original Xavier draw order is retained so output weights and biases,
    and the first-layer spherical draw, remain exactly as before.
    One separate sphere stream draws hidden layers sequentially; it depends
    on repeat and depth, but never on tau or P.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    pool = {"l1_w": draw_weight(input_dim, hidden, generator, gain)}
    for i in range(2, layers + 1):
        pool[f"l{i}_w"] = draw_weight(hidden, hidden, generator, gain)
    pool["out_w"] = draw_weight(hidden, 1, generator, gain)
    pool["l1_b"] = draw_bias(hidden, xavier_bound(input_dim, hidden, gain), generator)
    for i in range(2, layers + 1):
        pool[f"l{i}_b"] = draw_bias(hidden, xavier_bound(hidden, hidden, gain), generator)
    pool["out_b"] = draw_bias(1, xavier_bound(hidden, 1, gain), generator)
    sphere_generator = torch.Generator(device="cpu")
    sphere_generator.manual_seed(seed + CONFIG["first_layer_seed_offset"])
    joint = torch.randn((hidden, input_dim + 1), generator=sphere_generator, dtype=torch.float32)
    joint = CONFIG["first_layer_radius"] * joint / joint.norm(dim=1, keepdim=True)
    pool["l1_w"] = joint[:, :input_dim].contiguous()
    pool["l1_b"] = joint[:, input_dim].contiguous()
    # Continue the same independent sphere stream; preserve the layer-1 draw.
    for i in range(2, layers + 1):
        joint = torch.randn((hidden, hidden + 1), generator=sphere_generator, dtype=torch.float32)
        joint = CONFIG["first_layer_radius"] * joint / joint.norm(dim=1, keepdim=True)
        pool[f"l{i}_w"] = joint[:, :hidden].contiguous()
        pool[f"l{i}_b"] = joint[:, hidden].contiguous()
    return pool


def apply_shared_init_to_model(model, init_pool, tau=1.0):
    """Frozen rows in EVERY hidden layer receive the norm-preserving tau transform.

    Frozen prefix and trainable suffix preserve canonical neuron order.
    Trainable rows in every hidden layer and the output use the reference pool.
    Thus tau=1 gives identical complete initial networks across P, while
    tau>1 deliberately changes initialization of rows as they are unfrozen.
    """
    fixed_k, hidden = model.fixed_k, model.hidden
    with torch.no_grad():
        for i, layer in enumerate(model.layers, start=1):
            weight = init_pool[f"l{i}_w"].clone()
            bias = init_pool[f"l{i}_b"].clone()
            if fixed_k:
                w = weight[:fixed_k].clone()
                b = bias[:fixed_k].clone()
                radius = torch.sqrt((w * w).sum(dim=1) + b * b)
                denom = torch.sqrt((w * w).sum(dim=1) + (tau * b) ** 2)
                scale = radius / denom
                weight[:fixed_k] = w * scale[:, None]
                bias[:fixed_k] = tau * b * scale
            if layer.fixed_linear is not None:
                layer.fixed_linear.weight.copy_(weight[:fixed_k])
                layer.fixed_linear.bias.copy_(bias[:fixed_k])
            if layer.train_linear is not None:
                layer.train_linear.weight.copy_(weight[fixed_k:hidden])
                layer.train_linear.bias.copy_(bias[fixed_k:hidden])
        model.out.weight.copy_(init_pool["out_w"])
        model.out.bias.copy_(init_pool["out_b"])


def first_layer_diagnostics(init_pool, tau, k):
    fixed_k = CONFIG["hidden"] - k
    w = init_pool["l1_w"][:fixed_k].numpy().astype(np.float64)
    b = init_pool["l1_b"][:fixed_k].numpy().astype(np.float64)
    w_norm = np.linalg.norm(w, axis=1)
    count = int(np.sum(np.abs(tau * b) < w_norm))
    return {
        "first_layer_fixed_active_count": count,
        "first_layer_fixed_active_fraction": count / fixed_k if fixed_k else None,
        "first_layer_fixed_active_fraction_predicted": predicted_crossing_fraction(tau, CONFIG["input_dim"]),
        "first_layer_fixed_active_count_predicted": fixed_k * predicted_crossing_fraction(tau, CONFIG["input_dim"]),
        "first_layer_fixed_always_on_count": int(np.sum(tau * b >= w_norm)),
        "first_layer_fixed_always_off_count": int(np.sum(tau * b <= -w_norm)),
    }


def configure_worker():
    torch.set_num_threads(1)
    if CONFIG["deterministic"]:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def train_single_experiment(args):
    config, activation, layer_num, tau, k, repeat_idx, init_pool, task_id, run_id = args
    CONFIG.clear()
    CONFIG.update(config)
    configure_worker()
    if CONFIG["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --smoke-test for a CPU pipeline check.")
        if CONFIG["gpu_index"] >= torch.cuda.device_count():
            raise RuntimeError("gpu_index is outside the visible CUDA device range.")
        torch.cuda.set_device(CONFIG["gpu_index"])
        device = torch.device("cuda", CONFIG["gpu_index"])
        torch.cuda.reset_peak_memory_stats(device)
    else:
        device = torch.device("cpu")
    seed = experiment_seed(repeat_idx, layer_num)
    set_seed(seed)
    start = time.perf_counter()
    x_np, y_np = build_1d_dataset()
    x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
    model = HybridNet1D(input_dim=CONFIG["input_dim"], hidden=CONFIG["hidden"], trainable_k=k,
                        layers=layer_num, activation=activation).to(device)
    apply_shared_init_to_model(model, init_pool, tau)
    stats = count_parameters(model)
    trajectory = {"step": [], "learning_rate": [], "loss": [],
                  "cumulative_training_time_sec": []}
    def record(step, lr, value):
        trajectory["step"].append(int(step))
        trajectory["learning_rate"].append(float(lr))
        trajectory["loss"].append(float(value))
        trajectory["cumulative_training_time_sec"].append(time.perf_counter() - start)

    # Retain legacy solver columns as None for existing data readers.
    p0 = {"p0_solver_rank": None, "p0_solver_rcond": None,
          "p0_float64_solver_loss": None, "p0_float32_candidate_loss": None,
          "p0_solution_accepted": None, "p0_initial_loss": None,
          "p0_output_coefficient_norm": None}
    # All P values use the same Adam protocol, including output-only P=0.
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=CONFIG["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=CONFIG["lr_factor"],
        patience=CONFIG["lr_patience"], threshold=CONFIG["lr_threshold"],
        min_lr=CONFIG["min_lr"])
    loss_fn = nn.MSELoss()
    with torch.no_grad():
        initial_loss = float(loss_fn(model(x), y).item())
    best_loss, best_step = initial_loss, 0
    # Keep a device-side snapshot; no extra forward passes, RNG draws, or step writes.
    best_state = ({name: value.detach().clone() for name, value in model.state_dict().items()}
                  if CONFIG.get("save_best_model", True) else None)
    best_parameter_pairs = (tuple((best_state[name], parameter.detach())
                                 for name, parameter in model.named_parameters()
                                 if parameter.requires_grad)
                            if best_state is not None else ())
    record(0, CONFIG["lr"], initial_loss)
    for step in range(1, CONFIG["epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Nonfinite loss at task {task_id}, step {step}.")
        # This loss belongs to parameters after step-1 updates.
        if loss_value < best_loss:
            best_loss, best_step = loss_value, step - 1
            capture_best_parameters(best_parameter_pairs)
        loss.backward()
        if CONFIG["gradient_clip_norm"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["gradient_clip_norm"])
        optimizer.step()
        scheduler.step(loss_value)
        if step == 1 or step % CONFIG["log_every"] == 0 or step == CONFIG["epochs"]:
            with torch.no_grad():
                post_loss = float(loss_fn(model(x), y).item())
            if not math.isfinite(post_loss):
                raise FloatingPointError(f"Nonfinite updated loss at task {task_id}, step {step}.")
            if post_loss < best_loss:
                best_loss, best_step = post_loss, step
                capture_best_parameters(best_parameter_pairs)
            record(step, optimizer.param_groups[0]["lr"], post_loss)
        if step % CONFIG["print_every"] == 0:
            print(f"Task={task_id:04d} depth={layer_num+1} tau={tau:g} "
                  f"k={k:02d} repeat={repeat_idx} step={step} "
                  f"best={best_loss:.4e}", flush=True)
    final_loss = trajectory["loss"][-1]
    final_lr = optimizer.param_groups[0]["lr"]
    used = CONFIG["epochs"]
    stability = check_stability(trajectory)
    method = "full_batch_adam"
    elapsed = time.perf_counter() - start
    warning = None
    if k == CONFIG["hidden"] and not stability["stable"]:
        warning = "P=1 final logged window has not stabilized; review training budget."
    if device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(device) / 1024 ** 3
        reserved = torch.cuda.max_memory_reserved(device) / 1024 ** 3
    else:
        allocated, reserved = 0.0, 0.0
    # Original result fields and order are retained. New fields are appended.
    result = {
        "run_id": run_id, "task_id": int(task_id), "activation": activation,
        "layer": int(layer_num), "repeat": int(repeat_idx), "seed": int(seed),
        "nominal_k": int(k), "nominal_P": k / CONFIG["hidden"],
        "actual_k": int(k), "actual_P": k / CONFIG["hidden"],
        "fixed_neurons_per_layer": CONFIG["hidden"] - k,
        "hidden_width": CONFIG["hidden"], "input_dim": CONFIG["input_dim"],
        "dataset_seed": CONFIG["dataset_seed"], "target_function": CONFIG["target_name"],
        "epochs_budget": CONFIG["epochs"], "batch_size": CONFIG["batch_size"],
        "base_lr": CONFIG["lr"], "min_lr": CONFIG["min_lr"],
        "lr_factor": CONFIG["lr_factor"], "lr_patience": CONFIG["lr_patience"],
        "lr_threshold": CONFIG["lr_threshold"],
        "gradient_clip_norm": CONFIG["gradient_clip_norm"],
        "init_gain": CONFIG["init_gain"], **stats,
        "best_loss": float(best_loss), "best_step": int(best_step),
        "final_loss": float(final_loss), "final_lr": float(final_lr),
        "epochs_used": int(used), "training_time_sec": elapsed,
        "peak_gpu_memory_allocated_gb": float(allocated),
        "peak_gpu_memory_reserved_gb": float(reserved),
        "final_window_stable": bool(stability["stable"]),
        "final_window_relative_std": stability["relative_std"],
        "p_one_stability_warning": warning, "trajectory": trajectory,
        "tau": float(tau), "network_depth": layer_num + 1,
        "tau_applied_to": "all_hidden_layers_fixed_neurons_only",
        "first_layer_reference_seed": seed + CONFIG["first_layer_seed_offset"],
        "training_method": method,
        "shared_P1": bool(k == CONFIG["hidden"]),
        "source_tau": float(tau), "source_task_id": int(task_id),
        **first_layer_diagnostics(init_pool, tau, k), **p0,
    }
    if best_state is not None:
        result["best_checkpoint_path"] = save_best_checkpoint(best_state, result)
    del best_state, best_parameter_pairs
    del model, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def capture_best_parameters(parameter_pairs):
    """Copy only trainable tensors; frozen tensors were captured at initialization."""
    with torch.no_grad():
        for destination, source in parameter_pairs:
            destination.copy_(source)


def save_best_checkpoint(best_state, result):
    """Write one portable best-model checkpoint per unique evaluation, atomically."""
    root = Path(CONFIG["_archive_root"])
    relative = Path("best_models") / f"task_{result['task_id']:05d}.pt"
    path = root / relative
    payload = {
        "checkpoint_format_version": 1,
        "model_state_dict": {name: tensor.detach().cpu() for name, tensor in best_state.items()},
        "model_kwargs": {"input_dim": CONFIG["input_dim"], "hidden": CONFIG["hidden"],
                         "trainable_k": result["actual_k"], "layers": result["layer"],
                         "activation": result["activation"]},
        "experiment_config": {key: value for key, value in CONFIG.items()
                              if not key.startswith("_")},
        "result": {key: value for key, value in result.items() if key != "trajectory"},
        "dataset_relative_path": "dataset_reference.npz",
        "initialization_pool_relative_path": (
            f"initialization_pools/layers_{result['layer']:02d}_repeat_{result['repeat']:03d}.npz"),
        "selection": "lowest observed training MSE; parameters at best_step",
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "optimizer_state_saved": False,
    }
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return relative.as_posix()


def load_best_model(checkpoint_path, device="cpu"):
    """Restore architecture, frozen/trainable groups and weights for forward evaluation.

    Example: model, archive = load_best_model('RUN/best_models/task_00000.pt')
    This restores the best network, not an optimizer continuation state.
    """
    archive = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = HybridNet1D(**archive["model_kwargs"])
    model.load_state_dict(archive["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, archive


def archive_run_source(root):
    """Save this exact script and provenance before any training starts."""
    if not CONFIG.get("save_best_model", True):
        return
    root = Path(root)
    (root / "best_models").mkdir()
    source = Path(__file__).resolve()
    shutil.copyfile(source, root / "run_source.py")
    write_json(root / "archive_metadata.json", {
        "script_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_relative_path": "run_source.py", "command_line": sys.argv,
        "python_version": sys.version, "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "selection": "minimum training loss; the same best_loss and best_step as legacy results",
        "save_frequency": "once per completed unique training task",
        "P1_storage": "one checkpoint per depth/repeat shared by all tau values",
        "optimizer_state_saved": False,
    })


def write_best_model_manifest(results, root):
    rows = [{key: row[key] for key in (
        "task_id", "network_depth", "layer", "tau", "actual_k", "actual_P",
        "repeat", "seed", "best_step", "best_loss", "best_checkpoint_path",
        "source_tau", "source_task_id")} for row in results if "best_checkpoint_path" in row]
    if rows:
        write_tsv(Path(root) / "best_model_manifest.txt", rows)
        write_json(Path(root) / "best_model_manifest.json", rows)


def write_tsv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def build_metadata(run_id, save_dir, start_time, end_time, num_gpus, tau=None):
    return {
        "run_id": run_id, "code_version": CONFIG["code_version"],
        "experiment_start": start_time, "experiment_end": end_time,
        "output_directory": os.path.abspath(save_dir), "tau": tau,
        "config": copy.deepcopy(CONFIG),
        "target": {"function": CONFIG["target_name"], "input_dimension": CONFIG["input_dim"],
                   "data_points": CONFIG["n_data"], "x_range": [-1.0, 1.0],
                   "coordinate_range": [-1.0, 1.0],
                   "domain": f"unit sphere S^{CONFIG['input_dim'] - 1}",
                   "sampling": "iid normalized Gaussian directions; fixed dataset seed; no shuffle",
                   "dataset_seed": CONFIG["dataset_seed"],
                   "continuum_squared_L2_norm": 1.0,
                   "harmonic_degree": 2,
                   "RKHS_norm": "1/sqrt(xi_2), conditional on reference kernel xi_2 > 0; not unit-ball normalized"},
        "network": {"architecture": "-".join(map(str, [CONFIG["input_dim"]] + [CONFIG["hidden"]] * CONFIG["layer_list"][0] + [1])),
                    "architectures": {
                        str(layer + 1): "-".join(map(str, [CONFIG["input_dim"]] + [CONFIG["hidden"]] * layer + [1]))
                        for layer in CONFIG["layer_list"]},
                    "hidden_width": CONFIG["hidden"], "hidden_layers": CONFIG["layer_list"],
                    "network_depths": [i + 1 for i in CONFIG["layer_list"]],
                    "depth_convention": "hidden layers plus output layer",
                    "activation_list": ["relu"]},
        "P_definition": {"meaning": "same trainable-neuron ratio in EACH hidden layer",
                         "trainable_definition": "P = trainable_k / hidden_width",
                         "trainable_k_values": CONFIG["trainable_list"]},
        "initialization": {
            "gain": CONFIG["init_gain"], "first_layer_radius": CONFIG["first_layer_radius"],
            "first_layer_reference": f"Uniform(unit S^{CONFIG['input_dim']}) in R^{CONFIG['input_dim'] + 1}",
            "first_layer_fixed_tau_transform": "(w,tau*b)/sqrt(||w||^2+tau^2*b^2), unit joint norm",
            "tau_applied_to": "fixed prefix in every hidden layer",
            "trainable_first_layer": "reference distribution, independent of tau",
            "upper_layers_and_output": "upper hidden layers: uniform joint unit-sphere weights/biases; output: original Xavier weights and uniform nonzero bias",
            "hidden_layer_reference": "layer 1: Uniform(unit S^input_dim); layers 2+: Uniform(unit S^hidden); radius=first_layer_radius",
            "hidden_layer_fixed_tau_transform": "(w,tau*b)/sqrt(||w||^2+tau^2*b^2), unit joint norm, every hidden layer",
            "trainable_hidden_layers": "each layer's spherical reference distribution, independent of tau",
            "fixed_neuron_order": "prefix frozen, suffix trainable; nested sets as P increases",
            "breakpoint_probability": "q_d(tau) = I_{1/(1+tau^2)}(1/2,d/2), d=input_dim",
            "legacy_active_field_meaning": "sign-changing fixed ReLU on the sphere: |tau*b| < ||w||",
        },
        "randomness": {
            "base_seed": CONFIG["base_seed"],
            "seed_formula": "base_seed + repeat_idx*100 + hidden_layer_count",
            "first_layer_reference_seed": "experiment_seed + first_layer_seed_offset",
            "hidden_layer_reference_stream": "one CPU generator seeded by experiment_seed + first_layer_seed_offset; sequential spherical draws from layer 1 onward",
            "same_seed_across_P": True, "same_seed_across_tau": True,
            "same_reference_pool_across_P_and_tau": True,
            "same_complete_initial_network_across_P_at_tau1": True,
            "same_complete_initial_network_across_P_at_tau_greater_than1": False,
            "same_training_data_across_all": True, "same_data_order_across_all": True,
        },
        "training": {"optimizer": "Full-batch Adam for all P, including output-only P=0",
                     "epochs_budget": CONFIG["epochs"], "batch_size": CONFIG["batch_size"],
                     "base_learning_rate": CONFIG["lr"], "min_learning_rate": CONFIG["min_lr"],
                     "lr_scheduler": "ReduceLROnPlateau", "lr_factor": CONFIG["lr_factor"],
                     "lr_patience": CONFIG["lr_patience"], "lr_threshold": CONFIG["lr_threshold"],
                     "gradient_clip_norm": CONFIG["gradient_clip_norm"],
                     "trajectory_log_interval": CONFIG["log_every"],
                     "print_interval": CONFIG["print_every"],
                     "P0_trajectory": "full Adam trajectory; hidden parameters fixed, output trainable"},
        "execution": {"requested_gpu_index": CONFIG["gpu_index"],
                      "detected_gpu_count": num_gpus, "max_workers": CONFIG["max_workers"],
                      "precision": CONFIG["precision"], "deterministic_mode": CONFIG["deterministic"]},
        "scope": "Default depth 2 matches the reference random-feature kernel. Deeper networks are optional extensions: upper layers can create nonlinearities from affine first-layer features. Coverage is controlled; error and phase shifts remain empirical outcomes.",
    }


def create_p_one_stability_report(results, save_dir):
    rows = [r for r in results if r["actual_k"] == CONFIG["hidden"]]
    path = Path(save_dir) / "P1_stability_report.txt"
    with path.open("w", encoding="utf-8") as file:
        file.write("P = 1 (FULLY TRAINABLE) TRAINING STABILITY REPORT\n\n")
        for r in rows:
            value = r["final_window_relative_std"]
            value_text = "NA" if value is None else f"{value:.6e}"
            file.write(f"Activation={r['activation']}, Layers={r['layer']}, Repeat={r['repeat']}, "
                       f"FinalLoss={r['final_loss']:.6e}, FinalLR={r['final_lr']:.3e}, "
                       f"RelativeStd={value_text}, Stable={r['final_window_stable']}\n")
        file.write(f"\nTotal P=1 configurations: {len(rows)}\n")
        file.write(f"Configurations needing review: {sum(not r['final_window_stable'] for r in rows)}\n")
    return str(path)


def plot_loss_vs_p(results, save_dir):
    fig, ax = plt.subplots(figsize=(9, 6))
    for layer in CONFIG["layer_list"]:
        selected = [r for r in results if r["layer"] == layer]
        ks = sorted({r["actual_k"] for r in selected})
        values = [np.mean([r["best_loss"] for r in selected if r["actual_k"] == k]) for k in ks]
        ax.plot(np.asarray(ks) / CONFIG["hidden"], values, "o-", markersize=4,
                label=f"Depth {layer+1} ({layer} hidden layers)")
    ax.set(xlabel="Trainable Neuron Ratio P", ylabel="Mean Best Training Loss",
           title=f"ReLU | tau={results[0]['tau']:g} | paired reference initialization")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(save_dir) / "mean_best_loss_vs_P_relu.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def threshold_metrics(p_values, means):
    denominator = float(means[0] - means[-1])
    tolerance = 1e-12 * max(1.0, abs(float(means[0])), abs(float(means[-1])))
    if denominator <= tolerance:
        return None, {"status": "nonpositive_or_tiny_total_improvement",
                      "P0_1_grid": None, "P0_1_lower_grid": None,
                      "P0_1_upper_grid": None, "P0_1_linear_interpolation": None,
                      "P0_1_sustained_grid": None,
                      "gain_nonmonotone_intervals": None,
                      "threshold_only_at_P1": None,
                      "threshold_at_smallest_positive_P": None}
    gain = (means[0] - means) / denominator
    indices = np.flatnonzero(gain >= 0.9)
    i = int(indices[0])
    lower, upper = float(p_values[i-1]), float(p_values[i])
    interpolation = lower + (0.9 - gain[i-1]) / (gain[i] - gain[i-1]) * (upper-lower)
    sustained = next(float(p_values[j]) for j in indices if np.all(gain[j:] >= 0.9))
    return gain, {"status": "valid", "P0_1_grid": upper,
                  "P0_1_lower_grid": lower, "P0_1_upper_grid": upper,
                  "P0_1_linear_interpolation": float(interpolation),
                  "P0_1_sustained_grid": sustained,
                  "gain_nonmonotone_intervals": int(np.sum(np.diff(gain) < -1e-8)),
                  "threshold_only_at_P1": bool(i == len(p_values)-1),
                  "threshold_at_smallest_positive_P": bool(i == 1)}


def plot_tau_vs_p01(phases, root):
    """Plot measured-grid thresholds; gaps represent undefined normalization.

    P_{0.1} is the first measured P with G(P) >= 0.9. This plot uses
    arithmetic mean best losses, exactly as phase_transition_summary.txt.
    Shading uses the existing paired-bootstrap grid-threshold intervals.
    Neither interpolation nor a monotone fit changes the plotted estimates.
    """
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    colors = ["#4477AA", "#CC6677", "#228833", "#AA3377"]
    invalid = []
    has_intervals = False
    for index, layer in enumerate(sorted({r["layer"] for r in phases})):
        rows = sorted((r for r in phases if r["layer"] == layer),
                      key=lambda r: r["tau"])
        taus = np.asarray([r["tau"] for r in rows], dtype=np.float64)
        values = np.asarray([
            r["P0_1_grid"] if r["status"] == "valid" and r["P0_1_grid"] is not None
            else np.nan for r in rows], dtype=np.float64)
        lows = np.asarray([r["P0_1_grid_ci_low"] if r["P0_1_grid_ci_low"] is not None
                           else np.nan for r in rows], dtype=np.float64)
        highs = np.asarray([r["P0_1_grid_ci_high"] if r["P0_1_grid_ci_high"] is not None
                            else np.nan for r in rows], dtype=np.float64)
        color = colors[index % len(colors)]
        ax.plot(taus, values, "o-", color=color, linewidth=1.8,
                markersize=5, label=f"Depth {layer + 1}")
        interval_mask = np.isfinite(values) & np.isfinite(lows) & np.isfinite(highs)
        if np.any(interval_mask):
            has_intervals = True
            ax.fill_between(taus, lows, highs, where=interval_mask,
                            color=color, alpha=0.15, linewidth=0)
            # Vertical lines remain visible when only one tau has a valid CI.
            ax.vlines(taus[interval_mask], lows[interval_mask], highs[interval_mask],
                      color=color, alpha=0.55, linewidth=1)
        invalid.extend(f"depth {layer + 1}: tau={r['tau']:g}" for r, v in zip(rows, values)
                       if not np.isfinite(v))
    ax.set_xlabel(r"Initialization Scale $\tau$")
    ax.set_ylabel(r"Trainable Fraction $P_{0.1}$")
    ax.set_title(f"ReLU | d={CONFIG['input_dim']} | Width {CONFIG['hidden']}")
    taus = sorted({r["tau"] for r in phases})
    ax.set_xticks(taus, [f"{tau:g}" for tau in taus])
    ax.set_ylim(-0.025, 1.025)
    ax.set_yticks([0, 0.1, 0.25, 0.5, 0.75, 1])
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=False)
    note = "First measured P reaching 90% gain; arithmetic mean loss."
    if has_intervals:
        note += "\nShading: 95% paired bootstrap intervals."
    if invalid:
        import textwrap
        note += "\n" + "\n".join(textwrap.wrap(
            "Undefined thresholds (omitted): " + "; ".join(invalid), width=85))
    note_lines = note.count("\n") + 1
    fig.tight_layout(rect=(0, min(0.36, 0.055 + 0.035 * note_lines), 1, 1))
    fig.text(0.5, 0.015, note, ha="center", va="bottom", fontsize=8)
    paths = []
    for extension in ("png", "pdf"):
        path = Path(root) / f"tau_vs_P0_1_relu.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
        paths.append(str(path))
    plt.close(fig)
    return paths


def save_tau_analysis(results, root):
    """Arithmetic mean errors, then normalization; no clipping or monotone fitting.

    A single bootstrap index array resamples paired repeats for ALL tau values
    and depths. Intervals describe variability across the configured model seeds,
    conditional on the shared dataset; they do not measure data-sampling uncertainty.
    """
    ks = sorted(CONFIG["trainable_list"])
    ps = np.asarray(ks, dtype=np.float64) / CONFIG["hidden"]
    gains, phases, diagnostics = [], [], []
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    boot_indices = rng.integers(0, CONFIG["repeats"],
                               size=(CONFIG["bootstrap_samples"], CONFIG["repeats"]))
    for layer in CONFIG["layer_list"]:
        for tau in CONFIG["tau_list"]:
            selected = [r for r in results if r["layer"] == layer and r["tau"] == tau]
            lookup = {(r["actual_k"], r["repeat"]): r for r in selected}
            matrix = np.array([[lookup[(k, rep)]["best_loss"] for k in ks]
                               for rep in range(CONFIG["repeats"])], dtype=np.float64)
            means = matrix.mean(axis=0)
            gain, metric = threshold_metrics(ps, means)
            p1s = [lookup[(CONFIG["hidden"], rep)] for rep in range(CONFIG["repeats"])]
            small_index = ks.index(4) if 4 in ks else None
            phase = {"activation": "relu", "layer": layer, "network_depth": layer+1,
                     "tau": tau, "repeats": CONFIG["repeats"],
                     "mean_E0": float(means[0]), "mean_E1": float(means[-1]),
                     "total_improvement": float(means[0]-means[-1]), **metric,
                     "small_P": 4 / CONFIG["hidden"] if small_index is not None else None,
                     "gain_at_small_P": float(gain[small_index]) if gain is not None and small_index is not None else None,
                     "P1_unstable_repeats": sum(not r["final_window_stable"] for r in p1s),
                     "P0_float32_solution_rejected_repeats": None,
                     "P0_unstable_repeats": sum(not lookup[(0, rep)]["final_window_stable"] for rep in range(CONFIG["repeats"])),
                     "bootstrap_valid_samples": 0, "P0_1_grid_ci_low": None,
                     "P0_1_grid_ci_high": None, "gain_small_P_ci_low": None,
                     "gain_small_P_ci_high": None}
            boot_thresholds, boot_small = [], []
            for ids in boot_indices:
                boot_gain, boot_metric = threshold_metrics(ps, matrix[ids].mean(axis=0))
                if boot_gain is not None:
                    boot_thresholds.append(boot_metric["P0_1_grid"])
                    if small_index is not None:
                        boot_small.append(float(boot_gain[small_index]))
            phase["bootstrap_valid_samples"] = len(boot_thresholds)
            if boot_thresholds:
                lo, hi = np.percentile(boot_thresholds, [2.5, 97.5])
                phase.update(P0_1_grid_ci_low=float(lo), P0_1_grid_ci_high=float(hi))
            if boot_small:
                lo, hi = np.percentile(boot_small, [2.5, 97.5])
                phase.update(gain_small_P_ci_low=float(lo), gain_small_P_ci_high=float(hi))
            phases.append(phase)
            for j, k in enumerate(ks):
                gains.append({"activation": "relu", "layer": layer,
                              "network_depth": layer+1, "tau": tau, "trainable_k": k,
                              "P_trainable": float(ps[j]), "repeats": CONFIG["repeats"],
                              "mean_best_loss": float(means[j]),
                              "std_best_loss": float(matrix[:, j].std()),
                              "normalized_gain": float(gain[j]) if gain is not None else None,
                              "normalization_status": metric["status"]})
            counts = [lookup[(0, rep)]["first_layer_fixed_active_count"] for rep in range(CONFIG["repeats"])]
            diagnostics.append({"activation": "relu", "layer": layer,
                                "network_depth": layer+1, "tau": tau,
                                "mean_P0_fixed_active_fraction": float(np.mean(counts) / CONFIG["hidden"]),
                                "predicted_fixed_active_fraction": predicted_crossing_fraction(tau, CONFIG["input_dim"]),
                                "mean_P0_fixed_active_count": float(np.mean(counts)),
                                "mean_P0_best_loss": float(means[0])})
    write_tsv(Path(root) / "normalized_gain_summary.txt", gains)
    write_tsv(Path(root) / "phase_transition_summary.txt", phases)
    write_tsv(Path(root) / "initialization_diagnostics.txt", diagnostics)
    write_json(Path(root) / "tau_analysis.json", {"gain": gains, "phase": phases,
                                                 "diagnostics": diagnostics})
    if CONFIG["save_curve_plots"]:
        plot_tau_vs_p01(phases, root)
    print("\nPhase summary (P0.1 is the first measured P with 90% gain):")
    for r in phases:
        print(f"depth={r['network_depth']} tau={r['tau']:g} E0={r['mean_E0']:.4e} "
              f"E1={r['mean_E1']:.4e} P0.1={r['P0_1_grid']} "
              f"Gsmall={r['gain_at_small_P']} status={r['status']}")


def threshold_at_gain(p_values, gain, epsilon):
    """First measured P with G >= 1-epsilon; retain unsmoothed measured gains."""
    if gain is None:
        return {"grid": None, "lower_grid": None, "interpolation": None, "sustained_grid": None}
    candidates = np.flatnonzero(gain >= 1.0 - epsilon)
    if not len(candidates):
        return {"grid": None, "lower_grid": None, "interpolation": None, "sustained_grid": None}
    j = int(candidates[0])
    lower = float(p_values[j-1]) if j else float(p_values[j])
    interpolation = float(p_values[j]) if not j else float(
        lower + (1.0 - epsilon - gain[j-1]) / (gain[j] - gain[j-1]) * (p_values[j] - lower))
    sustained = next(float(p_values[i]) for i in candidates if np.all(gain[i:] >= 1.0 - epsilon))
    return {"grid": float(p_values[j]), "lower_grid": lower,
            "interpolation": interpolation, "sustained_grid": sustained}


def percentile_interval(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def plot_extended_threshold(rows, root, epsilon, key):
    """Extra 80% / 95% figures; existing 90% figure is left untouched."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for layer in sorted({row["layer"] for row in rows}):
        selected = sorted((r for r in rows if r["layer"] == layer), key=lambda r: r["tau"])
        taus = np.array([r["tau"] for r in selected])
        values = np.array([r[key + "_grid"] if r[key + "_grid"] is not None else np.nan
                           for r in selected])
        low = np.array([r[key + "_grid_ci_low"] if r[key + "_grid_ci_low"] is not None else np.nan
                        for r in selected])
        high = np.array([r[key + "_grid_ci_high"] if r[key + "_grid_ci_high"] is not None else np.nan
                         for r in selected])
        line, = ax.plot(taus, values, "o-", linewidth=1.8, markersize=5, label=f"Depth {layer+1}")
        valid = np.isfinite(values) & np.isfinite(low) & np.isfinite(high)
        ax.fill_between(taus, low, high, where=valid, color=line.get_color(), alpha=0.15, linewidth=0)
        ax.vlines(taus[valid], low[valid], high[valid], color=line.get_color(), alpha=0.55, linewidth=1)
    taus = sorted({r["tau"] for r in rows})
    ax.set_xticks(taus, [f"{tau:g}" for tau in taus])
    ax.set_xlabel(r"Initialization Scale $\tau$")
    ax.set_ylabel(rf"Trainable Fraction $P_{{{epsilon:g}}}$")
    ax.set_title(f"ReLU | d={CONFIG['input_dim']} | Width {CONFIG['hidden']}")
    ax.set_ylim(-0.025, 1.025)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.text(0.5, 0.015,
             f"First measured P reaching {100*(1-epsilon):g}% gain; arithmetic mean loss.\n"
             "Shading: pointwise 95% paired bootstrap intervals when available.",
             ha="center", va="bottom", fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(Path(root) / f"tau_vs_{key}_relu.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_paired_curves(rows, root):
    """Per-depth figures comparing ALL tau values with pointwise paired intervals."""
    for layer in sorted({r["layer"] for r in rows}):
        for field, low_field, high_field, label, stem, log_scale in (
            ("mean_best_loss", "loss_ci_low", "loss_ci_high", "Mean Best Training Loss",
             "mean_best_loss_vs_P_paired_ci", True),
            ("normalized_gain", "gain_ci_low", "gain_ci_high", "Normalized Training Gain",
             "normalized_gain_vs_P_paired_ci", False),
        ):
            fig, ax = plt.subplots(figsize=(7.2, 4.8))
            for tau in sorted({r["tau"] for r in rows if r["layer"] == layer}):
                selected = sorted((r for r in rows if r["layer"] == layer and r["tau"] == tau),
                                  key=lambda r: r["P_trainable"])
                p = np.array([r["P_trainable"] for r in selected])
                value = np.array([r[field] if r[field] is not None else np.nan for r in selected])
                low = np.array([r[low_field] if r[low_field] is not None else np.nan for r in selected])
                high = np.array([r[high_field] if r[high_field] is not None else np.nan for r in selected])
                line, = ax.plot(p, value, "o-", linewidth=1.5, markersize=3, label=rf"$\tau={tau:g}$")
                valid = np.isfinite(value) & np.isfinite(low) & np.isfinite(high)
                if log_scale:
                    valid &= (value > 0) & (low > 0) & (high > 0)
                ax.fill_between(p, low, high, where=valid, color=line.get_color(), alpha=0.12, linewidth=0)
                ax.vlines(p[valid], low[valid], high[valid], color=line.get_color(), alpha=0.35, linewidth=0.6)
            if log_scale:
                ax.set_yscale("log")
            else:
                for cutoff in (0.8, 0.9, 0.95):
                    ax.axhline(cutoff, color="0.6", linestyle="--", linewidth=0.6)
            ax.set_xlabel("Trainable Neuron Ratio P")
            ax.set_ylabel(label)
            ax.set_title(f"ReLU | d={CONFIG['input_dim']} | Depth {layer+1} | Width {CONFIG['hidden']}")
            ax.grid(True, which="both", alpha=0.2)
            ax.legend(frameon=False)
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            fig.text(0.5, 0.015, "Shading: pointwise 95% paired bootstrap intervals across model seeds;\n"
                     "conditional on the shared training dataset; no clipping or monotone fitting.",
                     ha="center", va="bottom", fontsize=8)
            for extension in ("png", "pdf"):
                fig.savefig(Path(root) / f"{stem}_depth_{layer+1:02d}_relu.{extension}",
                            dpi=300, bbox_inches="tight")
            plt.close(fig)


def save_extended_tau_analysis(results, root):
    """Add separate tables and plots without changing any legacy file or definition.

    Each bootstrap replicate uses the SAME repeat indices for every P and tau.
    Normalize each replicate's mean errors, rather than averaging individual gains.
    Gain intervals are pointwise, not simultaneous confidence bands.
    """
    ks = sorted(CONFIG["trainable_list"])
    ps = np.array(ks, dtype=np.float64) / CONFIG["hidden"]
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    ids = rng.integers(0, CONFIG["repeats"],
                      size=(CONFIG["bootstrap_samples"], CONFIG["repeats"]))
    thresholds = ((0.2, "P0_2"), (0.1, "P0_1"), (0.05, "P0_05"))
    curve_rows, threshold_rows, seed_rows, contrast_rows = [], [], [], []
    for layer in CONFIG["layer_list"]:
        caches = {}
        for tau in CONFIG["tau_list"]:
            lookup = {(r["actual_k"], r["repeat"]): r for r in results
                      if r["layer"] == layer and r["tau"] == tau}
            matrix = np.array([[lookup[k, rep]["best_loss"] for k in ks]
                               for rep in range(CONFIG["repeats"])], dtype=np.float64)
            means = matrix.mean(axis=0)
            gain, metric = threshold_metrics(ps, means)
            bootstrap_means = matrix[ids].mean(axis=1)
            denominators = bootstrap_means[:, 0] - bootstrap_means[:, -1]
            tolerances = 1e-12 * np.maximum(1.0, np.maximum(np.abs(bootstrap_means[:, 0]),
                                                         np.abs(bootstrap_means[:, -1])))
            valid = denominators > tolerances
            bootstrap_gains = np.full(bootstrap_means.shape, np.nan)
            # Basic slicing preserves the (valid_replicates, 1) endpoint dimension.
            bootstrap_gains[valid] = ((bootstrap_means[valid][:, [0]] - bootstrap_means[valid])
                                      / denominators[valid, None])
            common = {"activation": "relu", "layer": layer, "network_depth": layer+1,
                      "tau": tau, "repeats": CONFIG["repeats"]}
            row = {**common, "mean_E0": float(means[0]), "mean_E1": float(means[-1]),
                   "normalization_status": metric["status"],
                   "bootstrap_samples": len(ids), "bootstrap_valid_samples": int(valid.sum())}
            for epsilon, key in thresholds:
                point = threshold_at_gain(ps, gain, epsilon)
                samples = [threshold_at_gain(ps, g, epsilon)["grid"] for g in bootstrap_gains[valid]]
                low, high = percentile_interval(samples)
                row.update({key + "_grid": point["grid"], key + "_lower_grid": point["lower_grid"],
                            key + "_linear_interpolation": point["interpolation"],
                            key + "_sustained_grid": point["sustained_grid"],
                            key + "_grid_ci_low": low, key + "_grid_ci_high": high})
            threshold_rows.append(row)
            for j, k in enumerate(ks):
                loss_low, loss_high = percentile_interval(bootstrap_means[:, j])
                gain_low, gain_high = percentile_interval(bootstrap_gains[:, j])
                curve_rows.append({**common, "trainable_k": k, "P_trainable": float(ps[j]),
                                   "mean_best_loss": float(means[j]),
                                   "loss_ci_low": loss_low, "loss_ci_high": loss_high,
                                   "normalized_gain": float(gain[j]) if gain is not None else None,
                                   "gain_ci_low": gain_low, "gain_ci_high": gain_high,
                                   "normalization_status": metric["status"],
                                   "bootstrap_valid_gain_samples": int(valid.sum())})
            for rep in range(CONFIG["repeats"]):
                seed_gain, seed_metric = threshold_metrics(ps, matrix[rep])
                seed_row = {**common, "repeat": rep, "seed": lookup[0, rep]["seed"],
                            "normalization_status": seed_metric["status"]}
                for epsilon, key in thresholds:
                    seed_row[key + "_grid"] = threshold_at_gain(ps, seed_gain, epsilon)["grid"]
                seed_rows.append(seed_row)
            caches[tau] = (means, gain, bootstrap_means, bootstrap_gains)
        reference_tau = CONFIG["tau_list"][0]
        ref_mean, ref_gain, ref_boot_mean, ref_boot_gain = caches[reference_tau]
        for tau, (means, gain, boot_mean, boot_gain) in caches.items():
            for j, k in enumerate(ks):
                low, high = percentile_interval(boot_gain[:, j] - ref_boot_gain[:, j])
                loss_low, loss_high = percentile_interval(boot_mean[:, j] - ref_boot_mean[:, j])
                contrast_rows.append({"activation": "relu", "layer": layer, "network_depth": layer+1,
                                      "tau": tau, "reference_tau": reference_tau,
                                      "trainable_k": k, "P_trainable": float(ps[j]),
                                      "gain_difference": float(gain[j]-ref_gain[j])
                                      if gain is not None and ref_gain is not None else None,
                                      "gain_difference_ci_low": low, "gain_difference_ci_high": high,
                                      "loss_difference": float(means[j]-ref_mean[j]),
                                      "loss_difference_ci_low": loss_low, "loss_difference_ci_high": loss_high,
                                      "bootstrap_valid_gain_pairs": int(np.sum(np.isfinite(
                                          boot_gain[:, j] - ref_boot_gain[:, j])))})
    root = Path(root)
    write_tsv(root / "phase_transition_thresholds_80_90_95.txt", threshold_rows)
    write_tsv(root / "paired_curve_uncertainty.txt", curve_rows)
    write_tsv(root / "phase_thresholds_per_seed.txt", seed_rows)
    write_tsv(root / "paired_tau_contrasts.txt", contrast_rows)
    write_json(root / "extended_tau_analysis.json", {
        "threshold_definitions": {key: {"epsilon": e, "gain_fraction": 1-e}
                                  for e, key in thresholds},
        "bootstrap": {"samples": len(ids), "seed": CONFIG["bootstrap_seed"],
                      "pairing": "same repeat indices across all P and tau",
                      "interval": "pointwise 95% percentile; conditional on the shared dataset"},
        "thresholds": threshold_rows, "curves": curve_rows,
        "per_seed_thresholds": seed_rows, "paired_tau_contrasts": contrast_rows,
    })
    if CONFIG["save_curve_plots"]:
        plot_extended_threshold(threshold_rows, root, 0.2, "P0_2")
        plot_extended_threshold(threshold_rows, root, 0.05, "P0_05")
        plot_paired_curves(curve_rows, root)
    print("Extended analysis saved: 80/90/95% thresholds, paired curve intervals, tau contrasts.", flush=True)


def analyze_saved_run(directory):
    """CPU-only replotting of existing outputs; never dispatch training or recover missing weights."""
    root = Path(directory).resolve()
    metadata = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    CONFIG.update(metadata["config"])
    unique = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "raw_task_results").glob("*.json"))]
    if not unique:
        raise ValueError("No raw task results were found; nothing to analyze.")
    results = []
    for row in unique:
        if row["actual_k"] == CONFIG["hidden"]:
            for tau in CONFIG["tau_list"]:
                expanded = copy.deepcopy(row)
                expanded["tau"] = tau
                results.append(expanded)
        else:
            results.append(row)
    # Fail before writing if the run is incomplete or task keys are duplicated.
    keys = [(r["layer"], r["tau"], r["actual_k"], r["repeat"]) for r in results]
    expected = {(layer, tau, k, rep) for layer in CONFIG["layer_list"] for tau in CONFIG["tau_list"]
                for k in CONFIG["trainable_list"] for rep in range(CONFIG["repeats"])}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Saved run is incomplete or contains duplicate task keys; no analysis was written.")
    save_extended_tau_analysis(results, root)
    print(f"Analysis only; no training performed. Results: {root}", flush=True)
    return results, str(root)


def verify_saved_best_models(directory):
    """CPU smoke-test check: reload every unique checkpoint and reproduce its best loss."""
    root = Path(directory)
    dataset = np.load(root / "dataset_reference.npz")
    x, y = torch.from_numpy(dataset["x"]), torch.from_numpy(dataset["y"])
    rows = json.loads((root / "best_model_manifest.json").read_text(encoding="utf-8"))
    checked = set()
    for row in rows:
        relative = row["best_checkpoint_path"]
        if relative in checked:
            continue
        model, archive = load_best_model(root / relative, "cpu")
        with torch.no_grad():
            restored_loss = float(nn.MSELoss()(model(x), y).item())
        if archive["result"]["best_step"] != row["best_step"] or not math.isclose(
                restored_loss, row["best_loss"], rel_tol=1e-5, abs_tol=1e-6):
            raise RuntimeError(f"Checkpoint verification failed: {relative}, "
                               f"restored={restored_loss}, recorded={row['best_loss']}")
        checked.add(relative)
    print(f"Best-model restoration verified on CPU: {len(checked)} unique checkpoints.", flush=True)


def run_experiment(output_dir=None):
    validate_config()
    if CONFIG["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This run requests CUDA. Use --smoke-test for a short CPU check.")
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if CONFIG["device"] == "cuda" and CONFIG["gpu_index"] >= num_gpus:
        raise RuntimeError("Requested gpu_index is not visible.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_id = f"{CONFIG['run_id_prefix']}_{stamp}"
    root = Path(output_dir or run_id).resolve()
    root.mkdir(parents=True, exist_ok=False)
    start_iso = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    x, y = build_1d_dataset()
    np.savez_compressed(root / "dataset_reference.npz", x=x, y=y)
    metadata = build_metadata(run_id, root, start_iso, None, num_gpus)
    metadata["training"]["status"] = "running"
    write_json(root / "experiment_config.json", metadata)
    hardware = get_hardware_info(CONFIG["device"])
    if CONFIG["device"] == "cuda":
        torch.cuda.set_device(CONFIG["gpu_index"])
        hardware = get_hardware_info(CONFIG["device"])
    write_json(root / "hardware_info.json", hardware)
    pools = {}
    pool_dir = root / "initialization_pools"
    pool_dir.mkdir()
    for layer in CONFIG["layer_list"]:
        for rep in range(CONFIG["repeats"]):
            seed = experiment_seed(rep, layer)
            pool = create_shared_init_pool(hidden=CONFIG["hidden"], input_dim=CONFIG["input_dim"], layers=layer,
                                           seed=seed, gain=CONFIG["init_gain"])
            pools[(layer, rep)] = pool
            np.savez_compressed(pool_dir / f"layers_{layer:02d}_repeat_{rep:03d}.npz",
                                **{key: value.numpy() for key, value in pool.items()})
    tasks = []
    for layer in CONFIG["layer_list"]:
        for tau in CONFIG["tau_list"]:
            for k in CONFIG["trainable_list"]:
                # P1 is mathematically and numerically identical across tau.
                if k == CONFIG["hidden"] and tau != CONFIG["tau_list"][0]:
                    continue
                for rep in range(CONFIG["repeats"]):
                    tasks.append((copy.deepcopy(CONFIG), "relu", layer, tau, k, rep,
                                  pools[(layer, rep)], len(tasks), run_id))
    for task in tasks:
        task[0]["_archive_root"] = str(root)
    archive_run_source(root)
    expanded_count = len(CONFIG["layer_list"]) * len(CONFIG["tau_list"]) * len(CONFIG["trainable_list"]) * CONFIG["repeats"]
    print(f"Output: {root}\nDepths: {[i+1 for i in CONFIG['layer_list']]} "
          f"width={CONFIG['hidden']} tau={CONFIG['tau_list']} repeats={CONFIG['repeats']}\n"
          f"Unique evaluations={len(tasks)}; output rows={expanded_count}; "
          f"Adam steps={CONFIG['epochs']}; data={CONFIG['n_data']}; workers={CONFIG['max_workers']}", flush=True)
    checkpoints = root / "raw_task_results"
    checkpoints.mkdir()
    unique = []
    def collect(result):
        unique.append(result)
        write_json(checkpoints / f"task_{result['task_id']:05d}.json", result)
        if len(unique) % 5 == 0 or len(unique) == len(tasks):
            print(f"Completed {len(unique)}/{len(tasks)}; elapsed={(time.perf_counter()-start)/60:.1f} min", flush=True)
    try:
        if CONFIG["max_workers"] == 1:
            for task in tasks:
                collect(train_single_experiment(task))
        else:
            with ProcessPoolExecutor(max_workers=CONFIG["max_workers"],
                                     mp_context=mp.get_context("spawn")) as executor:
                futures = {executor.submit(train_single_experiment, task): task[7] for task in tasks}
                for future in as_completed(futures):
                    collect(future.result())
    except BaseException as exc:
        metadata["training"].update(status="failed", completed_unique_tasks=len(unique),
                                    error=repr(exc))
        write_json(root / "experiment_metadata.json", metadata)
        raise
    results = []
    for r in unique:
        if r["actual_k"] == CONFIG["hidden"]:
            for tau in CONFIG["tau_list"]:
                expanded = copy.deepcopy(r)
                expanded["tau"] = tau
                expanded["first_layer_fixed_active_fraction_predicted"] = predicted_crossing_fraction(tau, CONFIG["input_dim"])
                results.append(expanded)
        else:
            results.append(r)
    results.sort(key=lambda r: (r["tau"], r["activation"], r["layer"], r["actual_k"], r["repeat"]))
    end_iso = datetime.now().isoformat(timespec="seconds")
    cross_aggregate = []
    for tau in CONFIG["tau_list"]:
        folder = root / f"tau_{tau:g}"
        folder.mkdir()
        subset = [r for r in results if r["tau"] == tau]
        np.savez_compressed(folder / "dataset_reference.npz", x=x, y=y)
        save_summary_txt(subset, folder)
        save_summary_json(subset, folder)
        aggregate = aggregate_results(subset)
        save_aggregate_summary_txt(aggregate, folder)
        for row in aggregate:
            cross_aggregate.append({**row, "tau": tau, "network_depth": row["layer"] + 1})
        groups = {}
        for r in subset:
            groups.setdefault((r["activation"], r["layer"], r["actual_k"]), []).append(r)
        for group in groups.values():
            if CONFIG["save_trajectory_data"]:
                save_config_trajectory_data_txt(group, folder)
            if CONFIG["save_curve_plots"]:
                save_config_trajectory_plot(group, folder)
                save_config_std_plot(group, folder)
        create_p_one_stability_report(subset, folder)
        if CONFIG["save_curve_plots"]:
            plot_loss_vs_p(subset, folder)
        tau_meta = build_metadata(run_id, folder, start_iso, end_iso, num_gpus, tau)
        tau_meta["training"].update(status="completed", completed_tasks=len(subset),
                                     total_tasks=len(subset),
                                     total_wall_time_sec=time.perf_counter()-start)
        write_json(folder / "experiment_config.json", build_metadata(run_id, folder, start_iso, None, num_gpus, tau))
        write_json(folder / "experiment_metadata.json", tau_meta)
        write_json(folder / "hardware_info.json", hardware)
    save_summary_txt(results, root)
    save_summary_json(results, root)
    write_tsv(root / "aggregate_summary.txt", cross_aggregate)
    save_tau_analysis(results, root)
    if CONFIG.get("save_extended_analysis", True):
        save_extended_tau_analysis(results, root)
    write_best_model_manifest(results, root)
    metadata = build_metadata(run_id, root, start_iso, end_iso, num_gpus)
    metadata["training"].update(status="completed", completed_tasks=len(results),
                                unique_evaluations=len(unique), total_tasks=expanded_count,
                                total_wall_time_sec=time.perf_counter()-start)
    write_json(root / "experiment_metadata.json", metadata)
    print(f"\nCompleted. Results: {root}", flush=True)
    return results, str(root)


def validate_config():
    if CONFIG["activation_list"] != ["relu"]:
        raise ValueError("This pilot implements ReLU only.")
    if CONFIG["precision"] != "float32":
        raise ValueError("This version implements float32 model computation only.")
    if not isinstance(CONFIG["input_dim"], int) or CONFIG["input_dim"] < 2:
        raise ValueError("input_dim must be an integer >= 2 for the quadratic spherical target.")
    if not isinstance(CONFIG["n_data"], int) or CONFIG["n_data"] < 64:
        raise ValueError("Use integer n_data >= 64 for spherical sampling.")
    if not isinstance(CONFIG["dataset_seed"], int) or CONFIG["dataset_seed"] < 0:
        raise ValueError("dataset_seed must be a nonnegative integer.")
    if CONFIG["first_layer_radius"] != 1.0:
        raise ValueError("The reference distribution requires first_layer_radius=1.")
    if CONFIG["batch_size"] != CONFIG["n_data"]:
        raise ValueError("This implementation is full-batch: batch_size must equal n_data.")
    for key in ("hidden", "repeats", "epochs", "max_workers", "log_every", "print_every"):
        if not isinstance(CONFIG[key], int) or CONFIG[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if not CONFIG["tau_list"] or len(set(CONFIG["tau_list"])) != len(CONFIG["tau_list"]):
        raise ValueError("tau_list must be nonempty without duplicates.")
    if any(not math.isfinite(t) or t < 1 for t in CONFIG["tau_list"]):
        raise ValueError("Every tau must be finite and >= 1.")
    if not CONFIG["layer_list"] or len(set(CONFIG["layer_list"])) != len(CONFIG["layer_list"]):
        raise ValueError("layer_list must be nonempty without duplicates.")
    if any(not isinstance(l, int) or not 1 <= l < 100 for l in CONFIG["layer_list"]):
        raise ValueError("Hidden-layer counts must be integers in [1,99] for the seed formula.")
    ks = CONFIG["trainable_list"]
    if len(set(ks)) != len(ks) or any(not isinstance(k, int) or not 0 <= k <= CONFIG["hidden"] for k in ks):
        raise ValueError("trainable_list must contain unique integers between 0 and hidden.")
    if 0 not in ks or CONFIG["hidden"] not in ks:
        raise ValueError("Both P=0 and P=1 are required for normalization.")
    CONFIG["trainable_list"] = sorted(ks)
    CONFIG["tau_list"] = sorted(float(t) for t in CONFIG["tau_list"])
    if CONFIG["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda.")
    if CONFIG["bootstrap_samples"] < 0:
        raise ValueError("bootstrap_samples must be nonnegative.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-only", metavar="RUN_DIR",
                        help="Add new plots/tables to a complete saved run, without training or CUDA use.")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny CPU output-pipeline check; not scientific evidence.")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--n-data", type=int)
    parser.add_argument("--input-dim", type=int, help="Sphere ambient dimension d (default 20).")
    parser.add_argument("--dataset-seed", type=int, help="Shared spherical data seed; independent of model seeds.")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("--tau-list", type=float, nargs="+")
    parser.add_argument("--k-list", type=int, nargs="+")
    parser.add_argument("--depths", type=int, nargs="+", help="Total depths including output layer, e.g. 2 5.")
    parser.add_argument("--output-dir", help="New directory; existing directories are not overwritten.")
    parser.add_argument("--no-plots", action="store_true", help="Keep all numerical/trajectory text outputs; skip PNG plots.")
    args = parser.parse_args()
    if args.analyze_only:
        return analyze_saved_run(args.analyze_only)
    if args.smoke_test:
        CONFIG.update(hidden=8, layer_list=[1, 4], tau_list=[1.0, 2.0],
                      trainable_list=[0, 1, 4, 8], repeats=2,
                      n_data=128, batch_size=128, epochs=3,
                      max_workers=1, device="cpu", log_every=1,
                      print_every=100, bootstrap_samples=20)
    for argument, key in [(args.device, "device"), (args.epochs, "epochs"),
                          (args.repeats, "repeats"), (args.workers, "max_workers"),
                          (args.gpu_index, "gpu_index"), (args.tau_list, "tau_list"),
                          (args.k_list, "trainable_list"), (args.input_dim, "input_dim"),
                          (args.dataset_seed, "dataset_seed")]:
        if argument is not None:
            CONFIG[key] = argument
    if args.n_data is not None:
        CONFIG["n_data"] = CONFIG["batch_size"] = args.n_data
    if args.depths is not None:
        if any(d < 2 for d in args.depths):
            parser.error("Total network depths must be >= 2.")
        CONFIG["layer_list"] = [d-1 for d in args.depths]
    if args.no_plots:
        CONFIG["save_curve_plots"] = False
    if args.smoke_test:
        result = run_experiment(args.output_dir)
        verify_saved_best_models(result[1])
        return result
    return run_experiment(args.output_dir)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

'''
exec(compile(_LEGACY_SOURCE, __file__ + "::legacy", "exec"), old.__dict__)
# Public restoration entry point; architecture and frozen flags are unchanged.
load_best_model = old.load_best_model

# Spherical spectrum, target definitions and continuous leverage sampler.
"""Target-free continuous approximate ridge-leverage sampling for spherical ReLU.

No PyTorch required. rho=Unif(S^d), mu=Unif(S^(d-1)), phi=(w.x+b)+.
Funk-Hecke coefficients a_l(b)=E_t[(sqrt(1-b*b)*t+b)+ Q_l(t)].
xi_l=E_b[a_l(b)^2]; N_l=dimension of degree-l spherical harmonics.
Rotational symmetry gives s_lambda(b)=sum_l N_l*a_l(b)^2/(xi_l+lambda).
The omitted nonnegative spectrum is bounded above by its feature energy/lambda.
We include that upper tail approximation and report its contribution explicitly.
"""
import math
import numpy as np


def sphere_points(n, dimension, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, dimension))
    return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)


def harmonic_dimension(d, ell):
    return math.comb(d + ell - 1, ell) - (math.comb(d + ell - 3, ell - 2) if ell >= 2 else 0)


def spectral_table(d=20, degree=32, grid_size=4097, quadrature=160):
    if d < 3 or degree < 6 or grid_size < 129 or quadrature < 32:
        raise ValueError('Require d>=3, degree>=6, grid_size>=129, quadrature>=32.')
    b = np.linspace(-1., 1., grid_size)
    radius = np.sqrt(np.maximum(0., 1. - b*b))
    lower = np.clip(-b / np.maximum(radius, 1e-300), -1., 1.)
    nodes, weights = np.polynomial.legendre.leggauss(quadrature)
    t = lower[:, None] + (1. - lower[:, None]) * (nodes[None, :] + 1.) / 2.
    factor = (1. - lower[:, None]) * weights[None, :] / 2.
    c_t = math.exp(math.lgamma(d/2) - math.lgamma((d-1)/2)) / math.sqrt(math.pi)
    density_t = c_t * np.maximum(0., 1. - t*t)**((d-3)/2)
    phi = np.maximum(radius[:, None]*t + b[:, None], 0.)
    integrand = factor * density_t * phi
    feature_energy = np.sum(integrand * phi, axis=1)
    a = np.zeros((grid_size, degree+1))
    q_previous = np.ones_like(t)
    q_current = t.copy()
    a[:, 0] = integrand.sum(axis=1)
    a[:, 1] = np.sum(integrand*q_current, axis=1)
    alpha = (d-2)/2
    for ell in range(1, degree):
        q_next = 2*(ell+alpha)/(ell+2*alpha)*t*q_current - ell/(ell+2*alpha)*q_previous
        a[:, ell+1] = np.sum(integrand*q_next, axis=1)
        q_previous, q_current = q_current, q_next
    # Outside crossing region ReLU is zero or exactly affine.
    positive = b >= 1/math.sqrt(2)
    negative = b <= -1/math.sqrt(2)
    a[negative] = 0.
    a[positive] = 0.
    a[positive, 0] = b[positive]
    a[positive, 1] = radius[positive]/d
    feature_energy[negative] = 0.
    feature_energy[positive] = b[positive]**2 + radius[positive]**2/d
    c_b = math.exp(math.lgamma((d+1)/2)-math.lgamma(d/2))/math.sqrt(math.pi)
    density_b = c_b*np.maximum(0., 1-b*b)**((d-2)/2)
    # Trapezoidal grid integrates bias density, including the crossing points.
    mass = float(trapezoid(density_b, b))
    density_b /= mass
    xi = trapezoid(a*a*density_b[:, None], b, axis=0)
    multiplicity = np.array([harmonic_dimension(d, ell) for ell in range(degree+1)], dtype=np.float64)
    represented = (a*a*multiplicity[None, :]).sum(axis=1)
    residual = feature_energy - represented
    if residual.min() < -1e-8:
        raise ArithmeticError('Quadrature violates nonnegative spectral tail; increase --quadrature.')
    tail = np.maximum(residual, 0.)
    trace = float(trapezoid(feature_energy*density_b, b))
    if abs(trace - 1/(d+1)) > 1e-6:
        raise ArithmeticError('Kernel trace check failed; increase grid/quadrature resolution.')
    return dict(d=np.array(d), b=b, a=a, xi=xi, multiplicity=multiplicity,
                density_b=density_b, tail=tail, feature_energy=feature_energy,
                trace=np.array(trace), density_mass=np.array(mass),
                quadrature=np.array(quadrature), degree=np.array(degree))


def leverage_distribution(table, width, lambda_value=None, uniform_floor=1e-3):
    b, a, xi = table['b'], table['a'], table['xi']
    n, density = table['multiplicity'], table['density_b']
    tail_trace = float(trapezoid(table['tail']*density, b))
    goal = width/math.log(width)
    def effective(lam):
        return float(np.sum(n*xi/(xi+lam)) + tail_trace/lam)
    if lambda_value is None:
        lo, hi = 1e-15, 1.
        while effective(hi) > goal:
            hi *= 2
        for _ in range(100):
            mid = math.sqrt(lo*hi)
            if effective(mid) > goal:
                lo = mid
            else:
                hi = mid
        lam = math.sqrt(lo*hi)
    else:
        lam = float(lambda_value)
        if not np.isfinite(lam) or lam <= 0:
            raise ValueError('lambda must be finite and positive.')
    scores = np.sum(a*a*(n/(xi+lam))[None, :], axis=1) + table['tail']/lam
    pdf = np.maximum(0., scores*density)
    area = (pdf[1:]+pdf[:-1])*np.diff(b)/2
    cdf = np.r_[0., np.cumsum(area)]
    normalization = float(cdf[-1])
    if not 0 <= uniform_floor < 1:
        raise ValueError('uniform_floor must be in [0,1).')
    # A small reference component gives positive density also for zero features.
    pdf = (1-uniform_floor)*pdf/normalization + uniform_floor*density
    area = (pdf[1:]+pdf[:-1])*np.diff(b)/2
    cdf = np.r_[0., np.cumsum(area)]
    cdf /= cdf[-1]
    upper = effective(lam)
    lower = float(np.sum(n*xi/(xi+lam)))
    return dict(b=b, scores=scores, pdf=pdf, cdf=cdf, lambda0=np.array(lam),
                uniform_floor=np.array(uniform_floor),
                effective_dimension_goal=np.array(goal), effective_dimension_lower=np.array(lower),
                effective_dimension_upper=np.array(upper),
                tail_upper_contribution=np.array(tail_trace/lam),
                tail_relative_upper=np.array(tail_trace/lam/upper),
                normalization=np.array(normalization))


def sample_leverage(distribution, n, d, seed):
    """Continuous inverse-CDF bias sample, independent uniform weight direction.

    PDF approximated piecewise linearly; invert each quadratic CDF segment.
    Unlike candidate-pool resampling this produces continuous joint directions.
    """
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    cdf, grid, pdf = distribution['cdf'], distribution['b'], distribution['pdf']
    index = np.clip(np.searchsorted(cdf, u, side='right')-1, 0, len(grid)-2)
    dx = grid[index+1]-grid[index]
    slope = (pdf[index+1]-pdf[index])/dx
    area = u-cdf[index]
    discriminant = np.maximum(0., pdf[index]**2+2*slope*area)
    denom = pdf[index]+np.sqrt(discriminant)
    displacement = np.divide(2*area, denom, out=np.zeros_like(area), where=denom>0)
    bias = grid[index]+np.clip(displacement, 0., dx)
    direction = rng.normal(size=(n, d))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return np.column_stack((direction*np.sqrt(np.maximum(0., 1-bias*bias))[:, None], bias)).astype(np.float32)


def target_values(x, name, xi):
    d = x.shape[1]
    if name == 'mixed_2_4':
        if d != 5:
            raise ValueError('S3 mixed_2_4 requires input_dim=5.')
        z = x.astype(np.float64)
        y2 = math.sqrt(35/92)*(4*z[:, 0]**2 + 2*z[:, 1]**2 + z[:, 2]**2 - 3*z[:, 3]**2 - 4*z[:, 4]**2)
        y4 = math.sqrt(3465)*np.prod(z[:, :4], axis=1)
        return (math.sqrt(0.9)*y2 + math.sqrt(0.1)*y4).astype(np.float32)[:, None]
    if name == 'quadratic_full5':
        if d != 5:
            raise ValueError('S2 quadratic_full5 requires input_dim=5.')
        z = x.astype(np.float64)
        quadratic = 4*z[:, 0]**2 + 2*z[:, 1]**2 + z[:, 2]**2 - 3*z[:, 3]**2 - 4*z[:, 4]**2
        return (math.sqrt(35/92)*quadratic).astype(np.float32)[:, None]
    if name == 'quadratic':
        return (math.sqrt(d*(d+2))*x[:, 0].astype(np.float64)*x[:, 1]).astype(np.float32)[:, None]
    if name != 'multifrequency':
        raise ValueError(name)
    y = np.zeros(len(x), dtype=np.float64)
    for ell in range(2, 7):
        normalizer = math.sqrt(math.prod(d+2*r for r in range(ell)))
        y += math.sqrt(float(xi[ell])/5)*normalizer*np.prod(x[:, :ell].astype(np.float64), axis=1)
    return y.astype(np.float32)[:, None]


def target_metadata(name, xi):
    xi2 = float(xi[2])
    if not math.isfinite(xi2) or xi2 <= 0:
        raise ValueError('Reference degree-two eigenvalue must be positive and finite.')
    quadratic_formula = 'sqrt(35/92)*(4*x1^2+2*x2^2+x3^2-3*x4^2-4*x5^2)'
    if name == 'mixed_2_4':
        xi4 = float(xi[4])
        if not math.isfinite(xi4) or xi4 <= 0:
            raise ValueError('S3 requires a positive, finite degree-four eigenvalue.')
        formula = 'sqrt(0.9)*('+quadratic_formula+')+sqrt(0.1)*sqrt(3465)*x1*x2*x3*x4'
        norm_squared = 0.9/xi2 + 0.1/xi4
        output_scale = 1/math.sqrt(norm_squared)
        mse_scale = output_scale**2
        return dict(formula=formula, L2_squared=1., mean=0.,
            RKHS_squared=norm_squared, degrees=[2, 4], xi2=xi2, xi4=xi4,
            degree_L2_energy={'2': 0.9, '4': 0.1},
            quadratic_coefficients=[4., 2., 1., -3., -4.],
            quadratic_normalization=math.sqrt(35/92), quartic_normalization=math.sqrt(3465),
            output_scale=output_scale, mse_scale=mse_scale,
            output_scale_formula='c=(0.9/xi2+0.1/xi4)^(-1/2)',
            reported_formula='c*('+formula+')',
            reported_L2_squared=mse_scale, reported_RKHS_squared=1.,
            definition='S3: orthogonal degree-two and degree-four spherical harmonics in d=5',
            training='Fit L2-unit Y3 with raw MSE; report target and predictions multiplied by the common c.')
    if name == 'quadratic_full5':
        formula = quadratic_formula
        target_details = dict(
            input_dimension=5, quadratic_coefficients=[4., 2., 1., -3., -4.],
            quadratic_trace=0., quadratic_frobenius_squared=46.,
            normalization=math.sqrt(35/92), mean=0.,
            definition='S2: trace-zero five-dimensional quadratic, degree-two spherical harmonic')
    elif name == 'quadratic':
        formula = 'sqrt(d*(d+2))*x1*x2'
        target_details = dict(definition='Original S1 coordinate-interaction target; optional control')
    else:
        raise ValueError('Supported targets: mixed_2_4 (S3), quadratic_full5 (S2), quadratic (S1).')
    return dict(formula=formula, L2_squared=1.,
        RKHS_squared=1/xi2, degrees=[2], xi2=xi2,
        reported_formula=('sqrt(xi2)*('+formula+')' if name == 'quadratic_full5'
                          else 'sqrt(xi2)*sqrt(d*(d+2))*x1*x2'),
        reported_L2_squared=xi2, reported_RKHS_squared=1.,
        output_scale=math.sqrt(xi2), mse_scale=xi2,
        training='Fit the L2-unit target; apply the same scale to target and predictions for reporting.',
        **target_details)


def direct_kernel_eigenvalues(d, degree=6, quadrature=512):
    """Independent check using the closed-form augmented arc-cosine kernel.

    k(t)=[sqrt(1-u^2)+(pi-acos(u))*u]/[pi*(d+1)], u=(1+t)/2.
    """
    t, weights = np.polynomial.legendre.leggauss(quadrature)
    density = np.maximum(0., 1-t*t)**((d-3)/2)
    weights *= density
    weights /= weights.sum()
    u = (1+t)/2
    kernel = (np.sqrt(1-u*u)+(np.pi-np.arccos(u))*u)/(np.pi*(d+1))
    alpha = (d-2)/2
    previous, current = np.ones_like(t), t.copy()
    xi = [float(np.sum(weights*kernel)), float(np.sum(weights*kernel*current))]
    for ell in range(1, degree):
        following = 2*(ell+alpha)/(ell+2*alpha)*t*current-ell/(ell+2*alpha)*previous
        xi.append(float(np.sum(weights*kernel*following)))
        previous, current = current, following
    return np.asarray(xi)


THRESHOLDS = ((80, 0.20, 'P0_2'), (85, 0.15, 'P0_15'),
              (90, 0.10, 'P0_1'), (95, 0.05, 'P0_05'))

K_GRIDS = CONFIG['trainable_lists']  # Compatibility alias; edit the top CONFIG.


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def configure(config):
    old.CONFIG.clear()
    old.CONFIG.update(config)
    old.configure_worker()


def create_pool(config, rep, distribution):
    width, d = config['hidden'], config['input_dim']
    seed = config['base_seed'] + rep*100 + 1
    # Unchanged original pool supplies independent fixed features and output init.
    pool = old.create_shared_init_pool(width, d, 1, seed, config['init_gain'])
    free_seed = seed + 400000
    if config['initialization'] == 'leverage':
        free = sample_leverage(distribution, width, d, free_seed)
    else:
        free = sphere_points(width, d+1, free_seed)
    pool['free_w'] = torch.from_numpy(free[:, :d].copy())
    pool['free_b'] = torch.from_numpy(free[:, d].copy())
    return pool


def initialize(model, pool, tau):
    # Original transformation acts only on frozen rows, and original output init.
    old.apply_shared_init_to_model(model, pool, tau)
    fixed = model.fixed_k
    layer = model.layers[0]
    if layer.train_linear is not None:
        with torch.no_grad():
            layer.train_linear.weight.copy_(pool['free_w'][fixed:])
            layer.train_linear.bias.copy_(pool['free_b'][fixed:])
    # Trainable suffix grows as k increases; fixed prefix shrinks. Two independent
    # full-width pools remain shared across all k, tau, and targets for each seed.


@torch.no_grad()
def evaluate_mse(model, x, y, batch_size):
    total = 0.
    for start in range(0, len(x), batch_size):
        residual = (model(x[start:start+batch_size])-y[start:start+batch_size]).double()
        total += float(torch.sum(residual*residual).item())
    value = total/len(x)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite test MSE.')
    return value


def train_task(task):
    config, tau, k, rep, pool, task_id, run_id = task
    # Plain NumPy IPC avoids PyTorch's extra shared-tensor socket transport.
    pool = {key:torch.from_numpy(value) if isinstance(value,np.ndarray) else value
            for key,value in pool.items()}
    configure(config)
    if config['device'] == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; use --smoke-test for a CPU check.')
        torch.cuda.set_device(config['gpu_index'])
        device = torch.device('cuda', config['gpu_index'])
        torch.cuda.reset_peak_memory_stats(device)
    else:
        device = torch.device('cpu')
    seed = config['base_seed'] + rep*100 + 1
    old.set_seed(seed)
    root = Path(config['_archive_root'])
    with np.load(root/'dataset_reference.npz') as data:
        x = torch.from_numpy(data['x']).to(device)
        y = torch.from_numpy(data['y']).to(device)
    with np.load(root/'dataset_test.npz') as data:
        xt = torch.from_numpy(data['x']).to(device)
        yt = torch.from_numpy(data['y']).to(device)
    model = old.HybridNet1D(input_dim=config['input_dim'], hidden=config['hidden'],
                            trainable_k=k, layers=1, activation='relu').to(device)
    initialize(model, pool, tau)
    stats = old.count_parameters(model)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=config['lr_factor'], patience=config['lr_patience'],
        threshold=config['lr_threshold'], min_lr=config['min_lr'])
    loss_fn = torch.nn.MSELoss()
    start = time.perf_counter()
    test_seconds = 0.
    trajectory = dict(step=[], learning_rate=[], loss=[], cumulative_training_time_sec=[])
    test_trajectory = dict(step=[], mse=[], cumulative_time_sec=[])
    def record_train(step, loss):
        trajectory['step'].append(step)
        trajectory['learning_rate'].append(float(optimizer.param_groups[0]['lr']))
        trajectory['loss'].append(loss)
        trajectory['cumulative_training_time_sec'].append(time.perf_counter()-start)
    def record_test(step):
        nonlocal test_seconds
        t = time.perf_counter()
        value = evaluate_mse(model, xt, yt, config['test_batch_size'])
        test_seconds += time.perf_counter()-t
        test_trajectory['step'].append(step)
        test_trajectory['mse'].append(value)
        test_trajectory['cumulative_time_sec'].append(time.perf_counter()-start)
        return value
    with torch.no_grad():
        initial = float(loss_fn(model(x), y).item())
    best_loss, best_step = initial, 0
    best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    pairs = tuple((best_state[name], p.detach()) for name, p in model.named_parameters() if p.requires_grad)
    record_train(0, initial)
    record_test(0)
    for step in range(1, config['epochs']+1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        value = float(loss.detach().item())
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite train MSE, task {task_id}, step {step}.')
        # As in the original solver: pre-update loss corresponds to step-1.
        if value < best_loss:
            best_loss, best_step = value, step-1
            old.capture_best_parameters(pairs)
        loss.backward()
        if config['gradient_clip_norm'] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'])
        optimizer.step()
        scheduler.step(value)
        log_train = step == 1 or step % config['log_every'] == 0 or step == config['epochs']
        log_test = step % config['test_every'] == 0 or step == config['epochs']
        if log_train or log_test:
            with torch.no_grad():
                post = float(loss_fn(model(x), y).item())
            if not math.isfinite(post):
                raise FloatingPointError(f'Nonfinite updated MSE at step {step}.')
            if post < best_loss:
                best_loss, best_step = post, step
                old.capture_best_parameters(pairs)
            if log_train:
                record_train(step, post)
        if log_test:
            record_test(step)
        if step % config['print_every'] == 0:
            print(f"{config['target']} w={config['hidden']} init={config['initialization']} "
                  f'tau={tau:g} k={k} rep={rep} step={step} best_train={best_loss:.6e}', flush=True)
    final_test = test_trajectory['mse'][-1]
    model.load_state_dict(best_state)
    t = time.perf_counter()
    best_test = evaluate_mse(model, xt, yt, config['test_batch_size'])
    test_seconds += time.perf_counter()-t
    with torch.no_grad():
        best_recomputed = float(loss_fn(model(x), y).item())
    tolerance = 2e-5*max(best_loss, 1e-12)
    if abs(best_recomputed-best_loss) > tolerance:
        raise ArithmeticError('Best checkpoint and recorded training MSE disagree.')
    stability = old.check_stability(trajectory)
    # Existing summary-column names retained. New fields append rather than replace.
    p0 = dict(p0_solver_rank=None, p0_solver_rcond=None, p0_float64_solver_loss=None,
              p0_float32_candidate_loss=None, p0_solution_accepted=None, p0_initial_loss=None,
              p0_output_coefficient_norm=None)
    result = dict(
        run_id=run_id, task_id=task_id, activation='relu', layer=1, repeat=rep, seed=seed,
        nominal_k=k, nominal_P=k/config['hidden'], actual_k=k, actual_P=k/config['hidden'],
        fixed_neurons_per_layer=config['hidden']-k, hidden_width=config['hidden'],
        input_dim=config['input_dim'], dataset_seed=config['dataset_seed'],
        target_function=config['target_name'], epochs_budget=config['epochs'],
        batch_size=config['batch_size'], base_lr=config['lr'], min_lr=config['min_lr'],
        lr_factor=config['lr_factor'], lr_patience=config['lr_patience'],
        lr_threshold=config['lr_threshold'], gradient_clip_norm=config['gradient_clip_norm'],
        init_gain=config['init_gain'], **stats, best_loss=best_loss, best_step=best_step,
        final_loss=trajectory['loss'][-1], final_lr=float(optimizer.param_groups[0]['lr']),
        epochs_used=config['epochs'], training_time_sec=time.perf_counter()-start,
        peak_gpu_memory_allocated_gb=torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.,
        peak_gpu_memory_reserved_gb=torch.cuda.max_memory_reserved(device)/1024**3 if device.type=='cuda' else 0.,
        final_window_stable=stability['stable'], final_window_relative_std=stability['relative_std'],
        p_one_stability_warning='P=1 final window has not stabilized.' if k==config['hidden'] and not stability['stable'] else None,
        trajectory=trajectory, tau=float(tau), network_depth=2,
        tau_applied_to='all_hidden_layers_fixed_neurons_only',
        first_layer_reference_seed=seed+config['first_layer_seed_offset'],
        training_method='full_batch_adam', shared_P1=k==config['hidden'],
        source_tau=float(tau), source_task_id=task_id,
        **old.first_layer_diagnostics(pool, tau, k), **p0,
        target=config['target'], initialization=config['initialization'],
        free_initialization_seed=seed+400000, lambda0=config['lambda0'],
        best_test_mse=best_test, best_checkpoint_training_mse_recomputed=best_recomputed,
        final_test_mse=final_test, test_seed=config['test_seed'], n_test=config['n_test'],
        test_every=config['test_every'], test_evaluation_time_sec=test_seconds,
        checkpoint_selection='minimum training MSE only; test excluded',
    )
    trajectory['loss_rkhs'] = [config['mse_scale']*value for value in trajectory['loss']]
    test_trajectory['mse_rkhs'] = [config['mse_scale']*value for value in test_trajectory['mse']]
    result.update(experiment_id='S3', xi2=config['xi2'], xi4=config['xi4'],
        mse_scale=config['mse_scale'], target_degrees=config['target_degrees'],
        output_scale=config['output_scale'], reported_target_function=config['reported_target_name'],
        best_loss_rkhs=config['mse_scale']*best_loss,
        final_loss_rkhs=config['mse_scale']*result['final_loss'],
        best_test_mse_rkhs=config['mse_scale']*best_test,
        final_test_mse_rkhs=config['mse_scale']*final_test)
    result['best_checkpoint_path'] = old.save_best_checkpoint(best_state, result)
    # Extended checkpoint makes the actual two-pool init and test dataset traceable.
    path = root/result['best_checkpoint_path']
    archive = torch.load(path, map_location='cpu', weights_only=True)
    archive['initialization_pool_relative_path'] = f'initialization_pools/layers_01_repeat_{rep:03d}.npz'
    archive['test_dataset_relative_path'] = 'dataset_test.npz'
    archive['output_scale'] = config['output_scale']
    archive['xi2'] = config['xi2']
    archive['xi4'] = config['xi4']
    archive['mse_scale'] = config['mse_scale']
    archive['target_degrees'] = config['target_degrees']
    archive['target_metadata'] = target_metadata(config['target'], np.array([0., 0., config['xi2'], 0., config['xi4']]))
    archive['prediction_semantics'] = 'state_dict stores g; reported f=output_scale*g'
    archive['reported_target_function'] = config['reported_target_name']
    temporary = path.with_suffix('.pt.tmp')
    torch.save(archive, temporary)
    temporary.replace(path)
    result['test_trajectory'] = test_trajectory
    del model, x, y, xt, yt, best_state, pairs
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def expand_results(unique, config):
    results = []
    for r in unique:
        for tau in config['tau_list'] if r['actual_k']==config['hidden'] else [r['tau']]:
            row = copy.deepcopy(r)
            row['tau'] = float(tau)
            row['first_layer_fixed_active_fraction_predicted'] = old.predicted_crossing_fraction(tau, config['input_dim'])
            results.append(row)
    return sorted(results, key=lambda r:(r['tau'],r['actual_k'],r['repeat']))


def flatten(row):
    return {k:v for k,v in row.items() if k not in ('trajectory','test_trajectory')}


def export_summaries(results, root, config):
    configure(config)
    flat = [flatten(row) for row in results]
    atomic_json(root/'experiment_results.json', flat)
    old.write_tsv(root/'experiment_summary.txt', flat)
    old.write_best_model_manifest(results, root)
    for tau in config['tau_list']:
        folder = root/f'tau_{tau:g}'
        folder.mkdir(exist_ok=True)
        subset = [r for r in results if r['tau']==tau]
        old.save_summary_txt([dict(flatten(r), trajectory=r['trajectory']) for r in subset], folder)
        old.save_summary_json([dict(flatten(r), trajectory=r['trajectory']) for r in subset], folder)
        old.save_aggregate_summary_txt(old.aggregate_results(subset), folder)
        old.create_p_one_stability_report(subset, folder)
        for k in config['trainable_list']:
            group = [r for r in subset if r['actual_k']==k]
            old.save_config_trajectory_data_txt(group, folder)
            if config['save_curve_plots']:
                old.save_config_trajectory_plot(group, folder)
                old.save_config_std_plot(group, folder)
            records = [dict(repeat=r['repeat'], step=step, test_mse=value)
                       for r in group for step,value in zip(r['test_trajectory']['step'],r['test_trajectory']['mse'])]
            test_dir = folder/'test_curves'/'relu'/'layers_01'/f'P_{k/config["hidden"]:.6f}'
            test_dir.mkdir(parents=True, exist_ok=True)
            old.write_tsv(test_dir/f'k_trainable_{k:03d}_test_trajectory_data.txt', records)
        if config['save_curve_plots']:
            old.plot_loss_vs_p(subset, folder)
    old.save_tau_analysis(results, root)
    old.save_extended_tau_analysis(results, root)


def gain_and_threshold(p, means):
    den = means[0]-means[-1]
    tol = 1e-12*max(abs(means[0]), abs(means[-1]), np.finfo(float).tiny)
    if den <= tol:
        return None, dict(status='nonpositive_or_tiny_total_improvement',
                          P90_grid=None, P90_interpolated=None, P90_sustained=None)
    gain = (means[0]-means)/den
    j = int(np.flatnonzero(gain>=.9)[0])
    interp = p[j] if j==0 else p[j-1]+(.9-gain[j-1])/(gain[j]-gain[j-1])*(p[j]-p[j-1])
    sustained = next(float(p[i]) for i in range(len(p)) if np.all(gain[i:]>=.9))
    return gain, dict(status='valid', P90_grid=float(p[j]), P90_interpolated=float(interp),
                      P90_sustained=sustained)


def metric_statistics(results, config, metric):
    ks, repeats = config['trainable_list'], config['repeats']
    p = np.array(ks)/config['hidden']
    rng = np.random.default_rng(config['bootstrap_seed'])
    indices = rng.integers(0, repeats, size=(config['bootstrap_samples'], repeats))
    curves, phases = [], []
    for tau in config['tau_list']:
        lookup = {(r['actual_k'],r['repeat']):r for r in results if r['tau']==tau}
        matrix = np.array([[lookup[k,rep][metric] for k in ks] for rep in range(repeats)])
        means = matrix.mean(axis=0)
        gain, phase = gain_and_threshold(p, means)
        boots = matrix[indices].mean(axis=1)
        gains = []
        threshold_boot = []
        for values in boots:
            g, met = gain_and_threshold(p,values)
            if g is not None:
                gains.append(g)
                threshold_boot.append(met['P90_grid'])
        err_ci = np.percentile(boots,[2.5,97.5],axis=0)
        gain_ci = np.percentile(gains,[2.5,97.5],axis=0) if gains else np.full((2,len(p)),np.nan)
        for j,k in enumerate(ks):
            curves.append(dict(metric=metric, tau=tau, hidden_width=config['hidden'], k=k,
                               P=float(p[j]), mean_mse=float(means[j]), std_mse=float(matrix[:,j].std()),
                               mse_ci_low=float(err_ci[0,j]), mse_ci_high=float(err_ci[1,j]),
                               gain=float(gain[j]) if gain is not None else None,
                               gain_ci_low=float(gain_ci[0,j]) if gains else None,
                               gain_ci_high=float(gain_ci[1,j]) if gains else None,
                               bootstrap_valid=len(gains)))
        ci = np.percentile(threshold_boot,[2.5,97.5]) if threshold_boot else [None,None]
        phases.append(dict(metric=metric,tau=tau,hidden_width=config['hidden'],
                           mean_E0=float(means[0]),mean_E1=float(means[-1]),
                           total_improvement=float(means[0]-means[-1]),**phase,
                           P90_ci_low=float(ci[0]) if ci[0] is not None else None,
                           P90_ci_high=float(ci[1]) if ci[1] is not None else None,
                           bootstrap_valid=len(gains),bootstrap_requested=len(indices)))
    return curves, phases


def all_threshold_statistics(results, config, metric):
    """Four measured gain thresholds; reuse the legacy definition and seed pairing.

    These additions do not change metric_statistics or its existing P90 outputs.
    Bootstrap intervals are pointwise and conditional on fixed train/test inputs.
    """
    ks, repeats = config['trainable_list'], config['repeats']
    p = np.asarray(ks, dtype=np.float64)/config['hidden']
    rng = np.random.default_rng(config['bootstrap_seed'])
    indices = rng.integers(0, repeats, size=(config['bootstrap_samples'], repeats))
    summary, per_seed = [], []
    for tau in config['tau_list']:
        lookup = {(r['actual_k'], r['repeat']): r for r in results if r['tau']==tau}
        matrix = np.asarray([[lookup[k, rep][metric] for k in ks]
                             for rep in range(repeats)], dtype=np.float64)
        means = matrix.mean(axis=0)
        gain, phase = gain_and_threshold(p, means)
        bootstrap_gains = [gain_and_threshold(p, values)[0]
                           for values in matrix[indices].mean(axis=1)]
        for percent, epsilon, name in THRESHOLDS:
            threshold = old.threshold_at_gain(p, gain, epsilon)
            boot = [old.threshold_at_gain(p, g, epsilon)['grid']
                    for g in bootstrap_gains if g is not None]
            low, high = old.percentile_interval(boot)
            summary.append(dict(metric=metric, target=config['target'],
                initialization=config['initialization'], hidden_width=config['hidden'],
                tau=float(tau), gain_percent=percent, epsilon=epsilon,
                threshold_name=name, repeats=repeats, status=phase['status'],
                mean_E0=float(means[0]), mean_E1=float(means[-1]),
                P_grid=threshold['grid'], P_lower_grid=threshold['lower_grid'],
                P_interpolated=threshold['interpolation'],
                P_sustained=threshold['sustained_grid'],
                P_ci_low=low, P_ci_high=high,
                bootstrap_valid=len(boot), bootstrap_requested=len(indices)))
        for rep, values in enumerate(matrix):
            seed_gain, seed_phase = gain_and_threshold(p, values)
            for percent, epsilon, name in THRESHOLDS:
                threshold = old.threshold_at_gain(p, seed_gain, epsilon)
                per_seed.append(dict(metric=metric, target=config['target'],
                    initialization=config['initialization'], hidden_width=config['hidden'],
                    tau=float(tau), repeat=rep, seed=lookup[ks[0], rep]['seed'],
                    gain_percent=percent, epsilon=epsilon, threshold_name=name,
                    status=seed_phase['status'], P_grid=threshold['grid'],
                    P_lower_grid=threshold['lower_grid'],
                    P_interpolated=threshold['interpolation'],
                    P_sustained=threshold['sustained_grid']))
    return summary, per_seed


def draw_threshold_series(ax, rows, label=None, color=None):
    rows = sorted(rows, key=lambda row: row['tau'])
    numeric = lambda key: np.asarray([r[key] if r[key] is not None else np.nan
                                     for r in rows], dtype=np.float64)
    tau = np.asarray([r['tau'] for r in rows], dtype=np.float64)
    values, low, high = numeric('P_grid'), numeric('P_ci_low'), numeric('P_ci_high')
    if np.any(np.isfinite(values)):
        line, = ax.plot(tau, values, 'o-', ms=4, label=label, color=color)
        ax.fill_between(tau, low, high, color=line.get_color(), alpha=.16)
        # Measured thresholds can be quantized or CIs can collapse to one grid point.
        ax.vlines(tau, low, high, color=line.get_color(), alpha=.5, lw=.8)
    else:
        ax.text(.5, .5, 'No valid endpoint improvement', ha='center',
                transform=ax.transAxes, fontsize=9)
    ax.set_xscale('log')
    ax.set_xticks(tau, labels=[f'{t:g}' for t in tau])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-.02, 1.04)
    ax.set_xlabel('Initialization scale tau')
    ax.grid(alpha=.2)


def plot_all_thresholds(rows, folder, config, label):
    title = f"{config['target']} | width {config['hidden']} | {config['initialization']} | {label}"
    for percent, epsilon, name in THRESHOLDS:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        draw_threshold_series(ax, [r for r in rows if r['gain_percent']==percent])
        ax.set_ylabel(rf'Trainable proportion $P_{{{epsilon:g}}}$')
        ax.set_title(f'{percent}% gain threshold')
        fig.suptitle(title)
        fig.text(.5, .005, 'First measured P; pointwise 95% paired bootstrap intervals.',
                 ha='center', fontsize=8)
        save_figure(fig, folder, f'{label}_tau_vs_{name}', config['plot_formats'])
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (percent, epsilon, name) in zip(axes.flat, THRESHOLDS):
        draw_threshold_series(ax, [r for r in rows if r['gain_percent']==percent])
        ax.set(title=f'{percent}% gain: '+rf'$P_{{{epsilon:g}}}$', ylabel='Trainable proportion P')
    fig.suptitle(title)
    fig.text(.5, .005, 'First measured P; pointwise 95% paired bootstrap intervals.',
             ha='center', fontsize=8)
    save_figure(fig, folder, f'{label}_thresholds_80_85_90_95', config['plot_formats'])


def save_figure(fig, folder, name, formats):
    fig.tight_layout()
    for suffix in formats:
        fig.savefig(folder/f'{name}.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_metric(curves, folder, config, label):
    fig, (error_ax,gain_ax) = plt.subplots(1,2,figsize=(11,4.3))
    for index,tau in enumerate(config['tau_list']):
        group = [r for r in curves if r['tau']==tau]
        x = np.array([r['P'] for r in group])
        color = plt.get_cmap('viridis')(index/max(1,len(config['tau_list'])-1))
        error_ax.plot(x,[r['mean_mse'] for r in group],'o-',ms=3,color=color,label=f'tau={tau:g}')
        error_ax.fill_between(x,[r['mse_ci_low'] for r in group],[r['mse_ci_high'] for r in group],color=color,alpha=.10)
        if group[0]['gain'] is not None:
            gain_ax.plot(x,[r['gain'] for r in group],'o-',ms=3,color=color,label=f'tau={tau:g}')
            if group[0]['gain_ci_low'] is not None:
                gain_ax.fill_between(x,[r['gain_ci_low'] for r in group],[r['gain_ci_high'] for r in group],color=color,alpha=.10)
    error_ax.set_yscale('log')
    error_ax.set(xlabel='Trainable ratio P',ylabel=f'Mean {label} MSE')
    gain_ax.set(xlabel='Trainable ratio P',ylabel='Normalized gain G(P)')
    for percent, epsilon, name in THRESHOLDS:
        gain_ax.axhline(1-epsilon, color='#b6403a' if percent==90 else 'grey',
                       ls='--', lw=1 if percent==90 else .6, alpha=.7)
    gain_ax.axhline(1,color='grey',ls=':',lw=.8)
    for ax in (error_ax,gain_ax):
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, ncol=2)
    if not gain_ax.get_legend_handles_labels()[0]:
        gain_ax.text(.5,.5,'No positive endpoint improvement',ha='center',transform=gain_ax.transAxes)
    fig.suptitle(f"{config['target']} | width {config['hidden']} | {config['initialization']} | depth 2")
    save_figure(fig,folder,f'{label}_mse_and_gain_vs_P',config['plot_formats'])


def plot_time_trends(results, folder, config, label):
    taus = config['tau_list']
    ncols = min(3,len(taus)); nrows = math.ceil(len(taus)/ncols)
    fig,axes = plt.subplots(nrows,ncols,figsize=(4.8*ncols,3.6*nrows),squeeze=False)
    ks = config['trainable_list']
    selected = sorted({min(ks,key=lambda k:abs(k/config['hidden']-p)) for p in (0,.015625,.05,.1,.25,.5,1)})
    for ax,tau in zip(axes.flat,taus):
        for k in selected:
            group = sorted([r for r in results if r['tau']==tau and r['actual_k']==k],key=lambda r:r['repeat'])
            field,value_key = ('trajectory','loss') if label=='training' else ('test_trajectory','mse')
            steps = group[0][field]['step']
            values = np.array([r[field][value_key] for r in group])
            line, = ax.plot(steps,values.mean(axis=0),lw=1.4,label=f'P={k/config["hidden"]:.4g}')
            for repeat_curve in values:
                ax.plot(steps,repeat_curve,color=line.get_color(),lw=.4,alpha=.10)
        ax.set(xlabel='Optimization step',ylabel=f'{label.capitalize()} MSE',title=f'tau={tau:g}')
        ax.set_yscale('log'); ax.grid(alpha=.2); ax.legend(fontsize=7,ncol=2)
    for ax in list(axes.flat)[len(taus):]:
        ax.set_visible(False)
    fig.suptitle(f"{config['target']} | width {config['hidden']} | {config['initialization']} | depth 2")
    save_figure(fig,folder,f'{label}_trends',config['plot_formats'])


def analyze_scenario(results, root, config):
    configure(config)
    export_summaries(results, root, config)
    fig_dir = root/'figures'; fig_dir.mkdir(exist_ok=True)
    all_curves, all_phases = [], []
    for metric,label in [('best_loss','training'),('best_test_mse','test')]:
        curves,phases = metric_statistics(results,config,metric)
        old.write_tsv(root/f'{label}_mse_gain_summary.tsv',curves)
        old.write_tsv(root/f'{label}_phase_transition_summary.tsv',phases)
        thresholds, seed_thresholds = all_threshold_statistics(results, config, metric)
        old.write_tsv(root/f'{label}_phase_transition_80_85_90_95.tsv', thresholds)
        old.write_tsv(root/f'{label}_thresholds_per_seed_80_85_90_95.tsv', seed_thresholds)
        atomic_json(root/f'{label}_thresholds_80_85_90_95.json', dict(
            thresholds=thresholds, per_seed=seed_thresholds,
            definition='First measured P reaching 1-epsilon; interpolation is secondary.',
            interval='Pointwise 95% paired bootstrap; valid endpoint replicates only; fixed inputs.'))
        all_curves.extend(curves); all_phases.extend(phases)
        if config['save_curve_plots']:
            plot_metric(curves,fig_dir,config,label)
            plot_time_trends(results,fig_dir,config,label)
            plot_all_thresholds(thresholds,fig_dir,config,label)
    for metric, label in [('best_loss_rkhs', 'training_rkhs'), ('best_test_mse_rkhs', 'test_rkhs')]:
        curves, phases = metric_statistics(results, config, metric)
        thresholds, seed_thresholds = all_threshold_statistics(results, config, metric)
        old.write_tsv(root/f'{label}_mse_gain_summary.tsv', curves)
        old.write_tsv(root/f'{label}_phase_transition_80_85_90_95.tsv', thresholds)
        all_curves.extend(curves); all_phases.extend(phases)
        if config['save_curve_plots']:
            plot_metric(curves, fig_dir, config, label)
    atomic_json(root/'training_test_analysis.json',dict(curves=all_curves,phases=all_phases,
                 experiment_id='S3', xi2=config['xi2'], xi4=config.get('xi4'),
                 output_scale=config['output_scale'], mse_scale=config.get('mse_scale', config['xi2']),
                 uncertainty='paired initialization-seed bootstrap conditional on fixed train/test inputs',
                 gain='ratio of arithmetic mean MSE improvements; no clipping, smoothing, or monotonicity enforcement'))
    if config['save_curve_plots']:
        plot_theory_comparison(all_curves, all_phases, fig_dir, config)
    return all_curves, all_phases


def run_scenario(root, config, distribution, x, xt, xi, resume=False):
    config['experiment_id'] = 'S3'
    config['xi2'] = float(xi[2])
    config['xi4'] = float(xi[4])
    target_info = target_metadata(config['target'], xi)
    config['output_scale'] = target_info['output_scale']
    config['mse_scale'] = target_info['mse_scale']
    config['target_degrees'] = target_info['degrees']
    config['raw_target_RKHS_squared'] = target_info['RKHS_squared']
    config['reported_target_name'] = target_info['reported_formula']
    config['theory_contrast_multiplier'] = config.get('theory_contrast_multiplier', 4*math.sqrt(2))
    configure(config)
    root.mkdir(exist_ok=resume)
    config['_archive_root'] = str(root)
    if not resume:
        y = target_values(x, config['target'], xi)
        yt = target_values(xt, config['target'], xi)
        np.savez_compressed(root/'dataset_reference.npz', x=x, y=y,
                            y_rkhs=(config['output_scale']*y).astype(np.float32))
        np.savez_compressed(root/'dataset_test.npz', x=xt, y=yt,
                            y_rkhs=(config['output_scale']*yt).astype(np.float32))
        atomic_json(root/'config.json',config)
        (root/'initialization_pools').mkdir()
        (root/'best_models').mkdir()
        (root/'raw_task_results').mkdir()
        shutil.copyfile(Path(__file__), root/'run_source.py')
    pools = {}
    for rep in range(config['repeats']):
        path = root/'initialization_pools'/f'layers_01_repeat_{rep:03d}.npz'
        if path.exists():
            with np.load(path) as data:
                pools[rep] = {key:torch.from_numpy(data[key].copy()) for key in data.files}
        else:
            pools[rep] = create_pool(config,rep,distribution)
            np.savez_compressed(path,**{key:value.numpy() for key,value in pools[rep].items()})
    tasks = []
    transport_pools = {rep:{key:value.numpy() for key,value in pool.items()}
                       for rep,pool in pools.items()}
    for tau in config['tau_list']:
        for k in config['trainable_list']:
            if k==config['hidden'] and tau!=config['tau_list'][0]:
                continue
            for rep in range(config['repeats']):
                tasks.append((copy.deepcopy(config),tau,k,rep,transport_pools[rep],len(tasks),root.name))
    unique, pending = [], []
    for task in tasks:
        path = root/'raw_task_results'/f'task_{task[5]:05d}.json'
        if path.exists():
            with path.open() as f:
                row = json.load(f)
            if not (root/row['best_checkpoint_path']).exists():
                raise FileNotFoundError(f'Missing checkpoint for completed task: {path}')
            unique.append(row)
        else:
            pending.append(task)
    print(f"\n{root.name}: unique={len(tasks)}, completed={len(unique)}, pending={len(pending)}, "
          f"steps={config['epochs']}, workers={config['max_workers']}",flush=True)
    start = time.perf_counter()
    def collect(row):
        atomic_json(root/'raw_task_results'/f"task_{row['task_id']:05d}.json",row)
        unique.append(row)
        if len(unique)%4==0 or len(unique)==len(tasks):
            print(f'{root.name}: {len(unique)}/{len(tasks)} finished; elapsed={(time.perf_counter()-start)/60:.1f}min',flush=True)
    metadata = dict(experiment_id='S3', status='running', config=config,
                    target=target_metadata(config['target'],xi),
                    data_generation='Reference builder: numpy.default_rng(seed), Gaussian normalization, float32 inputs',
                    loss_semantics='Optimization and best-checkpoint selection use raw L2-unit target MSE; RKHS-unit MSE=mse_scale*raw MSE; reported f=output_scale*g',
                    theory_comparison='Qualitative comparison to normalized approximation upper bound; no fitted constants', 
                    free_distribution='continuous approximate spherical ridge-leverage; no labels' if config['initialization']=='leverage' else 'uniform spherical reference',
                    full_initial_network_identical_across_P_at_tau1=False,
                    P1_shared_across_tau=True, pools_independent=True,
                    trainable_parameters_unconstrained_after_initialization=True,
                    feature_reweighting=False, kernel_reference='unscaled rho=Unif(S^d) for all tau',
                    test_checkpoint_selection=False)
    atomic_json(root/'experiment_metadata.json',metadata)
    try:
        if config['max_workers']==1:
            for task in pending:
                collect(train_task(task))
        elif pending:
            with ProcessPoolExecutor(max_workers=config['max_workers'],mp_context=mp.get_context('spawn')) as executor:
                futures = [executor.submit(train_task,task) for task in pending]
                for future in as_completed(futures):
                    collect(future.result())
        results = expand_results(unique,config)
        analyze_scenario(results,root,config)
    except BaseException as exc:
        metadata.update(status='failed',error=repr(exc),completed_unique_tasks=len(unique))
        atomic_json(root/'experiment_metadata.json',metadata)
        raise
    metadata.update(status='completed',unique_tasks=len(unique),expanded_rows=len(results),
                    wall_time_sec=time.perf_counter()-start)
    atomic_json(root/'experiment_metadata.json',metadata)


def comparison_figures(root, options):
    # Widths remain separate panels; target/initializer comparisons use same samples.
    if not options['plots']:
        return
    for target in options['targets']:
        for init in options['initializations']:
            for label in ('training','test'):
                fig,axes = plt.subplots(2,len(options['widths']),figsize=(5.5*len(options['widths']),7.5),squeeze=False)
                for col,width in enumerate(options['widths']):
                    folder = root/f'{target}_{init}_width_{width:03d}'
                    with (folder/'training_test_analysis.json').open() as f:
                        analysis = json.load(f)
                    key = 'best_loss' if label=='training' else 'best_test_mse'
                    rows = [r for r in analysis['curves'] if r['metric']==key]
                    for index,tau in enumerate(options['tau_list']):
                        group = [r for r in rows if r['tau']==tau]
                        p = [r['P'] for r in group]
                        color = plt.get_cmap('viridis')(index/max(1,len(options['tau_list'])-1))
                        axes[0,col].plot(p,[r['mean_mse'] for r in group],'o-',ms=3,color=color,label=f'tau={tau:g}')
                        if group[0]['gain'] is not None:
                            axes[1,col].plot(p,[r['gain'] for r in group],'o-',ms=3,color=color)
                            if group[0]['gain_ci_low'] is not None:
                                axes[1,col].fill_between(p,[r['gain_ci_low'] for r in group],[r['gain_ci_high'] for r in group],color=color,alpha=.12)
                    axes[0,col].set_yscale('log')
                    axes[0,col].set(title=f'Width {width}',ylabel=f'Mean {label} MSE')
                    axes[0,col].legend(fontsize=7,ncol=2)
                    axes[1,col].set(xlabel='Trainable ratio P',ylabel='Normalized gain G(P)')
                    for percent, epsilon, name in THRESHOLDS:
                        axes[1,col].axhline(1-epsilon, color='#b6403a' if percent==90 else 'grey',
                                           ls='--', lw=1 if percent==90 else .6, alpha=.7)
                    for ax in axes[:,col]:
                        ax.grid(alpha=.2)
                fig.suptitle(f'{target} | {init} initialization | depth 2')
                save_figure(fig,root,f'{target}_{init}_{label}_width_comparison',options['plot_formats'])
                fig, threshold_axes = plt.subplots(2, 2, figsize=(11, 8.5))
                for col, width in enumerate(options['widths']):
                    folder = root/f'{target}_{init}_width_{width:03d}'
                    with (folder/f'{label}_thresholds_80_85_90_95.json').open() as f:
                        threshold_rows = json.load(f)['thresholds']
                    for ax, (percent, epsilon, name) in zip(threshold_axes.flat, THRESHOLDS):
                        draw_threshold_series(ax, [r for r in threshold_rows if r['gain_percent']==percent],
                                              label=f'Width {width}', color=f'C{col%10}')
                        ax.set(title=f'{percent}% gain: '+rf'$P_{{{epsilon:g}}}$', ylabel='Trainable proportion P')
                        if ax.get_legend_handles_labels()[0]:
                            ax.legend(fontsize=8)
                fig.suptitle(f'{target} | {init} | {label} thresholds | depth 2')
                fig.text(.5, .005, 'First measured P; pointwise 95% paired bootstrap intervals.',
                         ha='center', fontsize=8)
                save_figure(fig, root, f'{target}_{init}_{label}_threshold_width_comparison', options['plot_formats'])


def analyze_run(root, no_plots=False):
    root = Path(root).resolve()
    with (root/'run_options.json').open() as f:
        options = json.load(f)
    if no_plots:
        options['plots'] = False
    for target in options['targets']:
        for init in options['initializations']:
            for width in options['widths']:
                folder = root/f'{target}_{init}_width_{width:03d}'
                with (folder/'config.json').open() as f:
                    config = json.load(f)
                config['save_curve_plots'] = options['plots']
                unique = []
                for path in sorted((folder/'raw_task_results').glob('task_*.json')):
                    with path.open() as f:
                        unique.append(json.load(f))
                expected = ((len(config['trainable_list'])-1)*len(config['tau_list'])+1)*config['repeats']
                if len(unique)!=expected:
                    raise RuntimeError(f'Incomplete scenario {folder.name}: {len(unique)}/{expected}; use --resume.')
                analyze_scenario(expand_results(unique,config),folder,config)
    comparison_figures(root,options)
    print(f'Analysis completed: {root}',flush=True)


def verify_run(root):
    root = Path(root).resolve()
    with np.load(root/'reference_spectrum.npz') as spectrum:
        spectrum_xi = spectrum['xi'].copy()
    torch.set_num_threads(1)
    count = 0
    for folder in sorted(root.glob('*_width_*')):
        if not folder.is_dir():
            continue
        with (folder/'config.json').open() as f:
            config = json.load(f)
        old.CONFIG.clear(); old.CONFIG.update(config)
        with np.load(folder/'dataset_reference.npz') as data:
            x=torch.from_numpy(data['x'].copy()); y=torch.from_numpy(data['y'].copy())
        with np.load(folder/'dataset_test.npz') as data:
            xt=torch.from_numpy(data['x'].copy()); yt=torch.from_numpy(data['y'].copy())
        target_info = target_metadata(config['target'], spectrum_xi)
        mse_scale = config.get('mse_scale', config['xi2'])
        assert np.isclose(mse_scale, target_info['mse_scale'], rtol=1e-12, atol=0.)
        assert np.isclose(config['output_scale'], target_info['output_scale'], rtol=1e-12, atol=0.)
        assert config['target_name'] == target_info['formula']
        assert config['reported_target_name'] == target_info['reported_formula']
        assert np.array_equal(y.numpy(), target_values(x.numpy(), config['target'], None))
        assert np.array_equal(yt.numpy(), target_values(xt.numpy(), config['target'], None))
        lookup={}
        for path in sorted((folder/'raw_task_results').glob('task_*.json')):
            with path.open() as f:
                r=json.load(f)
            model,archive=old.load_best_model(folder/r['best_checkpoint_path'])
            assert archive['xi2'] == config['xi2']
            assert archive['reported_target_function'] == target_info['reported_formula']
            assert archive['output_scale'] == config['output_scale']
            assert np.isclose(r['best_loss_rkhs'], mse_scale*r['best_loss'], rtol=1e-12, atol=0.)
            assert np.isclose(r['best_test_mse_rkhs'], mse_scale*r['best_test_mse'], rtol=1e-12, atol=0.)
            assert r['network_depth']==2 and len(model.layers)==1
            assert r['checkpoint_selection']=='minimum training MSE only; test excluded'
            assert r['best_step'] <= config['epochs']
            assert r['best_loss'] <= min(r['trajectory']['loss']) + 1e-7*max(1e-12,r['best_loss'])
            assert r['test_trajectory']['step'][0]==0 and r['test_trajectory']['step'][-1]==config['epochs']
            with torch.no_grad():
                loss=float(torch.nn.functional.mse_loss(model(x),y).item())
                sse=0.
                for j in range(0,len(xt),config['test_batch_size']):
                    e=(model(xt[j:j+config['test_batch_size']])-yt[j:j+config['test_batch_size']]).double()
                    sse+=float((e*e).sum())
            # Float32 CPU/CUDA matmul backends can differ near a zero residual.
            # Compare RMS error with a small absolute prediction-level tolerance.
            assert abs(np.sqrt(loss)-np.sqrt(r['best_loss']))<=5e-7+2e-5*np.sqrt(r['best_loss'])
            assert abs(np.sqrt(sse/len(xt))-np.sqrt(r['best_test_mse']))<=5e-7+2e-5*np.sqrt(r['best_test_mse'])
            with np.load(folder/archive['initialization_pool_relative_path']) as data:
                pool={key:torch.from_numpy(data[key].copy()) for key in data.files}
            initial=old.HybridNet1D(input_dim=config['input_dim'],hidden=config['hidden'],
                                  trainable_k=r['actual_k'],layers=1,activation='relu')
            old.apply_shared_init_to_model(initial,pool,r['tau'])
            if model.fixed_k:
                frozen=model.layers[0].fixed_linear
                reference=initial.layers[0].fixed_linear
                assert torch.equal(frozen.weight,reference.weight)
                assert torch.equal(frozen.bias,reference.bias)
                assert all(not p.requires_grad for p in frozen.parameters())
            if model.trainable_k:
                assert all(p.requires_grad for p in model.layers[0].train_linear.parameters())
            lookup[r['actual_k'],r['repeat'],r['tau']]=r
            count+=1
        expected=((len(config['trainable_list'])-1)*len(config['tau_list'])+1)*config['repeats']
        assert len(lookup)==expected
        with (folder/'experiment_results.json').open() as f:
            expanded=json.load(f)
        for rep in range(config['repeats']):
            p1=[r for r in expanded if r['actual_k']==config['hidden'] and r['repeat']==rep]
            assert len(p1)==len(config['tau_list'])
            assert len({r['best_checkpoint_path'] for r in p1})==1
            assert len({r['best_test_mse'] for r in p1})==1
    if not count:
        raise RuntimeError('No completed scenario found.')
    with np.load(root/'reference_spectrum.npz') as data:
        table={key:data[key] for key in data.files}
    d = int(table['d'])
    direct=direct_kernel_eigenvalues(d)
    assert np.allclose(table['xi'][2:7],direct[2:7],rtol=1e-5,atol=1e-15)
    for width in sorted({int(json.loads((folder/'config.json').read_text())['hidden'])
                              for folder in root.glob('*_width_*') if folder.is_dir()}):
        distribution=leverage_distribution(table,width)
        assert float(distribution['tail_relative_upper'])<.01
        theta=sample_leverage(distribution,20000,d,991)
        assert np.allclose(np.linalg.norm(theta,axis=1),1.,atol=2e-7)
        integrate=getattr(np,'trapezoid',None) or np.trapz
        assert np.isclose(integrate(distribution['pdf'],distribution['b']),1.)
        # Probability integral transform checks continuous bias sampling.
        u=np.interp(theta[:,-1],distribution['b'],distribution['cdf'])
        assert abs(float(u.mean())-.5)<.01
        assert abs(float((u<.5).mean())-.5)<.01
    print(f'PASS: {count} unique checkpoints; selection, frozen parameters, P1 pairing, spectrum, continuous sampling.')



def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--widths',type=int,nargs='+',default=copy.deepcopy(CONFIG['widths']))
    p.add_argument('--depths',type=int,nargs='+',default=copy.deepcopy(CONFIG['depths']),help='This added runner supports depth 2 only; use unchanged legacy script for deeper runs.')
    p.add_argument('--targets',choices=['mixed_2_4','quadratic_full5','quadratic'],nargs='+',default=copy.deepcopy(CONFIG['targets']))
    p.add_argument('--initializations',choices=['leverage','uniform'],nargs='+',default=copy.deepcopy(CONFIG['initializations']))
    p.add_argument('--epochs',type=int,default=copy.deepcopy(CONFIG['epochs']))
    p.add_argument('--repeats',type=int,default=copy.deepcopy(CONFIG['repeats']))
    p.add_argument('--tau-list',type=float,nargs='+',default=copy.deepcopy(CONFIG['tau_list']))
    p.add_argument('--k-list',type=int,nargs='+',help='Custom grid, requires a single width and both endpoints.')
    p.add_argument('--input-dim',type=int,default=copy.deepcopy(CONFIG['input_dim']))
    p.add_argument('--n-data',type=int,default=copy.deepcopy(CONFIG['n_data']))
    p.add_argument('--n-test',type=int,default=copy.deepcopy(CONFIG['n_test']))
    p.add_argument('--test-every',type=int,default=copy.deepcopy(CONFIG['test_every']))
    p.add_argument('--test-batch-size',type=int,default=copy.deepcopy(CONFIG['test_batch_size']))
    p.add_argument('--log-every',type=int,default=copy.deepcopy(CONFIG['log_every']))
    p.add_argument('--workers',type=int,default=copy.deepcopy(CONFIG['max_workers']))
    p.add_argument('--device',choices=['cuda','cpu'],default=copy.deepcopy(CONFIG['device']))
    p.add_argument('--gpu-index',type=int,default=copy.deepcopy(CONFIG['gpu_index']))
    p.add_argument('--dataset-seed',type=int,default=copy.deepcopy(CONFIG['dataset_seed']))
    p.add_argument('--test-seed',type=int,default=copy.deepcopy(CONFIG['test_seed']))
    p.add_argument('--bootstrap-samples',type=int,default=copy.deepcopy(CONFIG['bootstrap_samples']))
    p.add_argument('--lambda0',type=float,default=CONFIG['lambda0'],help='Optional fixed positive lambda, used by all specified widths.')
    p.add_argument('--leverage-uniform-floor',type=float,default=copy.deepcopy(CONFIG['leverage_uniform_floor']),
                   help='Small reference mixture in the approximate leverage density; default 0.001.')
    p.add_argument('--spectral-degree',type=int,default=copy.deepcopy(CONFIG['spectral_degree']))
    p.add_argument('--bias-grid-size',type=int,default=copy.deepcopy(CONFIG['bias_grid_size']))
    p.add_argument('--quadrature',type=int,default=copy.deepcopy(CONFIG['quadrature']))
    p.add_argument('--plot-formats',choices=['pdf','png'],nargs='+',default=copy.deepcopy(CONFIG['plot_formats']))
    p.add_argument('--no-plots',action='store_true',default=not CONFIG['save_curve_plots'])
    p.add_argument('--pilot',action='store_true',help='Use the S3 first-round budget: 4 repeats and tau=1,2,5,10; 12000 steps retained.')
    p.add_argument('--smoke-test',action='store_true',help='Tiny end-to-end CPU check; scientifically uninformative.')
    p.add_argument('--output-dir')
    p.add_argument('--resume',metavar='RUN_DIR',help='Resume only missing tasks using saved immutable experiment settings.')
    p.add_argument('--analyze-only',metavar='RUN_DIR')
    p.add_argument('--verify-run',metavar='RUN_DIR',help='Verify checkpoint selection/restoration and frozen/free parameters on CPU.')
    a = p.parse_args()
    if a.analyze_only or a.verify_run:
        return a
    if a.pilot:
        a.repeats, a.tau_list = 4,[1.,2.,5.,10.]
    if a.smoke_test:
        a.device='cpu'; a.workers=1; a.repeats=2; a.epochs=3
        a.n_data=128; a.n_test=256; a.log_every=1; a.test_every=1
        a.tau_list=[1.,5.]; a.bootstrap_samples=20
        a.bias_grid_size=513; a.spectral_degree=16; a.quadrature=80
    if a.depths!=[2]:
        p.error('New runner is two layers (one hidden layer plus output); --depths must be 2.')
    if len(set(a.widths))!=len(a.widths) or any(w<2 for w in a.widths):
        p.error('widths must be unique integers >=2.')
    if a.k_list is not None and len(a.widths)!=1:
        p.error('--k-list requires exactly one width; default grids are width-specific.')
    for name in ('epochs','repeats','n_data','n_test','test_every','test_batch_size','log_every','workers','bootstrap_samples'):
        if getattr(a,name)<=0:
            p.error(f'{name} must be positive.')
    if any(t in ('mixed_2_4', 'quadratic_full5') for t in a.targets) and a.input_dim != 5:
        p.error('S3 mixed_2_4 and S2 quadratic_full5 require input_dim=5.')
    if a.input_dim<3 or a.n_data<64:
        p.error('Require input_dim>=3 and n_data>=64.')
    if a.dataset_seed==a.test_seed or min(a.dataset_seed,a.test_seed)<0:
        p.error('Use distinct nonnegative training and test dataset seeds.')
    if not a.tau_list or len(set(a.tau_list))!=len(a.tau_list) or any(t<1 or not math.isfinite(t) for t in a.tau_list):
        p.error('tau values must be unique, finite and >=1.')
    if a.lambda0 is not None and (a.lambda0<=0 or not math.isfinite(a.lambda0)):
        p.error('lambda0 must be positive and finite.')
    if not 0 <= a.leverage_uniform_floor < 1:
        p.error('leverage-uniform-floor must be in [0,1).')
    a.tau_list=sorted(a.tau_list)
    for w in a.widths:
        ks = a.k_list if a.k_list is not None else [0,1,w//2,w] if a.smoke_test else CONFIG['trainable_lists'].get(w)
        if ks is None:
            p.error('For widths other than 64 and 256 supply --k-list with one width.')
        if len(set(ks))!=len(ks) or any(not isinstance(k,int) or k<0 or k>w for k in ks) or 0 not in ks or w not in ks:
            p.error('k grid must contain unique integers in [0,width], including endpoints.')
    return a


def main():
    if '--legacy' in sys.argv[1:]:
        sys.argv.remove('--legacy')
        return old.main()
    a = parse_args()
    if a.verify_run:
        return verify_run(a.verify_run)
    if a.analyze_only:
        return analyze_run(a.analyze_only,a.no_plots)
    if a.resume:
        root = Path(a.resume).resolve()
        with (root/'run_options.json').open() as f:
            options=json.load(f)
        if options.get('status')=='completed':
            return analyze_run(root,a.no_plots)
        with (root/'source_sha256.json').open() as f:
            saved_hashes = json.load(f)
        for source, expected in saved_hashes.items():
            if source != 'run_source.py':
                raise RuntimeError('Resume of an incomplete multi-file run requires the original package; complete runs can use --analyze-only.')
            actual = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f'Resume source differs: {source}. Use the exact scripts archived in the run.')
        # Resume settings come from disk. CLI experiment overrides do not apply.
        print('Resume: using saved settings; CLI experiment overrides ignored.',flush=True)
        with np.load(root/'input_samples.npz') as f:
            x,xt=f['x'],f['xt']
        with np.load(root/'reference_spectrum.npz') as f:
            table={key:f[key] for key in f.files}
    else:
        if a.device=='cuda' and (not torch.cuda.is_available() or not 0<=a.gpu_index<torch.cuda.device_count()):
            raise RuntimeError('Requested CUDA GPU not visible. Use --smoke-test for a CPU check.')
        root=Path(a.output_dir or ('S3_spherical_relu_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
        root.mkdir(parents=True,exist_ok=False)
        options=vars(a).copy(); options['plots']=not a.no_plots; options['status']='running'; options['experiment_id']='S3'
        # Snapshot front configuration so a saved run retains its actual grids and optimizer settings.
        options['trainable_lists']={str(w):list(ks) for w,ks in CONFIG['trainable_lists'].items()}
        options['training_defaults']={key:copy.deepcopy(CONFIG[key]) for key in (
            'base_seed','first_layer_seed_offset','init_gain','first_layer_radius',
            'lr','min_lr','lr_factor','lr_patience','lr_threshold','gradient_clip_norm',
            'print_every','bootstrap_seed','deterministic','precision','theory_contrast_multiplier')}
        planned = 0
        for width in options['widths']:
            grid = (options['k_list'] if options['k_list'] is not None else
                    [0, 1, width//2, width] if options['smoke_test'] else
                    options['trainable_lists'][str(width)])
            planned += ((len(grid)-1)*len(options['tau_list'])+1)*options['repeats']
            print(f'Width {width}: {len(grid)} k values; P=k/{width}; '
                  f'P=1 endpoint k={width}', flush=True)
        planned *= len(options['targets'])*len(options['initializations'])
        print(f"Total unique training tasks={planned}; train samples={options['n_data']}; "
              f"test samples={options['n_test']}; Adam steps={options['epochs']}", flush=True)
        atomic_json(root/'run_options.json',options)
        x,_=old.build_spherical_dataset(n=a.n_data,input_dim=a.input_dim,seed=a.dataset_seed)
        xt,_=old.build_spherical_dataset(n=a.n_test,input_dim=a.input_dim,seed=a.test_seed)
        np.savez_compressed(root/'input_samples.npz',x=x,xt=xt)
        print('Computing target-free spherical spectrum and continuous leverage bias distributions...',flush=True)
        table=spectral_table(a.input_dim,a.spectral_degree,a.bias_grid_size,a.quadrature)
        # Targets are fixed before training and never adjusted from outcomes.
        doubled=spectral_table(a.input_dim,a.spectral_degree,2*a.bias_grid_size-1,2*a.quadrature)
        relative=np.abs(table['xi'][2:7]-doubled['xi'][2:7])/doubled['xi'][2:7]
        independent=direct_kernel_eigenvalues(a.input_dim)
        crosscheck=np.abs(table['xi'][2:7]-independent[2:7])/independent[2:7]
        if np.max(relative)>1e-3:
            raise ArithmeticError('Target eigenvalue quadrature convergence failed; increase quadrature/grid.')
        if np.max(crosscheck)>1e-3:
            raise ArithmeticError('Funk-Hecke and direct reference-kernel eigenvalues disagree.')
        np.savez_compressed(root/'reference_spectrum.npz',**table)
        atomic_json(root/'spectrum_checks.json',dict(
            kernel_trace=float(table['trace']),exact_kernel_trace=1/(a.input_dim+1),
            target_xi_relative_change_under_double_resolution=relative.tolist(),
            independent_kernel_xi_degrees_0_to_6=independent.tolist(),
            target_xi_relative_difference_against_independent_kernel=crosscheck.tolist(),
            xi_degrees_0_to_max=table['xi'].tolist(),
            formula='xi_l=E_b a_l(b)^2; no gain or radius rescaling'))
        provenance={'run_source.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        shutil.copyfile(Path(__file__), root/'run_source.py')
        atomic_json(root/'source_sha256.json',provenance)
    for target in options['targets']:
        for init in options['initializations']:
            for width in options['widths']:
                folder=root/f'{target}_{init}_width_{width:03d}'
                distribution=leverage_distribution(table,width,options['lambda0'],options['leverage_uniform_floor'])
                if float(distribution['tail_relative_upper'])>.01:
                    raise ArithmeticError('Leverage tail contribution exceeds 1%; increase spectral_degree before training.')
                print(f"S3 d={options['input_dim']}, width={width}: xi2={float(table['xi'][2]):.12g}, xi4={float(table['xi'][4]):.12g}, "
                      f"lambda0={float(distribution['lambda0']):.12g}, "
                      f"leverage tail upper fraction={float(distribution['tail_relative_upper']):.3g}", flush=True)
                np.savez_compressed(root/f'leverage_width_{width:03d}.npz',**distribution)
                if a.resume and (folder/'config.json').exists():
                    with (folder/'config.json').open() as f:
                        config=json.load(f)
                    is_resume=True
                else:
                    ks=options['k_list'] if options['k_list'] is not None else [0,1,width//2,width] if options['smoke_test'] else options['trainable_lists'][str(width)]
                    config=copy.deepcopy(old.CONFIG)
                    config.update(options.get('training_defaults', {}))
                    config.update(input_dim=options['input_dim'],hidden=width,layer_list=[1],
                        tau_list=options['tau_list'],trainable_list=sorted(ks),repeats=options['repeats'],
                        n_data=options['n_data'],batch_size=options['n_data'],n_test=options['n_test'],
                        dataset_seed=options['dataset_seed'],test_seed=options['test_seed'],
                        epochs=options['epochs'],max_workers=options['workers'],device=options['device'],
                        gpu_index=options['gpu_index'],log_every=options['log_every'],
                        test_every=options['test_every'],test_batch_size=options['test_batch_size'],
                        bootstrap_samples=options['bootstrap_samples'],save_curve_plots=options['plots'],
                        plot_formats=options['plot_formats'],target=target,initialization=init,
                        target_name=target_metadata(target,table['xi'])['formula'],
                        lambda0=float(distribution['lambda0']),code_version='S3_degree2_4_leverage_rkhs_report_v1')
                    is_resume=False
                run_scenario(folder,config,distribution,x,xt,table['xi'],is_resume)
    comparison_figures(root,options)
    options['status']='completed'
    atomic_json(root/'run_options.json',options)
    print(f'\nCompleted: {root}',flush=True)
    if options['smoke_test']:
        verify_run(root)
    return root



def trapezoid(values, coordinates, axis=-1):
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    return integrate(values, coordinates, axis=axis)


class ScaledS3Model(torch.nn.Module):
    """Forward model for the RKHS-unit target, with g stored separately."""
    def __init__(self, model, scale):
        super().__init__()
        self.g = model
        self.output_scale = float(scale)
    def forward(self, x):
        return self.output_scale*self.g(x)


def load_s3_model(checkpoint_path, device='cpu'):
    """Restore f=archive[output_scale]*g; load_best_model instead returns training model g."""
    g, archive = old.load_best_model(checkpoint_path, device)
    model = ScaledS3Model(g, archive['output_scale']).to(device)
    model.eval()
    return model, archive


# Compatibility aliases preserve imports used with S1 archives.
ScaledS1Model = ScaledS3Model
ScaledS2Model = ScaledS3Model
load_s1_model = load_s3_model
load_s2_model = load_s3_model


def theory_gain(p, tau, config):
    d = config['input_dim']
    alpha = (d+2)/(d-1)
    contrast = config['theory_contrast_multiplier']*(d+1)/d*tau
    return (1-(1+(contrast-1)*np.asarray(p))**(-alpha))/(1-contrast**(-alpha))


def theory_threshold(tau, epsilon, config):
    d = config['input_dim']
    alpha = (d+2)/(d-1)
    contrast = config['theory_contrast_multiplier']*(d+1)/d*np.asarray(tau)
    return ((epsilon+(1-epsilon)*contrast**(-alpha))**(-1/alpha)-1)/(contrast-1)


def plot_theory_comparison(curves, phases, folder, config):
    """Keep bound gains labelled separately from observed training/test gains."""
    for metric, label in [('best_loss', 'training'), ('best_test_mse', 'test')]:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
        for index, tau in enumerate(config['tau_list']):
            rows = sorted([r for r in curves if r['metric']==metric and r['tau']==tau],
                          key=lambda r:r['P'])
            p = np.asarray([r['P'] for r in rows])
            color = f'C{index%10}'
            if rows[0]['gain'] is not None:
                axes[1].plot(p,[r['gain'] for r in rows],'o-',ms=3,color=color,label=f'tau={tau:g}')
                axes[1].fill_between(p,[r['gain_ci_low'] for r in rows],
                                     [r['gain_ci_high'] for r in rows],color=color,alpha=.15)
            dense = np.linspace(0,1,501)
            axes[1].plot(dense,theory_gain(dense,tau,config),'--',color=color,lw=1.2)
        rows = sorted([r for r in phases if r['metric']==metric],key=lambda r:r['tau'])
        tau = np.asarray(config['tau_list'], dtype=float)
        numeric = lambda key: np.asarray([r[key] if r[key] is not None else np.nan for r in rows])
        axes[0].plot(tau,numeric('P90_grid'),'o-',label='Observed grid threshold',color='C0')
        axes[0].fill_between(tau,numeric('P90_ci_low'),numeric('P90_ci_high'),color='C0',alpha=.15)
        dense = np.geomspace(tau.min(),tau.max(),401) if len(tau)>1 else tau
        axes[0].plot(dense,theory_threshold(dense,.1,config),'--',color='C1',label='Bound threshold')
        axes[0].axhline(1/config['hidden'],color='grey',ls=':',lw=.8)
        axes[0].set(xscale='log',xlabel='Initialization scale tau',ylabel=r'$P_{0.1}$')
        axes[0].set_xticks(tau,labels=[f'{t:g}' for t in tau])
        axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axes[1].set(xlabel='Trainable proportion P',ylabel='Normalized gain G(P)')
        axes[1].axhline(.9,color='grey',ls=':',lw=.8)
        for ax in axes:
            ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        fig.suptitle(f"S3 | d={config['input_dim']} | width {config['hidden']} | {label}")
        fig.text(.5,.005,'Solid: observed; dashed: approximation-bound gain. Pointwise paired bootstrap; no fitted constants.',
                 ha='center',fontsize=8)
        save_figure(fig,folder,f'{label}_theory_comparison',config['plot_formats'])

if __name__=='__main__':
    mp.set_start_method('spawn',force=True)
    main()


