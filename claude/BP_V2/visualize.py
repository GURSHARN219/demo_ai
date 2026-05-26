"""
visualize.py -- Training graphs and analysis dashboard for LoopedReasoningLLM.
===============================================================================
Generates publication-quality matplotlib plots from training logs:

  1. Loss curves        (train + val, with smoothing)
  2. Perplexity curve   (exp of loss)
  3. Learning rate schedule
  4. Throughput          (tokens/sec over time)
  5. Reasoning loop iterations (avg per step)
  6. Gradient norms      (total + per-layer-group)
  7. GPU memory usage    (if CUDA)
  8. Combined dashboard  (all plots in one figure)

Usage
-----
  # Auto-generate from CSV log after training:
  python visualize.py --log checkpoints/logs/training_log.csv

  # Live plotting during training (called by train.py):
  from visualize import TrainingPlotter
  plotter = TrainingPlotter(log_dir)
  plotter.update(step, train_loss, val_loss, lr, ...)
  plotter.save_all()   # at end of training
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — works on headless servers
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Style constants
# ──────────────────────────────────────────────────────────────────────────────

# Dark-mode inspired colour palette
COLORS = {
    "train_loss":   "#4FC3F7",  # light blue
    "val_loss":     "#FF8A65",  # soft orange
    "smoothed":     "#1565C0",  # deep blue
    "lr":           "#AB47BC",  # purple
    "throughput":   "#66BB6A",  # green
    "loops":        "#FFA726",  # amber
    "grad_norm":    "#EF5350",  # red
    "memory":       "#26C6DA",  # cyan
    "perplexity":   "#EC407A",  # pink
    "background":   "#1E1E2E",  # dark bg
    "panel":        "#2A2A3C",  # panel bg
    "grid":         "#3A3A4C",  # grid lines
    "text":         "#E0E0E0",  # text
    "text_dim":     "#9E9E9E",  # dim text
}

STYLE_PARAMS = {
    "figure.facecolor":   COLORS["background"],
    "axes.facecolor":     COLORS["panel"],
    "axes.edgecolor":     COLORS["grid"],
    "axes.labelcolor":    COLORS["text"],
    "text.color":         COLORS["text"],
    "xtick.color":        COLORS["text_dim"],
    "ytick.color":        COLORS["text_dim"],
    "grid.color":         COLORS["grid"],
    "grid.alpha":         0.3,
    "grid.linestyle":     "--",
    "legend.facecolor":   COLORS["panel"],
    "legend.edgecolor":   COLORS["grid"],
    "font.family":        "sans-serif",
    "font.size":          10,
}


def _apply_style():
    """Apply the dark training-dashboard style."""
    plt.rcParams.update(STYLE_PARAMS)


# ──────────────────────────────────────────────────────────────────────────────
# Smoothing
# ──────────────────────────────────────────────────────────────────────────────

def _ema_smooth(values: List[float], alpha: float = 0.9) -> List[float]:
    """Exponential moving average for smoothing noisy curves."""
    if not values:
        return []
    smoothed = [values[0]]
    for v in values[1:]:
        smoothed.append(alpha * smoothed[-1] + (1 - alpha) * v)
    return smoothed


# ──────────────────────────────────────────────────────────────────────────────
# TrainingPlotter — accumulates metrics and renders plots
# ──────────────────────────────────────────────────────────────────────────────

class TrainingPlotter:
    """
    Collects training metrics step-by-step and generates plots.

    Usage in train.py:
        plotter = TrainingPlotter(log_dir)
        # during training:
        plotter.update(step=..., train_loss=..., lr=..., ...)
        # periodically:
        plotter.save_live_snapshot()
        # end of training:
        plotter.save_all()
    """

    def __init__(self, log_dir: Path, plot_every: int = 50):
        self.log_dir    = Path(log_dir)
        self.plot_dir   = self.log_dir / "plots"
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.plot_every = plot_every

        # Metric storage
        self.steps:           List[int]   = []
        self.train_losses:    List[float] = []
        self.val_steps:       List[int]   = []
        self.val_losses:      List[float] = []
        self.lrs:             List[float] = []
        self.throughputs:     List[float] = []
        self.loop_iters:      List[float] = []
        self.grad_norms:      List[float] = []
        self.memory_mb:       List[float] = []

        # Per-layer-group gradient norms
        self.grad_norms_by_group: Dict[str, List[float]] = defaultdict(list)
        self.grad_norm_steps:     List[int] = []

        _apply_style()

    def update(
        self,
        step:          int,
        train_loss:    Optional[float] = None,
        val_loss:      Optional[float] = None,
        lr:            Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        avg_loop_iters: Optional[float] = None,
        grad_norm:     Optional[float] = None,
        memory_used_mb: Optional[float] = None,
        grad_norms_by_group: Optional[Dict[str, float]] = None,
    ):
        """Record one step's metrics."""
        if train_loss is not None:
            self.steps.append(step)
            self.train_losses.append(train_loss)
        if val_loss is not None:
            self.val_steps.append(step)
            self.val_losses.append(val_loss)
        if lr is not None:
            self.lrs.append(lr)
        if tokens_per_sec is not None:
            self.throughputs.append(tokens_per_sec)
        if avg_loop_iters is not None:
            self.loop_iters.append(avg_loop_iters)
        if grad_norm is not None:
            self.grad_norms.append(grad_norm)
        if memory_used_mb is not None:
            self.memory_mb.append(memory_used_mb)
        if grad_norms_by_group is not None:
            self.grad_norm_steps.append(step)
            for group, norm in grad_norms_by_group.items():
                self.grad_norms_by_group[group].append(norm)

    def save_live_snapshot(self):
        """Quick 2-panel snapshot for mid-training monitoring."""
        if len(self.steps) < 2:
            return
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4))
            self._plot_loss(axes[0])
            self._plot_lr(axes[1])
            fig.tight_layout(pad=1.5)
            fig.savefig(self.plot_dir / "live_snapshot.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:
            logger.warning("Failed to save live snapshot: %s", e)

    def save_all(self):
        """Generate and save all individual plots + combined dashboard."""
        if len(self.steps) < 2:
            logger.warning("Not enough data points to generate plots")
            return

        try:
            self._save_individual_plots()
            self._save_dashboard()
            logger.info("Training plots saved to %s", self.plot_dir)
        except Exception as e:
            logger.error("Failed to generate plots: %s", e)

    # ── Individual plot savers ────────────────────────────────────────────

    def _save_individual_plots(self):
        """Save each metric as a separate high-res PNG."""
        plots = [
            ("loss_curve",      self._plot_loss),
            ("perplexity",      self._plot_perplexity),
            ("learning_rate",   self._plot_lr),
            ("throughput",      self._plot_throughput),
            ("loop_iterations", self._plot_loops),
            ("gradient_norms",  self._plot_grad_norms),
            ("memory_usage",    self._plot_memory),
        ]
        for name, plot_fn in plots:
            fig, ax = plt.subplots(figsize=(10, 5))
            plot_fn(ax)
            fig.tight_layout(pad=1.5)
            fig.savefig(
                self.plot_dir / f"{name}.png", dpi=150, bbox_inches="tight",
            )
            plt.close(fig)

    # ── Combined dashboard ────────────────────────────────────────────────

    def _save_dashboard(self):
        """All plots in one large figure with a title banner."""
        _apply_style()

        # Decide grid based on available data
        has_memory = len(self.memory_mb) > 0
        has_grads  = len(self.grad_norms) > 0
        n_panels   = 5 + int(has_grads) + int(has_memory)
        n_cols     = 3
        n_rows     = (n_panels + n_cols - 1) // n_cols

        fig = plt.figure(figsize=(18, 5 * n_rows + 1.2))

        # Title banner
        fig.text(
            0.5, 0.98,
            "LoopedReasoningLLM  --  Training Dashboard",
            ha="center", va="top",
            fontsize=18, fontweight="bold", color=COLORS["text"],
        )
        fig.text(
            0.5, 0.96,
            f"Steps: {self.steps[-1]:,}  |  "
            f"Final train loss: {self.train_losses[-1]:.4f}"
            + (f"  |  Best val loss: {min(self.val_losses):.4f}" if self.val_losses else ""),
            ha="center", va="top",
            fontsize=11, color=COLORS["text_dim"],
        )

        gs = GridSpec(n_rows, n_cols, figure=fig, top=0.93, bottom=0.06,
                      left=0.06, right=0.97, hspace=0.38, wspace=0.28)

        panel_idx = 0

        def next_ax():
            nonlocal panel_idx
            r, c = divmod(panel_idx, n_cols)
            ax = fig.add_subplot(gs[r, c])
            panel_idx += 1
            return ax

        self._plot_loss(next_ax())
        self._plot_perplexity(next_ax())
        self._plot_lr(next_ax())
        self._plot_throughput(next_ax())
        if has_grads:
            self._plot_grad_norms(next_ax())
        self._plot_loops(next_ax())
        if has_memory:
            self._plot_memory(next_ax())

        fig.savefig(
            self.plot_dir / "training_dashboard.png",
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)
        logger.info("Dashboard saved -> %s", self.plot_dir / "training_dashboard.png")

    # ── Plot renderers ────────────────────────────────────────────────────

    def _plot_loss(self, ax):
        """Train + val loss with EMA smoothing."""
        ax.plot(
            self.steps, self.train_losses,
            alpha=0.25, linewidth=0.8, color=COLORS["train_loss"], label="_raw",
        )
        smoothed = _ema_smooth(self.train_losses, alpha=0.95)
        ax.plot(
            self.steps, smoothed,
            linewidth=2, color=COLORS["smoothed"], label="Train (smoothed)",
        )
        if self.val_losses:
            ax.plot(
                self.val_steps, self.val_losses,
                "o-", markersize=4, linewidth=1.5,
                color=COLORS["val_loss"], label="Validation",
            )
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.set_title("Loss Curve", fontweight="bold")
        ax.legend(framealpha=0.7)
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_perplexity(self, ax):
        """Perplexity = exp(loss). Clamped to prevent visual explosion."""
        import math
        perp = [min(math.exp(l), 1e6) for l in self.train_losses]
        smoothed = _ema_smooth(perp, alpha=0.95)
        ax.plot(
            self.steps, perp,
            alpha=0.2, linewidth=0.8, color=COLORS["perplexity"], label="_raw",
        )
        ax.plot(
            self.steps, smoothed,
            linewidth=2, color=COLORS["perplexity"], label="Perplexity (smoothed)",
        )
        if self.val_losses:
            val_perp = [min(math.exp(l), 1e6) for l in self.val_losses]
            ax.plot(
                self.val_steps, val_perp,
                "o-", markersize=4, linewidth=1.5,
                color=COLORS["val_loss"], label="Val perplexity",
            )
        ax.set_xlabel("Step")
        ax.set_ylabel("Perplexity")
        ax.set_title("Perplexity", fontweight="bold")
        ax.set_yscale("log")
        ax.legend(framealpha=0.7)
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_lr(self, ax):
        """Learning rate schedule."""
        if not self.lrs:
            ax.text(0.5, 0.5, "No LR data", transform=ax.transAxes,
                    ha="center", va="center", color=COLORS["text_dim"])
            ax.set_title("Learning Rate", fontweight="bold")
            return
        ax.plot(
            self.steps[:len(self.lrs)], self.lrs,
            linewidth=2, color=COLORS["lr"],
        )
        ax.set_xlabel("Step")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate Schedule", fontweight="bold")
        ax.ticklabel_format(axis="y", style="scientific", scilimits=(-3, -3))
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_throughput(self, ax):
        """Tokens/sec throughput."""
        if not self.throughputs:
            ax.text(0.5, 0.5, "No throughput data", transform=ax.transAxes,
                    ha="center", va="center", color=COLORS["text_dim"])
            ax.set_title("Throughput", fontweight="bold")
            return
        steps = self.steps[:len(self.throughputs)]
        ax.plot(
            steps, self.throughputs,
            alpha=0.3, linewidth=0.8, color=COLORS["throughput"],
        )
        smoothed = _ema_smooth(self.throughputs, alpha=0.9)
        ax.plot(
            steps, smoothed,
            linewidth=2, color=COLORS["throughput"], label="Tokens/sec",
        )
        ax.fill_between(steps, 0, smoothed, alpha=0.1, color=COLORS["throughput"])
        ax.set_xlabel("Step")
        ax.set_ylabel("Tokens / sec")
        ax.set_title("Training Throughput", fontweight="bold")
        ax.legend(framealpha=0.7)
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_loops(self, ax):
        """Average reasoning loop iterations per step."""
        if not self.loop_iters:
            ax.text(0.5, 0.5, "No loop data", transform=ax.transAxes,
                    ha="center", va="center", color=COLORS["text_dim"])
            ax.set_title("Reasoning Loop Iterations", fontweight="bold")
            return
        steps = self.steps[:len(self.loop_iters)]
        ax.plot(
            steps, self.loop_iters,
            alpha=0.3, linewidth=0.8, color=COLORS["loops"],
        )
        smoothed = _ema_smooth(self.loop_iters, alpha=0.9)
        ax.plot(
            steps, smoothed,
            linewidth=2, color=COLORS["loops"], label="Avg loops",
        )
        ax.axhline(y=1, color=COLORS["text_dim"], linestyle=":", alpha=0.5,
                   label="Min (1 pass)")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loop Iterations")
        ax.set_title("Reasoning Loop Iterations", fontweight="bold")
        ax.legend(framealpha=0.7)
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_grad_norms(self, ax):
        """Gradient norms — total + per-group if available."""
        if not self.grad_norms:
            ax.text(0.5, 0.5, "No gradient data", transform=ax.transAxes,
                    ha="center", va="center", color=COLORS["text_dim"])
            ax.set_title("Gradient Norms", fontweight="bold")
            return

        steps = self.steps[:len(self.grad_norms)]
        ax.plot(
            steps, self.grad_norms,
            alpha=0.3, linewidth=0.8, color=COLORS["grad_norm"],
        )
        smoothed = _ema_smooth(self.grad_norms, alpha=0.9)
        ax.plot(
            steps, smoothed,
            linewidth=2, color=COLORS["grad_norm"], label="Total grad norm",
        )

        # Per-group norms
        group_colors = ["#42A5F5", "#66BB6A", "#FFA726", "#AB47BC", "#26C6DA"]
        for idx, (group, norms) in enumerate(self.grad_norms_by_group.items()):
            g_steps = self.grad_norm_steps[:len(norms)]
            c = group_colors[idx % len(group_colors)]
            g_smooth = _ema_smooth(norms, alpha=0.9)
            ax.plot(
                g_steps, g_smooth,
                linewidth=1.2, color=c, alpha=0.7, label=group,
            )

        ax.set_xlabel("Step")
        ax.set_ylabel("Gradient L2 Norm")
        ax.set_title("Gradient Norms", fontweight="bold")
        ax.legend(framealpha=0.7, fontsize=8)
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    def _plot_memory(self, ax):
        """GPU memory usage in MB."""
        if not self.memory_mb:
            ax.text(0.5, 0.5, "No memory data (CPU mode?)", transform=ax.transAxes,
                    ha="center", va="center", color=COLORS["text_dim"])
            ax.set_title("GPU Memory Usage", fontweight="bold")
            return
        steps = self.steps[:len(self.memory_mb)]
        ax.plot(
            steps, self.memory_mb,
            linewidth=2, color=COLORS["memory"],
        )
        ax.fill_between(steps, 0, self.memory_mb, alpha=0.15, color=COLORS["memory"])
        ax.set_xlabel("Step")
        ax.set_ylabel("Memory (MB)")
        ax.set_title("GPU Memory Usage", fontweight="bold")
        ax.grid(True)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))


# ──────────────────────────────────────────────────────────────────────────────
# Build plotter from existing CSV log (post-hoc)
# ──────────────────────────────────────────────────────────────────────────────

def plot_from_csv(csv_path: Path, output_dir: Optional[Path] = None):
    """
    Read a training_log.csv and generate all plots.
    Useful for re-plotting after training or from another machine.
    """
    if output_dir is None:
        output_dir = csv_path.parent / "plots"

    plotter = TrainingPlotter(csv_path.parent)
    plotter.plot_dir = output_dir
    plotter.plot_dir.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = int(row.get("step", 0))

            train_loss = None
            if row.get("train_loss"):
                try:
                    train_loss = float(row["train_loss"])
                except ValueError:
                    pass

            val_loss = None
            if row.get("val_loss"):
                try:
                    val_loss = float(row["val_loss"])
                except ValueError:
                    pass

            lr = None
            if row.get("lr"):
                try:
                    lr = float(row["lr"])
                except ValueError:
                    pass

            tps = None
            if row.get("tokens_per_sec"):
                try:
                    tps = float(row["tokens_per_sec"])
                except ValueError:
                    pass

            loops = None
            if row.get("avg_loop_iters"):
                try:
                    loops = float(row["avg_loop_iters"])
                except ValueError:
                    pass

            grad_norm = None
            if row.get("grad_norm"):
                try:
                    grad_norm = float(row["grad_norm"])
                except ValueError:
                    pass

            memory = None
            if row.get("memory_mb"):
                try:
                    memory = float(row["memory_mb"])
                except ValueError:
                    pass

            plotter.update(
                step=step,
                train_loss=train_loss,
                val_loss=val_loss,
                lr=lr,
                tokens_per_sec=tps,
                avg_loop_iters=loops,
                grad_norm=grad_norm,
                memory_used_mb=memory,
            )

    plotter.save_all()
    print(f"Plots saved to {output_dir}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate training plots from CSV log",
    )
    parser.add_argument(
        "--log", type=str, required=True,
        help="Path to training_log.csv",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for plots (default: <log_dir>/plots/)",
    )
    args = parser.parse_args()

    csv_path = Path(args.log)
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        return

    out = Path(args.output) if args.output else None
    plot_from_csv(csv_path, out)


if __name__ == "__main__":
    main()
