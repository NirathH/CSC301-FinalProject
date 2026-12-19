from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.interpolate import CubicSpline
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

from spline_solver import (
    ParametricCubicSpline2D,
    lagrange_interpolate,
    compute_curvature,
    arc_length_composite_trapezoidal,
    arc_length_composite_simpson,
    finite_difference_curvature_periodic,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Suzuka.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def load_closed_track(csv_path: Path):
    df = pd.read_csv(csv_path, comment="#", names=["x", "y", "w_right", "w_left"])
    x = df["x"].to_numpy(dtype=np.float64)
    y = df["y"].to_numpy(dtype=np.float64)

    if np.hypot(x[0] - x[-1], y[0] - y[-1]) > 1e-6:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    return x, y


def find_hairpin_index(x_true: np.ndarray, y_true: np.ndarray) -> int:
    """Locate the Turn 11 Hairpin apex (local maximum of y near x in [-900, -600])."""
    mask = (x_true >= -900) & (x_true <= -600)
    candidates = np.where(mask)[0]
    return int(candidates[np.argmax(y_true[candidates])])


def verify_against_scipy(x_true: np.ndarray, y_true: np.ndarray):
    idx = np.linspace(0, len(x_true) - 1, 50, dtype=int)

    for bc in ("natural", "periodic"):
        custom_2d = ParametricCubicSpline2D(x_true[idx], y_true[idx], bc_type=bc)
        scipy_x = CubicSpline(custom_2d.t, x_true[idx], bc_type=bc)
        scipy_y = CubicSpline(custom_2d.t, y_true[idx], bc_type=bc)

        t_dense = np.linspace(0.0, custom_2d.t[-1], 5000)
        cx, cy = custom_2d.evaluate(t_dense)
        dcx, dcy = custom_2d.derivative1(t_dense)
        d2cx, d2cy = custom_2d.derivative2(t_dense)

        pos_err = max(np.max(np.abs(cx - scipy_x(t_dense))), np.max(np.abs(cy - scipy_y(t_dense))))
        d1_err = max(np.max(np.abs(dcx - scipy_x(t_dense, 1))), np.max(np.abs(dcy - scipy_y(t_dense, 1))))
        d2_err = max(np.max(np.abs(d2cx - scipy_x(t_dense, 2))), np.max(np.abs(d2cy - scipy_y(t_dense, 2))))

        print(f"=== Custom {bc.capitalize()} Solver vs. SciPy ===")
        print(f"  Max position error:       {pos_err:.3e} m")
        print(f"  Max 1st derivative error: {d1_err:.3e}")
        print(f"  Max 2nd derivative error: {d2_err:.3e}")


def plot_chart1_parametric_split(x_true: np.ndarray, y_true: np.ndarray):
    idx = np.linspace(0, len(x_true) - 1, 60, dtype=int)
    spline = ParametricCubicSpline2D(x_true[idx], y_true[idx], bc_type="periodic")
    t_dense = np.linspace(0.0, spline.t[-1], 2000)
    x_fit, y_fit = spline.evaluate(t_dense)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [1.3, 1]})

    ax_top.plot(x_true, y_true, color="black", linewidth=2, label="Ground Truth Track")
    ax_top.plot(x_fit, y_fit, "--", color="#1f77b4", linewidth=1.8, label="Parametric Spline (x(t), y(t))")
    ax_top.scatter(x_true[idx], y_true[idx], color="#d62728", s=18, zorder=4, label="Sample Knots (N=60)")
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlabel("x (meters)")
    ax_top.set_ylabel("y (meters)")
    ax_top.set_title("Suzuka Circuit: Multi-Valued 2D Loop vs. Single-Valued Parametric Coordinates")
    ax_top.legend(loc="upper right")
    ax_top.grid(True, alpha=0.3)

    ax_bot.plot(t_dense, x_fit, color="#d62728", linewidth=2, label="x(t)")
    ax_bot.plot(t_dense, y_fit, color="#1f77b4", linewidth=2, label="y(t)")
    ax_bot.scatter(spline.t, x_true[idx], color="#d62728", s=14, alpha=0.7)
    ax_bot.scatter(spline.t, y_true[idx], color="#1f77b4", s=14, alpha=0.7)
    ax_bot.set_xlabel("Cumulative Chord-Length Parameter t (meters)")
    ax_bot.set_ylabel("Coordinate Value (meters)")
    ax_bot.legend(loc="upper right")
    ax_bot.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_parametric_split.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/01_parametric_split.png")


def plot_chart2_method_showdown(x_true: np.ndarray, y_true: np.ndarray):
    # Sparse sampling across full track (N=40 intervals -> 41 knots)
    idx = np.linspace(0, len(x_true) - 1, 41, dtype=int)
    x_s, y_s = x_true[idx], y_true[idx]

    spline = ParametricCubicSpline2D(x_s, y_s, bc_type="periodic")
    t_dense = np.linspace(0.0, spline.t[-1], 3000)
    x_cub, y_cub = spline.evaluate(t_dense)

    # Fit a degree-16 Lagrange polynomial across a sector ending just past the Hairpin
    # so Runge's endpoint oscillations show up right inside the zoom window
    hp_true_idx = find_hairpin_index(x_true, y_true)
    hp_x, hp_y = x_true[hp_true_idx], y_true[hp_true_idx]
    hp_knot = int(np.argmin(np.hypot(x_s - hp_x, y_s - hp_y)))

    sec_start = max(0, hp_knot - 12)
    sec_end = min(len(x_s) - 1, hp_knot + 4)
    t_sec = spline.t[sec_start : sec_end + 1]
    x_sec = x_s[sec_start : sec_end + 1]
    y_sec = y_s[sec_start : sec_end + 1]

    t_lag = np.linspace(t_sec[0], t_sec[-1], 2000)
    x_lag = lagrange_interpolate(t_sec, x_sec, t_lag)
    y_lag = lagrange_interpolate(t_sec, y_sec, t_lag)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.35, 1]})

    # Left panel: Full circuit comparison
    ax_full.plot(x_true, y_true, color="black", linewidth=2.2, alpha=0.85, label="Ground Truth")
    ax_full.plot(x_s, y_s, color="#ff7f0e", linewidth=1.6, linestyle="--", label="Piecewise Linear (N=40)")
    ax_full.plot(x_cub, y_cub, color="#1f77b4", linewidth=2.0, label="Periodic Cubic Spline (N=40)")
    ax_full.scatter(x_s, y_s, color="#d62728", s=20, zorder=5, label="Sample Knots")

    # Tighter zoom box around Hairpin + Spoon approach (less dead space)
    x_min, x_max = hp_x - 380, hp_x + 140
    y_min, y_max = hp_y - 260, hp_y + 110
    rect = Rectangle(
        (x_min, y_min),
        x_max - x_min,
        y_max - y_min,
        linewidth=1.5,
        edgecolor="#2ca02c",
        facecolor="none",
        linestyle=":",
    )
    ax_full.add_patch(rect)
    ax_full.set_aspect("equal", adjustable="box")
    ax_full.set_xlabel("x (meters)")
    ax_full.set_ylabel("y (meters)")
    ax_full.set_title("Full Suzuka Reconstruction (N = 40 Knots)")
    ax_full.legend(loc="upper right", fontsize=8.5)
    ax_full.grid(True, alpha=0.3)

    # Right panel: Hairpin zoom showing Runge's phenomenon
    ax_zoom.plot(x_true, y_true, color="black", linewidth=2.5, alpha=0.85, label="Ground Truth")
    ax_zoom.plot(x_s, y_s, color="#ff7f0e", linewidth=1.8, linestyle="--", label="Piecewise Linear")
    ax_zoom.plot(x_lag, y_lag, color="#9467bd", linewidth=1.8, linestyle="-.", label=f"Lagrange Poly (deg {len(t_sec)-1})")
    ax_zoom.plot(x_cub, y_cub, color="#1f77b4", linewidth=2.2, label="Periodic Cubic Spline")
    ax_zoom.scatter(x_sec, y_sec, color="#d62728", s=38, zorder=6, label="Sector Knots")

    ax_zoom.set_xlim(x_min, x_max)
    ax_zoom.set_ylim(y_min, y_max)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xlabel("x (meters)")
    ax_zoom.set_ylabel("y (meters)")
    ax_zoom.set_title("Turn 11 Hairpin Zoom: Runge's Phenomenon vs. Spline")
    ax_zoom.legend(loc="upper left", fontsize=8.5)
    ax_zoom.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_method_showdown.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/02_method_showdown.png")


def plot_chart3_boundary_conditions(x_true: np.ndarray, y_true: np.ndarray):
    """
    Use N=80 knots with the loop seam at Turn 11 apex so the Periodic spline
    reconstructs the true rounded hairpin while the Natural spline visibly kinks
    and forces curvature to crash to 0.
    """
    hp_idx = find_hairpin_index(x_true, y_true)

    x_open, y_open = x_true[:-1], y_true[:-1]
    x_rot = np.roll(x_open, -hp_idx)
    y_rot = np.roll(y_open, -hp_idx)
    x_rot = np.append(x_rot, x_rot[0])
    y_rot = np.append(y_rot, y_rot[0])

    idx = np.linspace(0, len(x_rot) - 1, 81, dtype=int)
    x_s, y_s = x_rot[idx], y_rot[idx]

    nat = ParametricCubicSpline2D(x_s, y_s, bc_type="natural")
    per = ParametricCubicSpline2D(x_s, y_s, bc_type="periodic")
    L = per.t[-1]

    window = 220.0
    t_neg = np.linspace(L - window, L, 400)
    t_pos = np.linspace(0.0, window, 400)
    s_axis = np.concatenate((t_neg - L, t_pos))

    nx = np.concatenate((nat.evaluate(t_neg)[0], nat.evaluate(t_pos)[0]))
    ny = np.concatenate((nat.evaluate(t_neg)[1], nat.evaluate(t_pos)[1]))
    px = np.concatenate((per.evaluate(t_neg)[0], per.evaluate(t_pos)[0]))
    py = np.concatenate((per.evaluate(t_neg)[1], per.evaluate(t_pos)[1]))

    k_nat = np.concatenate((
        compute_curvature(*nat.derivative1(t_neg), *nat.derivative2(t_neg)),
        compute_curvature(*nat.derivative1(t_pos), *nat.derivative2(t_pos)),
    ))
    k_per = np.concatenate((
        compute_curvature(*per.derivative1(t_neg), *per.derivative2(t_neg)),
        compute_curvature(*per.derivative1(t_pos), *per.derivative2(t_pos)),
    ))

    dx_end, dy_end = nat.derivative1(np.array([L]))
    dx_beg, dy_beg = nat.derivative1(np.array([0.0]))
    v1 = np.array([dx_end[0], dy_end[0]])
    v2 = np.array([dx_beg[0], dy_beg[0]])
    cos_ang = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)
    kink_deg = np.degrees(np.arccos(cos_ang))
    print(f"Natural spline tangent kink at Hairpin seam (N=80): {kink_deg:.2f} degrees (Periodic: 0.00 degrees)")

    fig, (ax_geo, ax_curv) = plt.subplots(1, 2, figsize=(13, 5.2))

    ax_geo.plot(x_true, y_true, color="black", linewidth=2.6, alpha=0.75, label="Ground Truth")
    ax_geo.plot(nx, ny, color="#d62728", linewidth=2.2, linestyle="--", label=f"Natural Spline (kink = {kink_deg:.1f}°)")
    ax_geo.plot(px, py, color="#1f77b4", linewidth=2.2, label="Periodic Spline (C² smooth)")
    ax_geo.scatter(x_s[0], y_s[0], color="gold", edgecolor="black", s=110, zorder=6, label="Loop Seam (t = 0)")
    ax_geo.set_xlim(x_s[0] - 110, x_s[0] + 110)
    ax_geo.set_ylim(y_s[0] - 140, y_s[0] + 45)
    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.set_xlabel("x (meters)")
    ax_geo.set_ylabel("y (meters)")
    ax_geo.set_title("Geometry at Closed-Loop Seam (Turn 11 Apex, N = 80)")
    ax_geo.legend(loc="lower left", fontsize=8.5)
    ax_geo.grid(True, alpha=0.3)

    ax_curv.plot(s_axis, k_nat, color="#d62728", linewidth=2.2, linestyle="--", label="Natural Spline (forces κ = 0)")
    ax_curv.plot(s_axis, k_per, color="#1f77b4", linewidth=2.2, label="Periodic Spline")
    ax_curv.axvline(0.0, color="gray", linestyle=":", linewidth=1.5, label="Loop Seam (t = 0)")
    ax_curv.set_xlabel("Distance Relative to Seam (meters)")
    ax_curv.set_ylabel("Curvature κ (1/m)")
    ax_curv.set_title("Curvature Across Seam: Natural Crash vs. Periodic Continuity")
    ax_curv.legend(loc="upper right", fontsize=8.5)
    ax_curv.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_boundary_conditions.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/03_boundary_conditions.png")

def plot_chart4_convergence_study(x_true: np.ndarray, y_true: np.ndarray):
    # High-res reference curve (20,000 points) for pure geometric distance error
    ref_spline = ParametricCubicSpline2D(x_true, y_true, bc_type="periodic")
    t_ref = np.linspace(0.0, ref_spline.t[-1], 20000, endpoint=False)
    rx, ry = ref_spline.evaluate(t_ref)
    ref_tree = cKDTree(np.column_stack((rx, ry)))

    knot_counts = [20, 40, 80, 160, 320]
    rows = []

    for n in knot_counts:
        idx = np.linspace(0, len(x_true) - 1, n + 1, dtype=int)
        x_s, y_s = x_true[idx], y_true[idx]

        # Periodic cubic spline
        per = ParametricCubicSpline2D(x_s, y_s, bc_type="periodic")
        t_eval = np.linspace(0.0, per.t[-1], 8000, endpoint=False)
        px, py = per.evaluate(t_eval)
        dist_cub, _ = ref_tree.query(np.column_stack((px, py)))

        # Piecewise linear evaluated at same parameter values
        lx = np.interp(t_eval, per.t, x_s)
        ly = np.interp(t_eval, per.t, y_s)
        dist_lin, _ = ref_tree.query(np.column_stack((lx, ly)))

        h_avg = per.t[-1] / n
        rows.append({
            "N_knots": n,
            "avg_spacing_m": round(h_avg, 2),
            "linear_max_err_m": np.max(dist_lin),
            "linear_rms_err_m": np.sqrt(np.mean(dist_lin**2)),
            "spline_max_err_m": np.max(dist_cub),
            "spline_rms_err_m": np.sqrt(np.mean(dist_cub**2)),
        })

    df_conv = pd.DataFrame(rows)
    df_conv.to_csv(OUTPUTS_DIR / "summary_convergence.csv", index=False)

    # Fit empirical convergence slopes in log-log space (error ~ N^-p)
    log_n = np.log10(df_conv["N_knots"])
    slope_lin = -np.polyfit(log_n, np.log10(df_conv["linear_rms_err_m"]), 1)[0]
    slope_cub = -np.polyfit(log_n, np.log10(df_conv["spline_rms_err_m"]), 1)[0]
    print("\n=== Convergence Study Summary ===")
    print(df_conv.to_string(index=False))
    print(f"Empirical RMS convergence order -> Linear: O(h^{slope_lin:.2f}), Cubic Spline: O(h^{slope_cub:.2f})")

    fig, (ax_rms, ax_max) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    for ax, col_lin, col_cub, ylabel, title in [
        (ax_rms, "linear_rms_err_m", "spline_rms_err_m", "RMS Geometric Error (meters)", "RMS Error Convergence"),
        (ax_max, "linear_max_err_m", "spline_max_err_m", "Max Geometric Error (meters)", "Max Error Convergence"),
    ]:
        ax.loglog(df_conv["N_knots"], df_conv[col_lin], "o--", color="#ff7f0e", linewidth=2, label="Piecewise Linear")
        ax.loglog(df_conv["N_knots"], df_conv[col_cub], "s-", color="#1f77b4", linewidth=2.2, label="Periodic Cubic Spline")

        # Reference slope guide lines anchored at N=40
        n_arr = df_conv["N_knots"].to_numpy(dtype=float)
        ref_o2 = df_conv[col_lin].iloc[1] * (n_arr / n_arr[1]) ** (-2.0)
        ref_o4 = df_conv[col_cub].iloc[1] * (n_arr / n_arr[1]) ** (-4.0)
        ax.loglog(n_arr, ref_o2, ":", color="gray", alpha=0.8, label="Reference O(h²)")
        ax.loglog(n_arr, ref_o4, "-.", color="black", alpha=0.6, label="Reference O(h⁴)")

        ax.set_xticks(knot_counts)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Number of Sample Knots (N)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.5)
        ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_convergence_study.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/04_convergence_study.png and outputs/summary_convergence.csv")


def plot_chart5_arclength_integration(x_true: np.ndarray, y_true: np.ndarray):
    # Integrate the N=80 rebuilt periodic spline
    idx = np.linspace(0, len(x_true) - 1, 81, dtype=int)
    spline = ParametricCubicSpline2D(x_true[idx], y_true[idx], bc_type="periodic")

    # Ground-truth spline length & high-precision integration reference
    full_spline = ParametricCubicSpline2D(x_true, y_true, bc_type="periodic")
    full_track_len = arc_length_composite_simpson(full_spline, subpanels_per_seg=16)
    exact_spline_len = arc_length_composite_simpson(spline, subpanels_per_seg=256)

    subpanels_list = [2, 4, 8, 16, 32, 64]
    rows = []
    for m in subpanels_list:
        total_panels = 80 * m
        l_trap = arc_length_composite_trapezoidal(spline, subpanels_per_seg=m)
        l_simp = arc_length_composite_simpson(spline, subpanels_per_seg=m)
        rows.append({
            "subpanels_per_seg": m,
            "total_panels": total_panels,
            "trapezoidal_len_m": l_trap,
            "simpson_len_m": l_simp,
            "trap_rel_err": abs(l_trap - exact_spline_len) / exact_spline_len,
            "simp_rel_err": abs(l_simp - exact_spline_len) / exact_spline_len,
        })

    df_int = pd.DataFrame(rows)
    df_int.to_csv(OUTPUTS_DIR / "summary_integration.csv", index=False)

    print("\n=== Arc-Length Integration Summary ===")
    print(f"Official FIA Suzuka Length:         5807.00 m")
    print(f"Full-Dataset Spline Length:         {full_track_len:.2f} m")
    print(f"Rebuilt N=80 Spline Exact Length:   {exact_spline_len:.4f} m")
    print(df_int.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    panels = df_int["total_panels"].to_numpy(dtype=float)

    ax.loglog(panels, df_int["trap_rel_err"], "o--", color="#ff7f0e", linewidth=2.2, label="Composite Trapezoidal — O(h²)")
    # Floor zero machine-precision errors at 1e-16 so loglog plots cleanly
    simp_err_plot = np.maximum(df_int["simp_rel_err"].to_numpy(), 1e-16)
    ax.loglog(panels, simp_err_plot, "s-", color="#1f77b4", linewidth=2.2, label="Composite Simpson's Rule — O(h⁴)")

    # Reference slopes anchored at first point
    ax.loglog(panels, df_int["trap_rel_err"].iloc[0] * (panels / panels[0]) ** (-2.0), ":", color="gray", label="Ref O(h²)")
    ax.loglog(panels, simp_err_plot[0] * (panels / panels[0]) ** (-4.0), "-.", color="black", alpha=0.6, label="Ref O(h⁴)")
    ax.axhline(2.22e-16, color="#2ca02c", linestyle=":", linewidth=1.2, label="IEEE-754 float64 ε (~2.2e-16)")

    ax.set_xlabel("Total Integration Panels (M)")
    ax.set_ylabel("Relative Arc-Length Error")
    ax.set_title(f"Suzuka Arc-Length Integration (Rebuilt Length = {exact_spline_len:.1f} m vs. FIA 5807 m)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_arclength_integration.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/05_arclength_integration.png and outputs/summary_integration.csv")


def plot_chart6_curvature_heatmap(x_true: np.ndarray, y_true: np.ndarray):
    # High-res spline for clean track curvature heat map
    full_spline = ParametricCubicSpline2D(x_true, y_true, bc_type="periodic")
    t_dense = np.linspace(0.0, full_spline.t[-1], 3000)
    xd, yd = full_spline.evaluate(t_dense)
    kd = compute_curvature(*full_spline.derivative1(t_dense), *full_spline.derivative2(t_dense))

    # Sparse N=80 comparison: smooth spline curvature vs 3-point finite differences
    idx = np.linspace(0, len(x_true) - 1, 81, dtype=int)
    x_s, y_s = x_true[idx], y_true[idx]
    sparse_spline = ParametricCubicSpline2D(x_s, y_s, bc_type="periodic")

    t_sp = np.linspace(0.0, sparse_spline.t[-1], 2000)
    k_sp = compute_curvature(*sparse_spline.derivative1(t_sp), *sparse_spline.derivative2(t_sp))
    k_fd = finite_difference_curvature_periodic(sparse_spline.t, x_s, y_s)

    fig, (ax_map, ax_der) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.2, 1]})

    # Left panel: Color-coded curvature heat map
    points = np.column_stack((xd, yd)).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(0.0, np.percentile(kd, 98.5))
    lc = LineCollection(segments, cmap="plasma", norm=norm, linewidth=3.5)
    lc.set_array(kd[:-1])
    ax_map.add_collection(lc)
    ax_map.autoscale()
    ax_map.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(lc, ax=ax_map, fraction=0.04, pad=0.03)
    cbar.set_label("Curvature κ (1/m)")
    ax_map.set_xlabel("x (meters)")
    ax_map.set_ylabel("y (meters)")
    ax_map.set_title("Suzuka Curvature Heat Map (Tightest Corners in Yellow)")
    ax_map.grid(True, alpha=0.3)

    # Right panel: Derivative stability (Spline vs. 3-Point Finite Differences)
    ax_der.plot(t_sp, k_sp, color="#1f77b4", linewidth=2.0, label="Periodic Cubic Spline (C² Exact)")
    ax_der.plot(sparse_spline.t, k_fd, "o--", color="#d62728", markersize=3.5, linewidth=1.3, alpha=0.85, label="3-Point Finite Diff (Sparse N=80)")
    ax_der.set_xlabel("Lap Progress t (meters)")
    ax_der.set_ylabel("Curvature κ (1/m)")
    ax_der.set_title("Derivative Stability: Smooth Spline vs. Finite Differences")
    ax_der.legend(loc="upper right", fontsize=8.5)
    ax_der.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "06_curvature_heatmap.png", dpi=300)
    plt.close(fig)
    print("Saved outputs/charts/06_curvature_heatmap.png")


if __name__ == "__main__":
    x_true, y_true = load_closed_track(DATA_PATH)
    verify_against_scipy(x_true, y_true)
    plot_chart1_parametric_split(x_true, y_true)
    plot_chart2_method_showdown(x_true, y_true)
    plot_chart3_boundary_conditions(x_true, y_true)
    plot_chart4_convergence_study(x_true, y_true)
    plot_chart5_arclength_integration(x_true, y_true)
    plot_chart6_curvature_heatmap(x_true, y_true)