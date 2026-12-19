import numpy as np


def solve_tridiagonal(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """
    Solve a tridiagonal linear system Ax = rhs in O(m) operations
    using the Thomas algorithm (Gaussian elimination without pivoting).
    """
    m = len(diag)
    a = lower.astype(np.float64, copy=True)
    b = diag.astype(np.float64, copy=True)
    c = upper.astype(np.float64, copy=True)
    d = rhs.astype(np.float64, copy=True)

    for i in range(1, m):
        w = a[i - 1] / b[i - 1]
        b[i] -= w * c[i - 1]
        d[i] -= w * d[i - 1]

    x = np.zeros(m, dtype=np.float64)
    x[-1] = d[-1] / b[-1]
    for i in range(m - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]

    return x


def solve_cyclic_tridiagonal(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    top_right: float,
    bottom_left: float,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    Solve a cyclic tridiagonal system (used for periodic cubic splines) in O(m)
    operations via the Sherman-Morrison formula and our Thomas algorithm.
    """
    m = len(diag)
    gamma = -diag[0]

    diag_mod = diag.astype(np.float64, copy=True)
    diag_mod[0] = diag[0] - gamma
    diag_mod[-1] = diag[-1] - (top_right * bottom_left) / gamma

    y = solve_tridiagonal(lower, diag_mod, upper, rhs)

    u = np.zeros(m, dtype=np.float64)
    u[0] = gamma
    u[-1] = bottom_left
    z = solve_tridiagonal(lower, diag_mod, upper, u)

    v_dot_y = y[0] + (top_right / gamma) * y[-1]
    v_dot_z = z[0] + (top_right / gamma) * z[-1]

    return y - (v_dot_y / (1.0 + v_dot_z)) * z


class _BaseCubicSpline1D:
    def _locate_intervals(self, t_eval: np.ndarray):
        t_q = np.asarray(t_eval, dtype=np.float64)
        idx = np.searchsorted(self.t, t_q, side="right") - 1
        idx = np.clip(idx, 0, len(self.t) - 2)
        dt = t_q - self.t[idx]
        return idx, dt

    def evaluate(self, t_eval: np.ndarray) -> np.ndarray:
        idx, dt = self._locate_intervals(t_eval)
        return self.a[idx] + dt * (self.b[idx] + dt * (self.c[idx] + dt * self.d[idx]))

    def derivative1(self, t_eval: np.ndarray) -> np.ndarray:
        idx, dt = self._locate_intervals(t_eval)
        return self.b[idx] + dt * (2.0 * self.c[idx] + 3.0 * self.d[idx] * dt)

    def derivative2(self, t_eval: np.ndarray) -> np.ndarray:
        idx, dt = self._locate_intervals(t_eval)
        return 2.0 * self.c[idx] + 6.0 * self.d[idx] * dt


class NaturalCubicSpline1D(_BaseCubicSpline1D):
    """Natural cubic spline with S''(t_0) = S''(t_n) = 0."""

    def __init__(self, t: np.ndarray, y: np.ndarray):
        self.t = np.asarray(t, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)

        n = len(self.t) - 1
        h = np.diff(self.t)
        self.a = self.y.copy()

        diag = np.ones(n + 1, dtype=np.float64)
        lower = np.zeros(n, dtype=np.float64)
        upper = np.zeros(n, dtype=np.float64)
        rhs = np.zeros(n + 1, dtype=np.float64)

        diag[1:n] = 2.0 * (h[:-1] + h[1:])
        lower[:-1] = h[:-1]
        upper[1:] = h[1:]
        rhs[1:n] = (3.0 / h[1:]) * (self.a[2:] - self.a[1:-1]) - (3.0 / h[:-1]) * (self.a[1:-1] - self.a[:-2])

        self.c = solve_tridiagonal(lower, diag, upper, rhs)
        self.b = (self.a[1:] - self.a[:-1]) / h - (h / 3.0) * (2.0 * self.c[:-1] + self.c[1:])
        self.d = (self.c[1:] - self.c[:-1]) / (3.0 * h)


class PeriodicCubicSpline1D(_BaseCubicSpline1D):
    """Periodic (closed) cubic spline matching S, S', and S'' across the loop seam."""

    def __init__(self, t: np.ndarray, y: np.ndarray):
        self.t = np.asarray(t, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)

        if not np.isclose(self.y[0], self.y[-1], atol=1e-6):
            raise ValueError("Periodic spline requires y[0] == y[-1].")

        h = np.diff(self.t)
        self.a = self.y.copy()

        h_prev = np.roll(h, 1)
        diag = 2.0 * (h_prev + h)
        lower = h[:-1]
        upper = h[:-1]

        slopes = (self.a[1:] - self.a[:-1]) / h
        rhs = 3.0 * (slopes - np.roll(slopes, 1))

        c_core = solve_cyclic_tridiagonal(lower, diag, upper, h[-1], h[-1], rhs)
        self.c = np.append(c_core, c_core[0])

        self.b = (self.a[1:] - self.a[:-1]) / h - (h / 3.0) * (2.0 * self.c[:-1] + self.c[1:])
        self.d = (self.c[1:] - self.c[:-1]) / (3.0 * h)

    def _locate_intervals(self, t_eval: np.ndarray):
        # Wrap evaluation points modulo lap length for seamless boundary queries
        period = self.t[-1] - self.t[0]
        t_q = np.mod(np.asarray(t_eval, dtype=np.float64) - self.t[0], period) + self.t[0]
        idx = np.searchsorted(self.t, t_q, side="right") - 1
        idx = np.clip(idx, 0, len(self.t) - 2)
        dt = t_q - self.t[idx]
        return idx, dt


class ParametricCubicSpline2D:
    """2D parametric cubic spline (x(t), y(t)) parameterized by cumulative chord length."""

    def __init__(self, x: np.ndarray, y: np.ndarray, bc_type: str = "natural"):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.bc_type = bc_type

        ds = np.hypot(np.diff(self.x), np.diff(self.y))
        self.t = np.concatenate(([0.0], np.cumsum(ds)))

        spline_cls = PeriodicCubicSpline1D if bc_type == "periodic" else NaturalCubicSpline1D
        self.spline_x = spline_cls(self.t, self.x)
        self.spline_y = spline_cls(self.t, self.y)

    def evaluate(self, t_eval: np.ndarray):
        return self.spline_x.evaluate(t_eval), self.spline_y.evaluate(t_eval)

    def derivative1(self, t_eval: np.ndarray):
        return self.spline_x.derivative1(t_eval), self.spline_y.derivative1(t_eval)

    def derivative2(self, t_eval: np.ndarray):
        return self.spline_x.derivative2(t_eval), self.spline_y.derivative2(t_eval)


def lagrange_interpolate(t_nodes: np.ndarray, y_nodes: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    """
    Evaluate the degree-(n) Lagrange interpolating polynomial directly from LEC04P14.
    Normalizes t to [-1, 1] first so oscillations reflect genuine Runge instability
    rather than floating-point overflow.
    """
    t_min, t_max = t_nodes[0], t_nodes[-1]
    tau_nodes = 2.0 * (t_nodes - t_min) / (t_max - t_min) - 1.0
    tau_eval = 2.0 * (np.asarray(t_eval, dtype=np.float64) - t_min) / (t_max - t_min) - 1.0

    n = len(tau_nodes)
    result = np.zeros_like(tau_eval, dtype=np.float64)

    for k in range(n):
        basis = np.ones_like(tau_eval, dtype=np.float64)
        for i in range(n):
            if i != k:
                basis *= (tau_eval - tau_nodes[i]) / (tau_nodes[k] - tau_nodes[i])
        result += y_nodes[k] * basis

    return result


def compute_curvature(dx: np.ndarray, dy: np.ndarray, d2x: np.ndarray, d2y: np.ndarray) -> np.ndarray:
    """Unsigned geometric curvature kappa(t) = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)."""
    num = np.abs(dx * d2y - dy * d2x)
    den = (dx**2 + dy**2) ** 1.5
    return num / np.maximum(den, 1e-12)


def arc_length_composite_trapezoidal(spline_2d: ParametricCubicSpline2D, subpanels_per_seg: int) -> float:
    """
    Composite Trapezoidal Rule (LEC05P17) applied over each smooth cubic spline
    segment [t_j, t_{j+1}] to integrate L = int sqrt(x'(t)^2 + y'(t)^2) dt.
    """
    total = 0.0
    t_knots = spline_2d.t
    for j in range(len(t_knots) - 1):
        t_seg = np.linspace(t_knots[j], t_knots[j + 1], subpanels_per_seg + 1)
        h = (t_knots[j + 1] - t_knots[j]) / subpanels_per_seg
        dx, dy = spline_2d.derivative1(t_seg)
        speed = np.hypot(dx, dy)
        total += 0.5 * h * (speed[0] + 2.0 * np.sum(speed[1:-1]) + speed[-1])
    return float(total)


def arc_length_composite_simpson(spline_2d: ParametricCubicSpline2D, subpanels_per_seg: int) -> float:
    """
    Composite Simpson's Rule (LEC05P17) applied over each smooth cubic spline
    segment [t_j, t_{j+1}]. Requires subpanels_per_seg to be even.
    """
    if subpanels_per_seg % 2 != 0:
        raise ValueError("Composite Simpson's Rule requires an even number of subpanels.")
    total = 0.0
    t_knots = spline_2d.t
    for j in range(len(t_knots) - 1):
        t_seg = np.linspace(t_knots[j], t_knots[j + 1], subpanels_per_seg + 1)
        h = (t_knots[j + 1] - t_knots[j]) / subpanels_per_seg
        dx, dy = spline_2d.derivative1(t_seg)
        speed = np.hypot(dx, dy)
        total += (h / 3.0) * (
            speed[0]
            + 4.0 * np.sum(speed[1:-1:2])
            + 2.0 * np.sum(speed[2:-2:2])
            + speed[-1]
        )
    return float(total)


def finite_difference_curvature_periodic(t_knots: np.ndarray, x_knots: np.ndarray, y_knots: np.ndarray) -> np.ndarray:
    """
    Estimate curvature directly on discrete closed-loop knots using 3-point
    central finite differences (LEC05P16) with periodic wraparound.
    """
    # Drop duplicated closing point for periodic rolling
    x = x_knots[:-1]
    y = y_knots[:-1]
    h = np.diff(t_knots)
    h_prev = np.roll(h, 1)
    h_next = h

    # 3-point central first derivative (generalized for slight spacing differences)
    x_prev, x_next = np.roll(x, 1), np.roll(x, -1)
    y_prev, y_next = np.roll(y, 1), np.roll(y, -1)

    dx = (x_next - x_prev) / (h_prev + h_next)
    dy = (y_next - y_prev) / (h_prev + h_next)

    # 3-point central second derivative
    d2x = 2.0 * ((x_next - x) / h_next - (x - x_prev) / h_prev) / (h_prev + h_next)
    d2y = 2.0 * ((y_next - y) / h_next - (y - y_prev) / h_prev) / (h_prev + h_next)

    kappa = compute_curvature(dx, dy, d2x, d2y)
    return np.append(kappa, kappa[0])