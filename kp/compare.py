"""Численные примеры к докладу. Python 3.10+."""
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOL = 1e-8
MAX_STEPS = 100

INK = "#142634"
TEAL = "#006D67"
ORANGE = "#A23D28"
PAPER = "#F6F5F0"
MUTED = "#50656E"


def exponential(x):
    return math.exp(2 * x) + 3 * x - 4


def exponential_derivative(x):
    return 2 * math.exp(2 * x) + 3


def cubic(x):
    return x**3 - 2 * x + 2


def cubic_derivative(x):
    return 3 * x**2 - 2


@dataclass
class Calls:
    """Считаем обращения к исходным функциям, включая старт и остановку."""

    function: object
    derivative: object
    f_calls: int = 0
    df_calls: int = 0

    def f(self, x):
        self.f_calls += 1
        return self.function(x)

    def df(self, x):
        self.df_calls += 1
        return self.derivative(x)


def bisect(f, a, b):
    fa, fb = f(a), f(b)
    if fa * fb >= 0:
        raise ValueError("Нужен отрезок со строгой сменой знака.")
    for _ in range(MAX_STEPS):
        x = (a + b) / 2
        fx = f(x)
        if abs(fx) <= TOL:
            return x, fx
        if fa * fx < 0:
            b = x
        else:
            a, fa = x, fx
    raise RuntimeError("Достигнут лимит шагов бисекции.")


def newton(f, df, x, limit=MAX_STEPS):
    for corrections in range(limit + 1):
        fx = f(x)
        if abs(fx) <= TOL:
            return x, fx, corrections
        if corrections == limit:
            break
        slope = df(x)
        if abs(slope) < 1e-14:
            raise RuntimeError("Производная слишком мала для шага Ньютона.")
        x -= fx / slope
    raise RuntimeError("Достигнут лимит шагов Ньютона.")


def secant(f, a, b):
    fa, fb = f(a), f(b)
    for _ in range(MAX_STEPS):
        if abs(fb) <= TOL:
            return b, fb
        denominator = fb - fa
        if abs(denominator) < 1e-14:
            raise RuntimeError("Разность значений слишком мала для секущей.")
        x = b - fb * (b - a) / denominator
        a, b, fa, fb = b, x, fb, f(x)
    raise RuntimeError("Достигнут лимит шагов метода секущих.")


def fixed_point(f, x):
    for _ in range(MAX_STEPS):
        fx = f(x)
        if abs(fx) <= TOL:
            return x, fx
        x = math.log(4 - 3 * x) / 2
    raise RuntimeError("Достигнут лимит шагов простой итерации.")


def continuation(H, Hx, Ht, x, steps):
    """Эйлер для прогноза и Ньютон при фиксированном параметре."""
    records = [(0.0, x, x, 0.0, 0)]
    for i in range(steps):
        t = i / steps
        next_t = (i + 1) / steps
        slope = Hx(x, t)
        if abs(slope) < 1e-14:
            raise RuntimeError("Производная H по x слишком мала для прогноза.")
        predicted = x - (next_t - t) * Ht(x, t) / slope
        x, residual, iterations = newton(
            lambda z: H(z, next_t),
            lambda z: Hx(z, next_t),
            predicted,
            limit=12,
        )
        records.append((next_t, predicted, x, residual, iterations))
    return records


def residual_path(calls, x0, steps):
    f0 = calls.f(x0)
    return continuation(
        lambda x, t: calls.f(x) - (1 - t) * f0,
        lambda x, t: calls.df(x),
        lambda x, t: f0,
        x0,
        steps,
    )


def compare_exponential():
    methods = [
        ("Половинное деление", "[0.4, 0.6]", lambda c: bisect(c.f, 0.4, 0.6)),
        ("Ньютон", "0.6", lambda c: newton(c.f, c.df, 0.6)[:2]),
        ("Секущие", "0.6, 0.59", lambda c: secant(c.f, 0.6, 0.59)),
        ("Простая итерация", "0.475", lambda c: fixed_point(c.f, 0.475)),
    ]
    results = []
    for label, start, solve in methods:
        calls = Calls(exponential, exponential_derivative)
        root, residual = solve(calls)
        results.append((label, start, root, abs(residual), calls.f_calls, calls.df_calls))
    calls = Calls(exponential, exponential_derivative)
    trace = residual_path(calls, x0=0.6, steps=4)
    _, _, root, residual, _ = trace[-1]
    results.append(("Продолжение", "0.6, 4 шага по λ", root, abs(residual),
                    calls.f_calls, calls.df_calls))
    return results, trace


def compare_cubic():
    x = 0.0
    newton_trace = [x]
    for _ in range(6):
        x -= cubic(x) / cubic_derivative(x)
        newton_trace.append(x)
    trace = continuation(
        lambda x, t: (1 - t) * x + t * cubic(x),
        lambda x, t: (1 - t) + t * cubic_derivative(x),
        lambda x, t: cubic(x) - x,
        x=0.0,
        steps=10,
    )
    return newton_trace, trace


def make_axes():
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained", facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.spines[["right", "top"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(color="#D8E0DC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Параметр λ", color=INK)
    ax.set_ylabel("Корень x", color=INK)
    return fig, ax


def draw_curves(output, cubic_trace):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    parameters = [i / 100 for i in range(101)]
    fig, ax = make_axes()
    ax.plot(parameters, [math.sqrt(1 + 3 * t) for t in parameters], color=TEAL, lw=3)
    samples = [i / 4 for i in range(5)]
    ax.scatter(samples, [math.sqrt(1 + 3 * t) for t in samples], color=TEAL, zorder=3)
    ax.set_title("Положительная ветвь x² = 1 + 3λ", loc="left", color=INK)
    fig.savefig(output / "01_simple_branch.png", dpi=180)
    plt.close(fig)

    _, _, root, _, _ = cubic_trace[-1]
    roots = [root * i / 150 for i in range(151)]
    parameters = [-x / (x**3 - 3 * x + 2) for x in roots]
    fig, ax = make_axes()
    ax.plot(parameters, roots, color=TEAL, lw=3)
    ax.scatter([row[0] for row in cubic_trace], [row[2] for row in cubic_trace],
               color=TEAL, zorder=3, label="Шаги продолжения")
    ax.set_title("Ветвь для x³ − 2x + 2 = 0", loc="left", color=INK)
    ax.legend(loc="upper right")
    fig.savefig(output / "02_cubic_branch.png", dpi=180)
    plt.close(fig)

    bound = math.sqrt(0.5)
    roots = [-bound + 2 * bound * i / 160 for i in range(161)]
    fig, ax = make_axes()
    ax.plot([0.5 - x*x for x in roots], roots, color=TEAL, lw=3)
    ax.scatter([0.5], [0], color=ORANGE, zorder=3)
    ax.annotate("Поворот при λ = 0,5", (0.5, 0), xytext=(0.59, 0.20),
                color=ORANGE, arrowprops={"arrowstyle": "-", "color": ORANGE})
    ax.set_xlim(-0.025, 0.88)
    ax.set_title("Поворот ветви x² + λ − 0,5 = 0", loc="left", color=INK)
    fig.savefig(output / "03_fold.png", dpi=180)
    plt.close(fig)


def csv_file(output, name, header, rows):
    with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    results, exp_trace = compare_exponential()
    newton_trace, cubic_trace = compare_cubic()
    csv_file(output, "comparison.csv",
             ("method", "start", "x", "abs_residual", "f_calls", "df_calls"), results)
    header = ("lambda", "prediction", "x_corrected", "residual_H", "newton_updates")
    csv_file(output, "exponential_continuation.csv", header, exp_trace)
    csv_file(output, "cubic_continuation.csv", header, cubic_trace)
    csv_file(output, "cubic_direct_newton.csv", ("k", "x", "f(x)"),
             [(i, x, cubic(x)) for i, x in enumerate(newton_trace)])
    draw_curves(output, cubic_trace)
    for method, _, root, residual, f_calls, df_calls in results:
        print(f"{method:19} x={root:.10f}  |f|={residual:.2e}  f={f_calls:2}  f'={df_calls:2}")
    print("Первый шаг продолжения на примере 2.1:", exp_trace[1])
    print("Ньютон для кубического примера:", newton_trace)
    print("Последний шаг продолжения для кубического примера:", cubic_trace[-1])


if __name__ == "__main__":
    main()
