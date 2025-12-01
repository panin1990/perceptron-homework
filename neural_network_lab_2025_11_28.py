import math
import os
import random
from typing import List, Tuple, Literal

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

# ================== НАСТРОЙКИ ==================

random.seed(42)

HEADLESS = os.environ.get("MPLBACKEND", "").lower() == "agg"
PLOTS_DIR = "plots_xor"
os.makedirs(PLOTS_DIR, exist_ok=True)

# логическая XOR в виде -1 / +1 (из табл. 2.2)
# x1, x2 ∈ {-1, +1}, цель t ∈ {-1, +1}
XOR_DATA_PM1: List[Tuple[Tuple[float, float], float]] = [
    ((-1.0, -1.0), -1.0),
    ((+1.0, -1.0), +1.0),
    ((-1.0, +1.0), +1.0),
    ((+1.0, +1.0), -1.0),
]

# классический XOR 0/1 (для логистической функции)
XOR_DATA_01: List[Tuple[Tuple[float, float], float]] = [
    ((0.0, 0.0), 0.0),
    ((1.0, 0.0), 1.0),
    ((0.0, 1.0), 1.0),
    ((1.0, 1.0), 0.0),
]

# число эпох обучения
EPOCHS_MAX = 10_000

# порог по сумме квадратов ошибок за эпоху
TARGET_SSE = 1e-4

# β в активационных функциях
BETA = 1.0

# списки η для экспериментов
ETA_LIST_TANH = [0.01, 0.05, 0.1, 0.2]
ETA_LIST_LOG  = [0.1, 0.5, 1.0]

# инерция (momentum). Можно оставить 0.0, чтобы не усложнять.
MOMENTUM_ALPHA = 0.0


# ================== АКТИВАЦИИ ==================

def act_tanh(s: float, beta: float = BETA) -> float:
    return math.tanh(beta * s)


def d_act_tanh_by_y(y: float, beta: float = BETA) -> float:
    # derivative tanh(beta*s) по s, если уже знаем y = tanh(beta*s)
    return beta * (1.0 - y * y)


def act_logistic(s: float, beta: float = BETA) -> float:
    return 1.0 / (1.0 + math.exp(-beta * s))


def d_act_logistic_by_y(y: float, beta: float = BETA) -> float:
    # derivative σ(beta*s) по s, если y = σ(beta*s)
    return beta * y * (1.0 - y)


# ================== ВСПОМОГАТЕЛЬНОЕ ==================

def log_goal(goal_id: int, title: str, extra: str = ""):
    print("\n" + "=" * 70)
    print(f"ЦЕЛЬ #{goal_id}: {title}")
    if extra:
        print(extra)
    print("=" * 70)


def describe_vector(v: List[float]) -> str:
    return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"


def plot_history(history: List[float], filename: str, title: str = "", ylabel: str = "SSE"):
    if not HAS_MPL:
        print(f"(matplotlib не найден — график {filename} пропущен)")
        return
    plt.figure()
    plt.plot(range(1, len(history) + 1), history)
    plt.xlabel("Эпоха")
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    plt.grid(True)
    out = os.path.join(PLOTS_DIR, filename)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[saved] {out} (эпох: {len(history)})")


# ================== СЕТЬ: 2 ВХОДА → 2 СКРЫТЫХ → 1 ВЫХОД ==================
#
# Архитектура полностью как в методичке:
#
#   x0 = 1 (bias)
#   x1, x2 — входы
#
#   y1 = f(w1*x0 + w2*x1 + w3*x2)
#   y2 = f(w4*x0 + w5*x1 + w6*x2)
#
#   y3 = f(w7*1 + w8*y1 + w9*y2)
#
# Храним веса так:
#   w_hidden[0] = [w1, w2, w3]
#   w_hidden[1] = [w4, w5, w6]
#   w_out       = [w7, w8, w9]
# =======================================================

def init_weights_uniform(low: float = -0.3, high: float = 0.3):
    w_hidden = [
        [random.uniform(low, high) for _ in range(3)],
        [random.uniform(low, high) for _ in range(3)],
    ]
    w_out = [random.uniform(low, high) for _ in range(3)]
    return w_hidden, w_out


def forward_pass(
    x1: float,
    x2: float,
    w_hidden: List[List[float]],
    w_out: List[float],
    activation: Literal["tanh", "logistic"]
):
    # входной вектор для скрытого слоя (bias + x1 + x2)
    x_in = [1.0, x1, x2]

    # выбираем активацию
    if activation == "tanh":
        act = act_tanh
    elif activation == "logistic":
        act = act_logistic
    else:
        raise ValueError("unknown activation")

    # скрытый слой
    net_h = []
    y_h = []
    for j in range(2):
        s = sum(w_hidden[j][i] * x_in[i] for i in range(3))
        y = act(s)
        net_h.append(s)
        y_h.append(y)

    # выходной слой
    x_out = [1.0, y_h[0], y_h[1]]  # bias + два скрытых
    s_out = sum(w_out[i] * x_out[i] for i in range(3))
    y_out = act(s_out)

    return x_in, net_h, y_h, x_out, s_out, y_out


def train_xor_network(
    activation: Literal["tanh", "logistic"] = "tanh",
    eta: float = 0.1,
    epochs: int = EPOCHS_MAX,
    alpha: float = MOMENTUM_ALPHA,
):
    """
    Обучаем XOR по backprop, возвращаем:
    - финальные веса скрытого и выходного слоёв
    - историю SSE по эпохам
    - число реально выполненных эпох
    """
    if activation == "tanh":
        data = XOR_DATA_PM1
        d_act_by_y = d_act_tanh_by_y
    elif activation == "logistic":
        data = XOR_DATA_01
        d_act_by_y = d_act_logistic_by_y
    else:
        raise ValueError("unknown activation")

    # инициализируем веса и предыдущие приращения (для momentum)
    w_hidden, w_out = init_weights_uniform()

    prev_d_hidden = [[0.0 for _ in range(3)] for _ in range(2)]
    prev_d_out = [0.0 for _ in range(3)]

    history_sse: List[float] = []

    for epoch in range(epochs):
        sse = 0.0

        # проходим по всем 4 образцам XOR
        for (x1, x2), t in data:
            # --- прямой проход ---
            x_in, net_h, y_h, x_out, s_out, y_out = forward_pass(
                x1, x2, w_hidden, w_out, activation
            )

            # ошибка на выходе
            err = y_out - t
            sse += err * err

            # --- обратное распространение ---
            # delta для выходного нейрона
            d_out_act = d_act_by_y(y_out)
            delta_out = err * d_out_act  # (y - t) * f'(s)

            # delta для скрытых нейронов
            delta_h = [0.0, 0.0]
            for j in range(2):
                d_h_act = d_act_by_y(y_h[j])
                # вклад от выходного нейрона через вес w_out[1+j]
                delta_h[j] = d_h_act * (delta_out * w_out[1 + j])

            # --- обновление весов выходного слоя ---
            for i in range(3):
                grad = delta_out * x_out[i]          # ∂E/∂w_out[i]
                delta_w = alpha * prev_d_out[i] - (1.0 - alpha) * eta * grad
                w_out[i] += delta_w
                prev_d_out[i] = delta_w

            # --- обновление весов скрытого слоя ---
            for j in range(2):
                for i in range(3):
                    grad_h = delta_h[j] * x_in[i]    # ∂E/∂w_hidden[j][i]
                    delta_w_h = alpha * prev_d_hidden[j][i] - (1.0 - alpha) * eta * grad_h
                    w_hidden[j][i] += delta_w_h
                    prev_d_hidden[j][i] = delta_w_h

        history_sse.append(sse)

        if sse <= TARGET_SSE:
            # досрочная остановка по малой ошибке
            return w_hidden, w_out, history_sse, epoch + 1

    # не сошлось до порога, но эпохи кончились
    return w_hidden, w_out, history_sse, epochs


def predict_xor(
    x1: float,
    x2: float,
    w_hidden: List[List[float]],
    w_out: List[float],
    activation: Literal["tanh", "logistic"] = "tanh",
):
    x_in, net_h, y_h, x_out, s_out, y_out = forward_pass(
        x1, x2, w_hidden, w_out, activation
    )
    if activation == "tanh":
        # бинаризуем в -1 / +1
        y_bin = +1.0 if y_out >= 0.0 else -1.0
    else:
        # логистическая: порог 0.5
        y_bin = 1.0 if y_out >= 0.5 else 0.0
    return y_out, y_bin


def print_truth_table(
    w_hidden: List[List[float]],
    w_out: List[float],
    activation: Literal["tanh", "logistic"],
):
    if activation == "tanh":
        data = XOR_DATA_PM1
        print("\nТаблица истинности XOR (-1/+1), активация tanh:")
    else:
        data = XOR_DATA_01
        print("\nТаблица истинности XOR (0/1), активация logistic:")

    correct = 0
    for (x1, x2), t in data:
        y_out, y_bin = predict_xor(x1, x2, w_hidden, w_out, activation)
        print(
            f"x1={x1:+.0f}, x2={x2:+.0f} | target={t:+.0f} | "
            f"y_out={y_out:+.4f} | y_pred={y_bin:+.0f}"
        )
        if y_bin == t:
            correct += 1
    print(f"Точность: {correct}/{len(data)}\n")


# ================== MAIN: ЭКСПЕРИМЕНТЫ ДЛЯ ЛАБЫ ==================

def main():
    # ----- Цели 1–2: XOR с tanh, разные η + графики невязки -----
    goal_id = 1
    log_goal(goal_id, "XOR, двухслойный персептрон, активация tanh",
             f"Пробуем разные η, max_epochs={EPOCHS_MAX}, TARGET_SSE={TARGET_SSE:g}")

    best_eta = None
    best_epochs = float("inf")
    results_tanh = []

    for eta in ETA_LIST_TANH:
        print(f"\n--- Эксперимент tanh с η={eta} ---")
        w_hidden, w_out, history_sse, epochs_run = train_xor_network(
            activation="tanh",
            eta=eta,
            epochs=EPOCHS_MAX,
            alpha=MOMENTUM_ALPHA,
        )
        print(f"Завершено за {epochs_run} эпох, финальная SSE={history_sse[-1]:.6f}")
        print("Веса скрытого слоя:")
        print("  y1:", describe_vector(w_hidden[0]))
        print("  y2:", describe_vector(w_hidden[1]))
        print("Веса выхода:")
        print("  y3:", describe_vector(w_out))

        print_truth_table(w_hidden, w_out, activation="tanh")

        fname = f"xor_tanh_eta_{str(eta).replace('.', '_')}.png"
        plot_history(history_sse, fname, title=f"XOR tanh, η={eta}")

        results_tanh.append((eta, epochs_run, history_sse[-1]))

        if epochs_run < best_epochs:
            best_epochs = epochs_run
            best_eta = eta

    print("\n=== РЕЗЮМЕ ПО TANH ===")
    for eta, ep, sse in results_tanh:
        print(f"η={eta}: эпох={ep}, финальная SSE={sse:.6f}")
    print(f"Оптимальное η по скорейшей сходимости: {best_eta} (эпох: {best_epochs})")

    # ----- Цель 3: влияние начальных весов при лучшем η -----
    goal_id = 3
    log_goal(goal_id, "XOR tanh — разные начальные веса",
             f"Используем η={best_eta}, смотрим, как влияет инициализация")

    if best_eta is None:
        best_eta = ETA_LIST_TANH[0]

    for trial in range(5):
        print(f"\n=== TANH, эксперимент с начальными весами #{trial + 1} ===")
        # переинициализируем seed, чтобы разные веса были
        random.seed(42 + trial * 10)
        w_hidden, w_out, history_sse, epochs_run = train_xor_network(
            activation="tanh",
            eta=best_eta,
            epochs=EPOCHS_MAX,
            alpha=MOMENTUM_ALPHA,
        )
        print(f"Завершено за {epochs_run} эпох, финальная SSE={history_sse[-1]:.6f}")
        print("Веса скрытого слоя:")
        print("  y1:", describe_vector(w_hidden[0]))
        print("  y2:", describe_vector(w_hidden[1]))
        print("Веса выхода:")
        print("  y3:", describe_vector(w_out))

        print_truth_table(w_hidden, w_out, activation="tanh")

        fname = f"xor_tanh_trial_{trial + 1}.png"
        plot_history(history_sse, fname, title=f"XOR tanh, trial #{trial + 1}")

    # ----- Цель 4: пример с логистической функцией -----
    goal_id = 4
    log_goal(goal_id, "XOR с логистической активацией (σ)",
             "Используем классический XOR 0/1, активация logistic")

    for eta in ETA_LIST_LOG:
        print(f"\n--- Эксперимент logistic с η={eta} ---")
        w_hidden, w_out, history_sse, epochs_run = train_xor_network(
            activation="logistic",
            eta=eta,
            epochs=EPOCHS_MAX,
            alpha=MOMENTUM_ALPHA,
        )
        print(f"Завершено за {epochs_run} эпох, финальная SSE={history_sse[-1]:.6f}")
        print("Веса скрытого слоя:")
        print("  y1:", describe_vector(w_hidden[0]))
        print("  y2:", describe_vector(w_hidden[1]))
        print("Веса выхода:")
        print("  y3:", describe_vector(w_out))

        print_truth_table(w_hidden, w_out, activation="logistic")

        fname = f"xor_logistic_eta_{str(eta).replace('.', '_')}.png"
        plot_history(history_sse, fname, title=f"XOR logistic, η={eta}")

    print("\nВсе эксперименты завершены. Графики лежат в папке:", PLOTS_DIR)


if __name__ == "__main__":
    main()
