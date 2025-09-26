import math
import os
import random
from typing import List, Tuple

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

# Цель
# 1) Самостоятельно построить итерационный процесс для обучения нейронной сети с функцией AND(И). Повторить процесс обучения сети при различных значениях параметра η-нормы обучения. Выбрать оптимальное значение.
# 2) Построить графики значений невязки в зависимости от числа итераций процесса. Выбрать оптимальное число итераций.
# 3) Повторить процесс обучения сети при различных значениях начальных значениях весов.
# 4) Построить пример итерационного процесса для функции ИЛИ.
# 5) Построить пример построения итерационного процесса для функции ИЛИ на основе других передаточных функций, например логистической или тригонометрического тангенса.
# 6) Построить пример итерационного процесса для функции парной регрессии.

random.seed(42)

HEADLESS = os.environ.get("MPLBACKEND", "").lower() == "agg"
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Параметры (можешь менять)
EPOCHS_SIGN = 30
EPOCHS_SMOOTH = 3000
EPOCHS_REGR = 3000

ETA_SIGN = 0.2
ETA_TANH = 0.05
ETA_LOGISTIC = 0.05
ETA_REGR = 0.01

TARGET_EPS = 1e-5

# Датасеты (x3 == bias)
AND_DATA = [
    ([-1, -1, 1], -1),
    ([-1, +1, 1], -1),
    ([+1, -1, 1], -1),
    ([+1, +1, 1], +1),
]
OR_DATA = [
    ([-1, -1, 1], -1),
    ([-1, +1, 1], +1),
    ([+1, -1, 1], +1),
    ([+1, +1, 1], +1),
]

# ---- активации ----
def sign(x: float) -> int:
    return +1 if x >= 0 else -1

def logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def logistic_to_pm1(y_hat_01: float) -> int:
    return +1 if y_hat_01 >= 0.5 else -1

def d_logistic(x: float) -> float:
    s = logistic(x)
    return s * (1 - s)

def tanh(x: float) -> float:
    return math.tanh(x)

def d_tanh(x: float) -> float:
    t = math.tanh(x)
    return 1.0 - t*t

def dot(w: List[float], x: List[float]) -> float:
    return sum(wi*xi for wi, xi in zip(w, x))

# ---- небольшие утилиты логирования ----
def log_goal(goal_id: int, title: str, extra: str = ""):
    print("\n" + "="*60)
    print(f"ДЕЛАЕМ ЦЕЛЬ #{goal_id}: {title}")
    if extra:
        print(extra)
    print("="*60)

def describe_weights(w: List[float]) -> str:
    return "[" + ", ".join(f"{v:.4f}" for v in w) + "]"

# ---- обучение (модифицированные — принимают начальные веса опционально и возвращают причину остановки) ----
def train_perceptron_sign(data: List[Tuple[List[int], int]], eta=ETA_SIGN, epochs=EPOCHS_SIGN, init_w: List[float] = None):
    # инициализация
    if init_w is None:
        w = [random.uniform(-1, 1) for _ in range(3)]
    else:
        w = list(init_w)
    history = []
    reason = "max_epochs"
    for ep in range(epochs):
        sse = 0.0
        for x, y_true in data:
            net = dot(w, x)
            y_pred = sign(net)
            delta = y_true - y_pred
            sse += (delta**2)
            for i in range(len(w)):
                w[i] += eta * delta * x[i]
        history.append(sse)
        if sse <= TARGET_EPS:
            reason = "target_reached"
            break
    return w, history, ep+1, reason

def train_perceptron_tanh(data: List[Tuple[List[int], int]], eta=ETA_TANH, epochs=EPOCHS_SMOOTH, init_w: List[float] = None):
    if init_w is None:
        w = [random.uniform(-1, 1) for _ in range(3)]
    else:
        w = list(init_w)
    history = []
    reason = "max_epochs"
    for ep in range(epochs):
        sse = 0.0
        for x, y_true in data:
            net = dot(w, x)
            y_hat = tanh(net)
            delta = (y_hat - y_true)
            sse += delta**2
            grad_common = delta * d_tanh(net)
            for i in range(len(w)):
                w[i] -= eta * grad_common * x[i]
        history.append(sse)
        if sse <= TARGET_EPS:
            reason = "target_reached"
            break
    return w, history, ep+1, reason

def pm1_to_01(y_pm1: int) -> int:
    return 1 if y_pm1 == +1 else 0

def train_perceptron_logistic(data_pm1: List[Tuple[List[int], int]], eta=ETA_LOGISTIC, epochs=EPOCHS_SMOOTH, init_w: List[float] = None):
    data = [(x, pm1_to_01(y)) for (x, y) in data_pm1]
    if init_w is None:
        w = [random.uniform(-1, 1) for _ in range(3)]
    else:
        w = list(init_w)
    history = []
    reason = "max_epochs"
    for ep in range(epochs):
        sse = 0.0
        for x, y_true in data:
            net = dot(w, x)
            y_hat = logistic(net)
            delta = (y_hat - y_true)
            sse += (delta**2)
            grad_common = delta * d_logistic(net)
            for i in range(len(w)):
                w[i] -= eta * grad_common * x[i]
        history.append(sse)
        if sse <= TARGET_EPS:
            reason = "target_reached"
            break
    return w, history, ep+1, reason

def train_linear_regression_gd(xy: List[Tuple[List[float], float]], eta=ETA_REGR, epochs=EPOCHS_REGR, init_w: List[float] = None):
    if init_w is None:
        w = [random.uniform(-1, 1) for _ in range(3)]
    else:
        w = list(init_w)
    history = []
    reason = "max_epochs"
    n = len(xy)
    for ep in range(epochs):
        sse = 0.0
        g = [0.0, 0.0, 0.0]
        for x, y in xy:
            y_hat = dot(w, x)
            delta = (y_hat - y)
            sse += delta**2
            for i in range(3):
                g[i] += delta * x[i]
        for i in range(3):
            w[i] -= eta * (g[i] / n)
        history.append(sse / n)
        if sse / n <= TARGET_EPS:
            reason = "target_reached"
            break
    return w, history, ep+1, reason

# ---- отображение результатов и сохранение графиков с пометкой цели ----
def print_results(title: str, w: List[float], data: List[Tuple[List[int], int]], activation_name: str, logistic_mode=False):
    print(f"\n-- {title} --")
    print("Веса:", describe_weights(w))
    correct = 0
    for x, y_true in data:
        net = dot(w, x)
        if logistic_mode:
            y_hat_prob = logistic(net)
            y_pred = logistic_to_pm1(y_hat_prob)
            print(f"x={x} | net={net:.4f} | σ(net)={y_hat_prob:.4f} | pred={y_pred:>2} | true={y_true:>2}")
            correct += int(y_pred == y_true)
        else:
            if activation_name == "sign":
                y_pred = sign(net)
                print(f"x={x} | net={net:.4f} | pred={y_pred:>2} | true={y_true:>2}")
                correct += int(y_pred == y_true)
            elif activation_name == "tanh":
                y_hat = tanh(net)
                y_pred = +1 if y_hat >= 0 else -1
                print(f"x={x} | net={net:.4f} | tanh={y_hat: .4f} | pred={y_pred:>2} | true={y_true:>2}")
                correct += int(y_pred == y_true)
            else:
                raise ValueError("Unknown activation_name")
    print(f"Точность: {correct}/{len(data)}")

def plot_and_save(history: List[float], goal_id: int, name: str, ylabel="SSE/MSE"):
    if not HAS_MPL:
        print(f"(matplotlib не найден — график {name} проигнорирован)")
        return
    plt.figure()
    plt.plot(list(range(1, len(history)+1)), history)
    plt.xlabel("Эпоха")
    plt.ylabel(ylabel)
    plt.title(f"Цель#{goal_id}: {name}")
    plt.grid(True)
    safe = f"goal{goal_id}_{name.lower().replace(' ', '_')}.png"
    out = os.path.join(PLOTS_DIR, safe)
    if HEADLESS:
        plt.savefig(out, dpi=150, bbox_inches="tight")
    else:
        plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[saved] {out} (эпох: {len(history)})")

# ---- main: связка целей с логами ----
def main():
    # AND — sign с различными η + графики невязки
    # 1) Самостоятельно построить итерационный процесс для обучения нейронной сети с функцией AND(И). Повторить процесс обучения сети при различных значениях параметра η-нормы обучения. Выбрать оптимальное значение.
    # 2) Построить графики значений невязки в зависимости от числа итераций процесса. Выбрать оптимальное число итераций.
    goal_id = 1
    log_goal(goal_id, "AND — sign (правило Видроу–Хоффа) с различными η + графики невязки", f"max_epochs={EPOCHS_SIGN}, dataset=AND")
    
    eta_values = [0.1, 0.2, 0.3, 0.5, 1.0]
    best_eta = None
    best_epochs = float('inf')
    
    for eta in eta_values:
        print(f"\n--- Эксперимент с η={eta} ---")
        init_w = [random.uniform(-1, 1) for _ in range(3)]
        print(f"начальные веса: {describe_weights(init_w)}")
        w_and_sign, h_and_sign, epochs_run, reason = train_perceptron_sign(AND_DATA, eta=eta, epochs=EPOCHS_SIGN, init_w=init_w)
        print(f"Завершено за {epochs_run} эпох, причина: {reason}")
        print_results(f"AND — sign (η={eta})", w_and_sign, AND_DATA, activation_name="sign")
        plot_and_save(h_and_sign, goal_id, f"AND sign eta{eta}")
        
        if epochs_run < best_epochs:
            best_epochs = epochs_run
            best_eta = eta
    
    print(f"\n=== РЕЗУЛЬТАТ ЦЕЛЕЙ 1-2 ===")
    print(f"Оптимальное η: {best_eta} (сходится за {best_epochs} эпох)")
    print(f"Графики невязки построены для всех η, оптимальное число итераций: {best_epochs}")

    # Цель 3: Различные начальные веса для AND
    goal_id = 3
    log_goal(goal_id, "AND с различными начальными весами", f"η={best_eta}, max_epochs={EPOCHS_SIGN}, dataset=AND")
    
    for trial in range(5):
        init_w = [random.uniform(-1, 1) for _ in range(3)]
        print(f"\n--- Эксперимент {trial+1} ---")
        print(f"начальные веса: {describe_weights(init_w)}")
        w_and_sign, h_and_sign, epochs_run, reason = train_perceptron_sign(AND_DATA, eta=best_eta, epochs=EPOCHS_SIGN, init_w=init_w)
        print(f"Завершено за {epochs_run} эпох, причина: {reason}")
        print_results(f"AND — sign (trial {trial+1})", w_and_sign, AND_DATA, activation_name="sign")
        plot_and_save(h_and_sign, goal_id, f"AND sign trial{trial+1}")

    # Цель 4: OR — sign
    goal_id = 4
    log_goal(goal_id, "OR — sign (правило Видроу–Хоффа)", f"η={ETA_SIGN}, max_epochs={EPOCHS_SIGN}, dataset=OR")
    init_w = [random.uniform(-1, 1) for _ in range(3)]
    print(f"начальные веса: {describe_weights(init_w)}")
    w_or_sign, h_or_sign, epochs_run, reason = train_perceptron_sign(OR_DATA, eta=ETA_SIGN, epochs=EPOCHS_SIGN, init_w=init_w)
    print(f"Завершено за {epochs_run} эпох, причина: {reason}")
    print_results("OR — sign", w_or_sign, OR_DATA, activation_name="sign")
    plot_and_save(h_or_sign, goal_id, "OR sign")

    # Цель 5: OR с другими передаточными функциями (tanh и logistic)
    goal_id = 5
    log_goal(goal_id, "OR с tanh и logistic передаточными функциями", f"η={ETA_TANH}/{ETA_LOGISTIC}, max_epochs={EPOCHS_SMOOTH}")
    
    # OR с tanh
    init_w = [random.uniform(-1, 1) for _ in range(3)]
    print(f"OR tanh: начальные веса: {describe_weights(init_w)}")
    w_or_tanh, h_or_tanh, epochs_run, reason = train_perceptron_tanh(OR_DATA, eta=ETA_TANH, epochs=EPOCHS_SMOOTH, init_w=init_w)
    print(f"OR tanh: завершено за {epochs_run} эпох, причина: {reason}")
    print_results("OR — tanh", w_or_tanh, OR_DATA, activation_name="tanh")
    plot_and_save(h_or_tanh, goal_id, "OR tanh")

    # OR с logistic
    init_w = [random.uniform(-1, 1) for _ in range(3)]
    print(f"OR logistic: начальные веса: {describe_weights(init_w)}")
    w_or_log, h_or_log, epochs_run, reason = train_perceptron_logistic(OR_DATA, eta=ETA_LOGISTIC, epochs=EPOCHS_SMOOTH, init_w=init_w)
    print(f"OR logistic: завершено за {epochs_run} эпох, причина: {reason}")
    print_results("OR — logistic", w_or_log, OR_DATA, activation_name="logistic", logistic_mode=True)
    plot_and_save(h_or_log, goal_id, "OR logistic")

    # Цель 6: Парная регрессия (y = a*x1 + b*x2 + c)
    goal_id = 6
    log_goal(goal_id, "Парная регрессия y = a*x1 + b*x2 + c (градиентный спуск)", f"η={ETA_REGR}, max_epochs={EPOCHS_REGR}")
    true_w = [2.0, -3.0, 0.5]
    XY = []
    for _ in range(200):
        x1 = random.uniform(-2, 2)
        x2 = random.uniform(-2, 2)
        y = true_w[0]*x1 + true_w[1]*x2 + true_w[2] + random.gauss(0, 0.1)
        XY.append(([x1, x2, 1.0], y))
    init_w = [random.uniform(-1, 1) for _ in range(3)]
    print(f"начальные веса: {describe_weights(init_w)}")
    w_regr, h_regr, epochs_run, reason = train_linear_regression_gd(XY, eta=ETA_REGR, epochs=EPOCHS_REGR, init_w=init_w)
    print(f"Регрессия: завершено за {epochs_run} эпох, причина: {reason}")
    print("\n== Парная регрессия (градиентный спуск) ==")
    print("Истинные   [a,    b,    c]:", [round(v,3) for v in true_w])
    print("Оценённые  [a,    b,    c]:", [round(v,3) for v in w_regr])
    plot_and_save(h_regr, goal_id, "Regression MSE", ylabel="MSE")

    print("\nВсе цели завершены. Графики и логи сохранены/выведены.")

if __name__ == "__main__":
    main()
