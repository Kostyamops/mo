from dataclasses import dataclass

import sympy as sp

EPS = 1e-8
X = sp.symbols("x y z", real=True)
(lam,) = sp.symbols("lambda_1:2", real=True)
A = sp.symbols("t", real=True)
F = X[0] ** 2 + 2 * X[1] ** 2 + 3 * X[2] ** 2
H = (sum(X) - 6,)


@dataclass(frozen=True)
class Candidate:
    point: tuple
    multipliers: tuple
    residuals: tuple
    value: sp.Expr
    feasible: bool


def solve_lagrange():
    # Шаг 1) Строим лагранжиан
    lagrangian = F + lam * H[0]
    equations = tuple(sp.diff(lagrangian, x) for x in X) + H
    solutions = sp.solve(equations, (*X, lam), dict=True)
    # Шаг 2) Проверяем ранг
    jacobian = sp.Matrix(H).jacobian(X)
    if jacobian.free_symbols or jacobian.rank() != len(H):
        raise ValueError("Регулярность не доказана: нужно исследовать особые точки.")
    # Шаг 3) Проверяем кандидатов
    candidates = []
    for solution in solutions:
        values = tuple(sp.simplify(solution[s]) for s in (*X, lam))
        if not all(v.is_real is True for v in values):
            continue
        point, multipliers = values[:len(X)], values[len(X):]
        subst = dict(zip(X, point))
        residuals = tuple(sp.simplify(eq.subs(subst)) for eq in H)
        feasible = all(abs(float(v)) <= EPS for v in residuals)
        candidates.append(Candidate(point, multipliers, residuals,
                                    sp.simplify(F.subs(subst)), feasible))
    return lagrangian, equations, jacobian, candidates


def certify(candidates):
    feasible = [c for c in candidates if c.feasible]
    if len(feasible) != 1:
        raise ValueError("Ожидался один допустимый кандидат. Сертификат не построен.")
    best = feasible[0]
    hessian = sp.hessian(F, X)
    delta = sp.Matrix([v - w for v, w in zip(X, best.point)])
    quadratic = (delta.T * hessian * delta)[0] / 2
    exact_identity = sp.expand(F - best.value - quadratic
                               + best.multipliers[0] * H[0]) == 0
    if not exact_identity or hessian.is_positive_definite is not True:
        raise ValueError("Строгий глобальный минимум не сертифицирован.")
    # Проверка максимума
    direction = (1, -1, 0)
    ray = dict(zip(X, [v + A * d for v, d in zip(best.point, direction)]))
    profile = sp.factor(F.subs(ray, simultaneous=True))
    if (any(sp.expand(h.subs(ray, simultaneous=True)) != 0 for h in H)
            or sp.limit(profile, A, sp.oo) != sp.oo):
        raise ValueError("Отсутствие максимума не сертифицировано.")
    return best, quadratic, direction, profile


def main():
    lagrangian, equations, jacobian, candidates = solve_lagrange()
    print("Целевая функция:", F)
    print("Ограничения:", *(f"{h} = 0" for h in H))
    print("Функция Лагранжа:", lagrangian)
    print(f"Якобиан: {jacobian}, ранг {jacobian.rank()}, особых точек нет")
    print("Уравнения стационарности:")
    for eq in equations:
        print(f"  {eq} = 0")
    for number, item in enumerate(candidates, 1):
        print(f"Кандидат {number}:")
        print("  точка:", item.point)
        print("  множители:", item.multipliers)
        print("  значение функции:", item.value)
        print("  невязки ограничений:", item.residuals)
        print("  допустимость:", "да" if item.feasible else "нет")
    best, quadratic, direction, profile = certify(candidates)
    print("Итог:")
    print(f"  глобальный минимум: {best.point}, f = {best.value}")
    print(f"  основание: на плоскости f - f* = {quadratic}")
    print("  глобальный максимум: не существует")
    print(f"  основание: вдоль x* + t{direction} получаем f = {sp.expand(profile)} → +∞")


if __name__ == "__main__":
    main()
