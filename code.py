import numpy as np
from graph import *

class MonteCarloSLAE:
    """
    Решение системы линейных алгебраических уравнений Ax = f
    методом Монте-Карло (метод Неймана-Улама)
    """
    
    def __init__(self, A, f):
        """
        Инициализация системы
        
        Parameters:
        -----------
        A : numpy.ndarray
            Матрица коэффициентов (n x n)
        f : numpy.ndarray
            Вектор правой части (n,)
        """
        self.A = np.array(A, dtype=float)
        self.f = np.array(f, dtype=float)
        self.n = len(f)
        
        # Проверка размерностей
        assert self.A.shape == (self.n, self.n), "Матрица A должна быть квадратной"
        assert self.f.shape == (self.n,), "Вектор f должен иметь размер n"
        
        # print(f"Система {self.n}x{self.n}:")
        # print("Матрица A:")
        # print(self.A)
        # print(f"\nВектор правой части f: {self.f}")
        # print("-" * 50)
    
    def check_convergence(self):
        """
        Проверка условий сходимости метода Неймана-Улама
        """
        # Спектральный радиус должен быть < 1
        eigenvalues = np.linalg.eigvals(self.A)
        spectral_radius = np.max(np.abs(eigenvalues))
        
        # print("Проверка условий сходимости:")
        # print(f"Спектральный радиус ρ(A) = {spectral_radius:.6f}")
        
        if spectral_radius < 1:
            # print("✓ Условие сходимости ρ(A) < 1 выполнено")
            return True
        else:
            # print("⚠ Спектральный радиус ≥ 1, метод может расходиться")
            # print("  Будем использовать предобусловливание")
            return False
    
    def precondition(self):
        """
        Предобусловливание системы для обеспечения сходимости
        """
        # Разложение A = D - L - U
        D = np.diag(np.diag(self.A))
        L = -np.tril(self.A, -1)
        U = -np.triu(self.A, 1)
        
        # Используем итерационный метод: x = Hx + g
        H = np.linalg.inv(D) @ (L + U)
        g = np.linalg.inv(D) @ self.f
        
        # Проверяем спектральный радиус H
        eigenvalues_H = np.linalg.eigvals(H)
        spectral_radius_H = np.max(np.abs(eigenvalues_H))
        
        # print(f"\nПосле предобусловливания:")
        # print(f"Спектральный радиус ρ(H) = {spectral_radius_H:.6f}")
        
        if spectral_radius_H < 1:
            # print("✓ Теперь условие сходимости выполнено")
            return H, g
        else:
            # Если все еще не сходится, используем параметр релаксации
            # print("Вводим параметр релаксации ω = 0.5")
            omega = 0.5
            H_relaxed = (1 - omega) * np.eye(self.n) + omega * H
            g_relaxed = omega * g
            
            eigenvalues_relaxed = np.linalg.eigvals(H_relaxed)
            spectral_radius_relaxed = np.max(np.abs(eigenvalues_relaxed))
            # print(f"Спектральный радиус после релаксации: {spectral_radius_relaxed:.6f}")
            
            return H_relaxed, g_relaxed
    
    def direct_monte_carlo(self, num_walks=10000, max_steps=100, initial_state=None):
        """
        Прямой метод Монте-Карло (метод Неймана-Улама)
        
        Parameters:
        -----------
        num_walks : int
            Количество случайных блужданий
        max_steps : int
            Максимальная длина блуждания
        initial_state : int or None
            Начальное состояние (компонента вектора решения)
            
        Returns:
        --------
        x_estimate : numpy.ndarray
            Оценка решения
        """
        # print(f"\nПрямой метод Монте-Карло:")
        # print(f"Количество блужданий: {num_walks}")
        # print(f"Максимальная длина блуждания: {max_steps}")
        
        # Проверяем сходимость
        if not self.check_convergence():
            H, g = self.precondition()
        else:
            H = self.A.copy()
            g = self.f.copy()
        
        # Инициализация оценок
        if initial_state is None:
            # Оцениваем все компоненты
            x_estimates = np.zeros(self.n)
            
            for i in range(self.n):
                # Запускаем блуждания из состояния i
                total = 0.0
                
                for walk in range(num_walks):
                    current_state = i
                    weight = 1.0
                    accumulated = 0.0
                    
                    for step in range(max_steps):
                        # Добавляем вклад от текущего состояния
                        accumulated += weight * g[current_state]
                        
                        # Выбираем следующее состояние
                        # Используем вероятности перехода, пропорциональные |H|
                        probs = np.abs(H[current_state, :])
                        probs_sum = np.sum(probs)
                        
                        if probs_sum == 0 or step == max_steps - 1:
                            break
                        
                        # Нормализуем вероятности
                        probs = probs / probs_sum
                        
                        # Выбираем следующее состояние
                        next_state = np.random.choice(self.n, p=probs)
                        
                        # Обновляем вес с учетом знака
                        if H[current_state, next_state] != 0:
                            weight *= H[current_state, next_state] / probs[next_state]
                        else:
                            weight = 0
                            break
                        
                        if weight == 0:
                            break
                        
                        current_state = next_state
                    
                    total += accumulated
                
                x_estimates[i] = total / num_walks
            
            return x_estimates
        
        else:
            # Оцениваем только одну компоненту
            i = initial_state
            total = 0.0
            
            for walk in range(num_walks):
                current_state = i
                weight = 1.0
                accumulated = 0.0
                
                for step in range(max_steps):
                    accumulated += weight * g[current_state]
                    
                    # Выбираем следующее состояние
                    probs = np.abs(H[current_state, :])
                    probs_sum = np.sum(probs)
                    
                    if probs_sum == 0 or step == max_steps - 1:
                        break
                    
                    probs = probs / probs_sum
                    next_state = np.random.choice(self.n, p=probs)
                    
                    if H[current_state, next_state] != 0:
                        weight *= H[current_state, next_state] / probs[next_state]
                    else:
                        weight = 0
                        break
                    
                    if weight == 0:
                        break
                    
                    current_state = next_state
                
                total += accumulated
            
            return total / num_walks
    
    def solve_exact(self):
        """Точное решение для сравнения"""
        return np.linalg.solve(self.A, self.f)
    


# Основная программа
if __name__ == "__main__":
    # Данная система
    A = np.array([
        [0.7, -0.2, 0.3],
        [0.4, 1.3, 0.1],
        [0.2, 0.1, 1.1]
    ], dtype=float)
    
    f = np.array([3.0, 1.0, 1.0], dtype=float)
    
    # Решаем систему
    solver = MonteCarloSLAE(A, f)
    direct_result = solver.direct_monte_carlo(num_walks=10000, max_steps=50)

    print(direct_result)
    print(solver.solve_exact())

    arr1 = []
    arr2 = []
    arr3 = []

    for i in [pow(10, j) for j in range(1, 5)]:
        for j in [pow(2, q) for q in range(1, 6)]:
            w = solver.direct_monte_carlo(num_walks=i, max_steps=j)
            arr1.append(w[0])
            arr2.append(w[1])
            arr3.append(w[2])
        generate_graph(f'1_Монте_карло_для_{i}_цепей', arr1)
        generate_graph(f'2_Монте_карло_для_{i}_цепей', arr2)
        generate_graph(f'3_Монте_карло_для_{i}_цепей', arr3)
        arr1 = []
        arr2 = []
        arr3 = []
