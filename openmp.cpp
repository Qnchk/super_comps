#include <iostream>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>
#include <chrono>
#include <omp.h>


// задаем прямоугольник содержащий нашу область
const double A1 = -4, B1 = 4; // интервал по х
const double A2 = -1, B2 = 6; // интервал по y 


// Размер сетки можно задать при компиляции: -DGRID_M=40 -DGRID_N=40.
// Без этих параметров используется сетка 20 x 20.
#ifndef GRID_M
#define GRID_M 20
#endif
#ifndef GRID_N
#define GRID_N 20
#endif

const int N = GRID_N, M = GRID_M;
static_assert(M >= 2 && N >= 2, "Grid sizes must be at least 2");

const double h1 = (B1 - A1)/M, h2 = (B2 - A2)/N; 
const double h = std::max(h1, h2);
const double eps = h * h;



bool inside(double x, double y) 
{
    return x * x + (y - 2) * (y - 2) < 9 && x * x + (y + 2) * (y + 2) > 9;
}

double phi(double x, double y)
{
    return std::sin(x+y);
}


double get_x(int i){
    return A1 + i * h1;
}

double get_y(int j){
    return A2 + j * h2;
}


double S_i_j(int i, int j)
{
    // Допуск для ошибок округления в подкоренных выражениях.
    const double tolerance = 1e-10;
    double x_i = get_x(i);
    double y_j = get_y(j);
    double x_minus = x_i - h1/2, x_plus = x_i + h1/2;
    double y_minus = y_j - h2/2, y_plus = y_j + h2/2;

    // найдем точки пересечения
    std::vector<std::pair<double, double>> dots; 
    for (int c : {-2, 2}) {
        // вертикальные точки пересечения
        for (double a: {x_minus, x_plus})
        {
            double value = 9 - a*a;
            if (value >= -tolerance)
            {
                double y1 = c + sqrt(std::max(0.0, value));
                double y2 = c - sqrt(std::max(0.0, value));
                // Для верхней окружности точка должна быть вне нижнего круга,
                // для нижней — внутри верхнего. Границу тоже учитываем.
                if (y_minus <= y1 && y1 <= y_plus && ((c == 2 && a*a + (y1+2)*(y1+2) >= 9) || (c == -2 && a*a + (y1-2)*(y1-2) <= 9)))
                    dots.push_back({a, y1});
                if (y_minus <= y2 && y2 <= y_plus && ((c == 2 && a*a + (y2+2)*(y2+2) >= 9) || (c == -2 && a*a + (y2-2)*(y2-2) <= 9)))
                    dots.push_back({a, y2});
            }
        }
        //горизонтальные точки пересечения
        for (double b: {y_minus, y_plus})
        {
            double value = 9 - (b-c) * (b-c);
            if (value >= -tolerance)
            {
                double x1 = sqrt(std::max(0.0, value));
                double x2 = -sqrt(std::max(0.0, value));
                if (x_minus <= x1 && x1 <= x_plus &&((c == 2 && x1*x1 + (b+2)*(b+2) >= 9) || (c == -2 && x1*x1 + (b-2)*(b-2) <= 9)))
                    dots.push_back({x1, b});
                if (x_minus <= x2 && x2 <= x_plus && ((c == 2 && x2*x2 + (b+2)*(b+2) >= 9) || (c == -2 && x2*x2 + (b-2)*(b-2) <= 9)))
                    dots.push_back({x2, b});
            }
        }
    }

    // вершины ячейки
    if (inside(x_minus, y_minus)) dots.push_back({x_minus, y_minus});
    if (inside(x_minus, y_plus)) dots.push_back({x_minus, y_plus});
    if (inside(x_plus, y_minus)) dots.push_back({x_plus, y_minus});
    if (inside(x_plus, y_plus)) dots.push_back({x_plus, y_plus});


    // точки пересечения двух дуг
    if  (x_minus <= -sqrt(5) &&  -sqrt(5) <= x_plus && y_minus <= 0 && 0 <= y_plus) dots.push_back({-sqrt(5), 0});
    if  (x_minus <= sqrt(5) &&  sqrt(5) <= x_plus && y_minus <= 0 && 0 <= y_plus) dots.push_back({sqrt(5), 0});
    // Уберем повторяющиеся точки, оставляя первое вхождение.
    
    std::vector<std::pair<double, double>> unique_dots;
    for (std::pair<double, double> point : dots)
    {
        bool repeated = false;
        for (std::pair<double, double> saved : unique_dots)
        {
            if (std::abs(point.first - saved.first) < 1e-10 &&
                std::abs(point.second - saved.second) < 1e-10)
            {
                repeated = true;
                break;
            }
        }
        if (!repeated) unique_dots.push_back(point);
    }
    dots = unique_dots;

    if (dots.size() >= 3)
    {
        // Средняя точка, относительно которой считаем углы.
        double x_center = 0, y_center = 0;
        int count = (int)dots.size();
        for (std::pair<double, double> point : dots)
        {
            x_center += point.first;
            y_center += point.second;
        }
        x_center /= count;
        y_center /= count;

        // Упорядочиваем вершины по возрастанию угла.
        for (int k = 0; k < count; k++)
        {
            for (int l = k + 1; l < count; l++)
            {
                double angle1 = std::atan2(dots[k].second - y_center, dots[k].first - x_center);
                double angle2 = std::atan2(dots[l].second - y_center, dots[l].first - x_center);
                if (angle1 > angle2) std::swap(dots[k], dots[l]);
            }
        }

        double S = 0;

        for (int k=0; k<count; k++)
        {
            double x_k = dots[k].first, y_k = dots[k].second;
            double x_k1, y_k1;

            if (k == (count-1)) {
                x_k1 = dots[0].first, y_k1 = dots[0].second;
            }
            else {
                x_k1 = dots[k+1].first, y_k1 = dots[k+1].second;
            }
            S += x_k * y_k1 - x_k1 * y_k;
        }
        return 0.5 * std::abs(S);
    }
    else return 0;
}

double theta_i_j(int i, int j)
{
    return std::min(1.0, std::max(0.0,S_i_j(i, j)/(h1*h2)));
}

double Q_i_j(int i, int j)
{
    return (1 - theta_i_j(i, j)) / (eps * eps);
}

double F_i_j(int i, int j)
{
    return theta_i_j(i, j);
}

double d_i_j(int i, int j)
{
    return 2/(h1*h1) + 2/(h2*h2) + Q_i_j(i,j);
}

double B_i_j(int i, int j)
{
    double base = F_i_j(i, j) + Q_i_j(i,j) * phi(get_x(i), get_y(j));
    if (i == 1) base += phi(A1,get_y(j))/(h1*h1);
    if (i == (M-1)) base += phi(B1,get_y(j))/(h1*h1);
    if (j == 1) base += phi(get_x(i),A2)/(h2*h2);
    if (j == (N-1)) base += phi(get_x(i),B2)/(h2*h2);
    return base;
}

// Применение оператора A к массиву u.
// Граничные значения u равны нулю: их вклад уже перенесен в B.
std::vector<double> apply_A(const std::vector<double>& u, const std::vector<double>& d)
{
    std::vector<double> Au((M + 1) * (N + 1), 0.0);
    // Потоки записывают результаты в разные узлы массива Au.
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; i++)
    {
        for (int j = 1; j < N; j++)
        {
            int k = i * (N + 1) + j;
            Au[k] = d[k] * u[k] - (u[k - (N + 1)] + u[k + (N + 1)]) / (h1 * h1) - (u[k - 1] + u[k + 1]) / (h2 * h2);
        }
    }
    return Au;
}

double scalar(const std::vector<double>& a, const std::vector<double>& b)
{
    double result = 0;
    // У каждого потока своя сумма; затем OpenMP складывает суммы.
    #pragma omp parallel for collapse(2) reduction(+:result)
    for (int i = 1; i < M; i++)
    {
        for (int j = 1; j < N; j++)
        {
            int k = i * (N + 1) + j;
            result += a[k]*b[k];
        }
    }
    return h1*h2*result;
}

// Возвращает решение. При ошибке возвращает пустой массив.
std::vector<double> conjugate_gradient(const std::vector<double>& d,
                                      const std::vector<double>& B, double delta)
{
    // Измеряем подготовку рабочих массивов и итерации.
    std::chrono::steady_clock::time_point time_start = std::chrono::steady_clock::now();

    // Начальное состояние метода сопряженных градиентов.
    std::vector<double> w((M + 1) * (N + 1), 0.0);
    std::vector<double> r((M + 1) * (N + 1), 0.0);
    std::vector<double> z((M + 1) * (N + 1), 0.0);
    std::vector<double> p((M + 1) * (N + 1), 0.0);
    // При w = 0 начальная невязка r = B - Aw равна B.
    r = B;
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; i++)
    {
        for (int j = 1; j < N; j++)
        {
            int k = i * (N + 1) + j;
            z[k] = r[k] / d[k];
            p[k] = z[k];
        }
    }
    double rho = scalar(r, z);
    int iterations = 0;
    int max_iterations = (M - 1) * (N - 1);
    double step_norm = 0;
    bool converged = rho == 0;
    // Первая и последующие итерации используют одну и ту же формулу шага.
    while (iterations < max_iterations && !converged)
    {
        std::vector<double> Ap = apply_A(p, d);
        double pAp = scalar(Ap, p);
        double alpha = rho / pAp;
        step_norm = std::abs(alpha) * std::sqrt(scalar(p, p));
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; i++)
        {
            for (int j = 1; j < N; j++)
            {
                int k = i * (N + 1) + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / d[k];
            }
        }
        iterations++;
        double rho_new = scalar(r, z);
        converged = step_norm < delta || rho_new == 0;
        if (converged) break;

        // Новое направление поиска p = z + beta * p.
        double beta = rho_new / rho;
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < M; i++)
        {
            for (int j = 1; j < N; j++)
            {
                int k = i * (N + 1) + j;
                p[k] = z[k] + beta * p[k];
            }
        }
        rho = rho_new;
    }

    std::chrono::steady_clock::time_point time_end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(time_end - time_start).count();
    std::cout << "time=" << seconds << '\n';
    std::cout << "iterations=" << iterations << " max_iterations=" << max_iterations
              << " step_norm=" << step_norm << " converged=" << converged << '\n';
    return w;
}

int main()
{
    // Узнаем фактическое число потоков, используемых OpenMP.
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    std::cout << "M=" << M << " N=" << N << " threads=" << threads << '\n';
    std::vector<double> d((M + 1) * (N + 1), 0.0f);
    std::vector<double> B((M + 1) * (N + 1), 0.0f);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; ++i)
    {
        for (int j = 1; j < N; ++j)
        {
            int k = i * (N + 1) + j;
            d[k] = d_i_j(i, j);
            B[k] = B_i_j(i, j);
        }
    }
    std::vector<double> w = conjugate_gradient(d, B, 1e-8);
    if (w.empty()) return 1;


    // Проверяем результат: заново вычисляем невязку B - Aw.
    // Эта проверка не меняет критерий остановки по норме шага.
    std::vector<double> Aw = apply_A(w, d);
    std::vector<double> true_r((M + 1) * (N + 1), 0.0);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i < M; i++)
    {
        for (int j = 1; j < N; j++)
        {
            int k = i * (N + 1) + j;
            true_r[k] = B[k] - Aw[k];
        }
    }
    double residual_norm = std::sqrt(scalar(true_r, true_r));
    double B_norm = std::sqrt(scalar(B, B));
    double relative_residual = residual_norm;
    if (B_norm > 0) relative_residual = residual_norm / B_norm;

    int k = (M / 2) * (N + 1) + N / 2;
    std::cout << "w=" << w[k] << '\n';
    std::cout << "relative_residual=" << relative_residual << '\n';
    return 0;
}
