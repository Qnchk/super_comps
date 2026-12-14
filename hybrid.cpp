#include <iostream>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>
#include <mpi.h>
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

// Собственные узлы имеют индексы 1..n_x, 1..n_y.
// В каждом направлении есть ещё два слоя для соседних значений.
struct Block
{
    MPI_Comm comm; 
    MPI_Datatype column; 
    
    int rank; 
    int first_i, first_j;
    int nx, ny, stride;
    int left, right, bottom, top;
};

bool choose_grid(int processes, int dims[2])
{
    for (int px = 1; px <= processes; px++)
    {
        if (processes % px != 0) continue;
        int py = processes / px;
        if (px > M - 1 || py > N - 1) continue;

        // В геометрическом домене число узлов равно числу интервалов плюс один.
        // Узел на общей границе входит в оба домена, но вычисляет его один процесс.
        int min_x = M / px + 1;
        int max_x = M / px + (M % px != 0) + 1;
        int min_y = N / py + 1;
        int max_y = N / py + (N % py != 0) + 1;
        if (2 * min_x < max_y || max_x > 2 * min_y) continue;

        dims[0] = px;
        dims[1] = py;
        return true;
    }
    return false;
}

// Делим внутренние узлы. Первые n % parts частей получают на один узел больше.
void split(int n, int parts, int coord, int& first, int& count)
{
    int base = n / parts;
    int remainder = n % parts;
    count = base + (coord < remainder);
    first = 1 + coord * base + std::min(coord, remainder);
}

void exchange(std::vector<double>& u, const Block& block)
{
    int nx = block.nx, ny = block.ny, stride = block.stride;

    // При фиксированном i значения по j лежат подряд.
    MPI_Sendrecv(&u[stride + 1], ny, MPI_DOUBLE, block.left, 0,
                 &u[(nx + 1) * stride + 1], ny, MPI_DOUBLE, block.right, 0,
                 block.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&u[nx * stride + 1], ny, MPI_DOUBLE, block.right, 1,
                 &u[1], ny, MPI_DOUBLE, block.left, 1,
                 block.comm, MPI_STATUS_IGNORE);

    // При фиксированном j значения по i лежат с шагом stride.
    MPI_Sendrecv(&u[stride + 1], 1, block.column, block.bottom, 2,
                 &u[stride + ny + 1], 1, block.column, block.top, 2,
                 block.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&u[stride + ny], 1, block.column, block.top, 3,
                 &u[stride], 1, block.column, block.bottom, 3,
                 block.comm, MPI_STATUS_IGNORE);
}

std::vector<double> apply_A(std::vector<double>& u, const std::vector<double>& d,
                            const Block& block)
{
    // На внешней границе обмена нет (MPI_PROC_NULL), там остаются нули.
    // Значения phi с этой границы уже учтены в B.
    exchange(u, block);
    std::vector<double> Au(u.size(), 0.0);
    int stride = block.stride;
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= block.nx; i++)
    {
        for (int j = 1; j <= block.ny; j++)
        {
            int k = i * stride + j;
            Au[k] = d[k] * u[k] - (u[k - stride] + u[k + stride]) / (h1*h1) - (u[k - 1] + u[k + 1]) / (h2*h2);
        }
    }
    return Au;
}

double scalar(const std::vector<double>& a, const std::vector<double>& b,
              const Block& block)
{
    double local = 0, result = 0;
    // Потоки складывают вклад блока, затем MPI складывает вклады процессов.
    #pragma omp parallel for collapse(2) reduction(+:local)
    for (int i = 1; i <= block.nx; i++)
    {
        for (int j = 1; j <= block.ny; j++)
        {
            int k = i * block.stride + j;
            local += a[k] * b[k];
        }
    }
    MPI_Allreduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, block.comm);
    return h1*h2*result;
}

std::vector<double> conjugate_gradient(const std::vector<double>& d,
                                      const std::vector<double>& B, double delta,
                                      const Block& block)
{
    MPI_Barrier(block.comm);
    double time_start = MPI_Wtime();

    std::vector<double> w(B.size(), 0.0);
    std::vector<double> r = B;
    std::vector<double> z(B.size(), 0.0);
    std::vector<double> p(B.size(), 0.0);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= block.nx; i++)
    {
        for (int j = 1; j <= block.ny; j++)
        {
            int k = i * block.stride + j;
            z[k] = r[k] / d[k];
            p[k] = z[k];
        }
    }

    double rho = scalar(r, z, block);
    int iterations = 0;
    int max_iterations = (M - 1) * (N - 1);
    double step_norm = 0;
    bool converged = rho == 0;

    while (iterations < max_iterations && !converged)
    {
        std::vector<double> Ap = apply_A(p, d, block);
        double pAp = scalar(Ap, p, block);
        double alpha = rho / pAp;
        step_norm = std::abs(alpha) * std::sqrt(scalar(p, p, block));

        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= block.nx; i++)
        {
            for (int j = 1; j <= block.ny; j++)
            {
                int k = i * block.stride + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / d[k];
            }
        }

        iterations++;
        double rho_new = scalar(r, z, block);
        converged = step_norm < delta || rho_new == 0;
        if (converged) break;

        double beta = rho_new / rho;
        #pragma omp parallel for collapse(2)
        for (int i = 1; i <= block.nx; i++)
        {
            for (int j = 1; j <= block.ny; j++)
            {
                int k = i * block.stride + j;
                p[k] = z[k] + beta * p[k];
            }
        }
        rho = rho_new;
    }

    double local_time = MPI_Wtime() - time_start;
    double seconds = 0;
    MPI_Reduce(&local_time, &seconds, 1, MPI_DOUBLE, MPI_MAX, 0, block.comm);

    if (block.rank == 0)
    {
        std::cout << "time=" << seconds << '\n';
        std::cout << "iterations=" << iterations << " max_iterations=" << max_iterations
                  << " step_norm=" << step_norm << " converged=" << converged << '\n';
    }
    return w;
}

int main(int argc, char** argv)
{
    // Вызовы MPI делает только главный поток каждого процесса.
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    if (provided < MPI_THREAD_FUNNELED)
    {
        if (rank == 0) std::cerr << "MPI_THREAD_FUNNELED is not supported\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int dims[2];
    if (!choose_grid(processes, dims))
    {
        if (rank == 0)
            std::cerr << "No suitable domain grid for M=" << M << " N=" << N
                      << " processes=" << processes << '\n';
        MPI_Finalize();
        return 1;
    }

    Block block;
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &block.comm);
    MPI_Comm_rank(block.comm, &block.rank);
    int coords[2];
    MPI_Cart_coords(block.comm, block.rank, 2, coords);
    MPI_Cart_shift(block.comm, 0, 1, &block.left, &block.right);
    MPI_Cart_shift(block.comm, 1, 1, &block.bottom, &block.top);

    split(M - 1, dims[0], coords[0], block.first_i, block.nx);
    split(N - 1, dims[1], coords[1], block.first_j, block.ny);
    block.stride = block.ny + 2;
    MPI_Type_vector(block.nx, 1, block.stride, MPI_DOUBLE, &block.column);
    MPI_Type_commit(&block.column);

    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }

    // Проверяем размер команды на всех процессах, вне замера времени.
    int min_threads, max_threads;
    MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, block.comm);
    MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, block.comm);
    if (block.rank == 0)
    {
        std::cout << "M=" << M << " N=" << N << " processes=" << processes
                  << " threads=" << threads << '\n';
        std::cout << "domain_grid=" << dims[0] << 'x' << dims[1] << '\n';
        std::cout << "min_threads=" << min_threads << " max_threads=" << max_threads << '\n';
    }

    int size = (block.nx + 2) * block.stride;
    std::vector<double> d(size, 0.0);
    std::vector<double> B(size, 0.0);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= block.nx; i++)
    {
        for (int j = 1; j <= block.ny; j++)
        {
            int k = i * block.stride + j;
            int global_i = block.first_i + i - 1;
            int global_j = block.first_j + j - 1;
            d[k] = d_i_j(global_i, global_j);
            B[k] = B_i_j(global_i, global_j);
        }
    }

    std::vector<double> w = conjugate_gradient(d, B, 1e-8, block);

    // Итоговая невязка B - Aw проверяется по всей сетке.
    std::vector<double> Aw = apply_A(w, d, block);
    std::vector<double> true_r(size, 0.0);
    #pragma omp parallel for collapse(2)
    for (int i = 1; i <= block.nx; i++)
    {
        for (int j = 1; j <= block.ny; j++)
        {
            int k = i * block.stride + j;
            true_r[k] = B[k] - Aw[k];
        }
    }
    double residual_norm = std::sqrt(scalar(true_r, true_r, block));
    double B_norm = std::sqrt(scalar(B, B, block));
    double relative_residual = residual_norm;
    if (B_norm > 0) relative_residual = residual_norm / B_norm;

    // Центральный узел принадлежит одному процессу, остальные передают ноль.
    int center_i = M / 2 - block.first_i + 1;
    int center_j = N / 2 - block.first_j + 1;
    double local_center = 0, center = 0;
    if (1 <= center_i && center_i <= block.nx && 1 <= center_j && center_j <= block.ny)
        local_center = w[center_i * block.stride + center_j];
    MPI_Reduce(&local_center, &center, 1, MPI_DOUBLE, MPI_SUM, 0, block.comm);

    if (block.rank == 0)
    {
        std::cout << "w=" << center << '\n';
        std::cout << "relative_residual=" << relative_residual << '\n';
    }

    MPI_Type_free(&block.column);
    MPI_Comm_free(&block.comm);
    MPI_Finalize();
    return 0;
}
