#include <iostream>
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>

using namespace std;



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


void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::cerr << "CUDA: " << cudaGetErrorString(status) << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}


int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);
    int dims[2];
    if (!choose_grid(processes, dims))
    {
        if (rank == 0)
            std::cerr << "No suitable domain grid for M=" << M << " N=" << N
                      << " processes=" << processes << '\n';
        MPI_Finalize();
        return 1;
    }

    Block b;
    int periods[2] = {0, 0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &b.comm);
    MPI_Cart_coords(b.comm, rank, 2, coords);
    MPI_Cart_shift(b.comm, 0, 1, &b.left, &b.right);
    MPI_Cart_shift(b.comm, 1, 1, &b.bottom, &b.top);
    int first_i, first_j;
    split(M - 1, dims[0], coords[0], first_i, b.nx);
    split(N - 1, dims[1], coords[1], first_j, b.ny);
    b.stride = b.ny + 2;

    int size = (b.nx + 2) * b.stride;
    int count = b.nx * b.ny;
    std::vector<double> d(size, 0), B(size, 0);
    for (int i = 1; i <= b.nx; i++)
    {
        for (int j = 1; j <= b.ny; j++)
        {
            int k = i * b.stride + j;
            d[k] = d_i_j(first_i+i-1, first_j+j-1);
            B[k] = B_i_j(first_i+i-1, first_j+j-1);
        }
        
    }
    cout << "rank=" << rank << " block=" << b.nx << 'x' << b.ny << " first_i=" << first_i << " first_j=" << first_j << std::endl;
    int global_count = 0;
    MPI_Reduce(&count, &global_count, 1, MPI_INT, MPI_SUM, 0, b.comm);
    int i = M / 2 - first_i + 1;
    int j = N / 2 - first_j + 1;
    double own[2] = {0, 0}, center[2];
    if (1 <= i && i <= b.nx && 1 <= j && j <= b.ny)
    {
        own[0] = d[i*b.stride + j];
        own[1] = B[i*b.stride + j];
    }
    MPI_Reduce(own, center, 2, MPI_DOUBLE, MPI_SUM, 0, b.comm);
    if (rank == 0)
    cout << "owned_nodes=" << global_count << " center_d=" << center[0] << " center_B=" << center[1] << '\n';
    MPI_Comm_free(&b.comm);
    check(cudaDeviceReset());
    MPI_Finalize();
    return 0;
}