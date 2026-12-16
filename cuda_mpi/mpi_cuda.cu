#include <iostream>
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>
#include <cstdlib>
#include <iomanip>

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

void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::cerr << "CUDA: " << cudaGetErrorString(status) << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}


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

const int THREADS = 256;
const int WARP = 32;

__device__ int grid_index(int q, int ny, int stride)
{
    return (q / ny + 1) * stride + q % ny + 1;
}

__global__ void apply_A(const double* u, const double* d, double* Au, int count, int ny, int stride, double h1, double h2)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) 
    {
        return;
    }
    int k = grid_index(q, ny, stride);
    Au[k] = d[k] * u[k] - (u[k - stride] + u[k + stride]) / (h1 * h1) - (u[k - 1] + u[k + 1]) / (h2 * h2);
}

__global__ void init_vectors(const double* B, const double* d, double* r, double* z, double* p, int count, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count){
        return;
    }
    int k = grid_index(q, ny, stride);
    r[k] = B[k];
    z[k] = r[k] / d[k];
    p[k] = z[k];
}

__global__ void update(double* w, double* r, double* z, const double* p, const double* Ap, const double* d, double alpha, int count, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    int k = grid_index(q, ny, stride);
    w[k] += alpha * p[k];
    r[k] -= alpha * Ap[k];
    z[k] = r[k] / d[k];
}

__global__ void update_p(double* p, const double* z, double beta, int count, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    int k = grid_index(q, ny, stride);
    p[k] = z[k] + beta * p[k];
}

// После решения r переиспользуется для настоящей невязки.
__global__ void residual(const double* B, const double* Aw, double* r, int count, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= count) return;
    int k = grid_index(q, ny, stride);
    r[k] = B[k] - Aw[k];
}

__device__ double warp_sum(double sum)
{
    for (int step = WARP / 2; step > 0; step /= 2)
    {
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    }
    return sum;
}

// По одному частичному результату на warp в глобальной памяти.
// Если second задан, одновременно считаем второе произведение (second, second).
__global__ void dot_partial(const double* a, const double* b, const double* second, double* partial, int count, int ny, int stride)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double sum = 0, sum2 = 0;
    for (int q = tid; q < count; q += blockDim.x * gridDim.x)
    {
        int k = grid_index(q, ny, stride);
        sum += a[k] * b[k];
        if (second) sum2 += second[k] * second[k];
    }
    sum = warp_sum(sum);
    sum2 = warp_sum(sum2);
    if (tid % WARP == 0)
    {
        partial[2 * (tid / WARP)] = sum;
        partial[2 * (tid / WARP) + 1] = sum2;
    }
}

// Второе ядро, один warp. Все потоки участвуют в shuffle, даже с нулевым вкладом.
__global__ void dot_finish(const double* partial, int warps, double* answer)
{
    double sum = 0, sum2 = 0;
    for (int i = threadIdx.x; i < warps; i += WARP)
    {
        sum += partial[2 * i];
        sum2 += partial[2 * i + 1];
    }
    sum = warp_sum(sum);
    sum2 = warp_sum(sum2);
    if (threadIdx.x == 0)
    {
        answer[0] = sum;
        answer[1] = sum2;
    }
}


// Буфер состоит из четырех подряд идущих участков: left, right, bottom, top.
__global__ void pack_edges(const double* u, double* edge, int nx, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < ny)
    {
        edge[q] = u[stride + q + 1];
        edge[ny + q] = u[nx * stride + q + 1];
    }
    if (q < nx)
    {
        int k = (q + 1) * stride;
        edge[2 * ny + q] = u[k + 1];
        edge[2 * ny + nx + q] = u[k + ny];
    }
}

__global__ void unpack_edges(const double* edge, double* u, int nx, int ny, int stride)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < ny)
    {
        u[q + 1] = edge[q];
        u[(nx + 1) * stride + q + 1] = edge[ny + q];
    }
    if (q < nx)
    {
        int k = (q + 1) * stride;
        u[k] = edge[2 * ny + q];
        u[k + ny + 1] = edge[2 * ny + nx + q];
    }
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


void exchange(double* u, const Block& b, double* edge_gpu, double* send, double* recv)
{
    int nx = b.nx, ny = b.ny;
    int count = 2 * (nx + ny);
    int blocks = (std::max(nx, ny) + THREADS - 1) / THREADS;
    pack_edges<<<blocks, THREADS>>>(u, edge_gpu, nx, ny, b.stride);
    check(cudaGetLastError());
    check(cudaMemcpy(send, edge_gpu, (count) * sizeof(double), cudaMemcpyDeviceToHost));

    // recv заполнен нулями при создании. MPI_PROC_NULL сохраняет внешний край.
    MPI_Sendrecv(send, ny, MPI_DOUBLE, b.left, 0, recv + ny, ny, MPI_DOUBLE, b.right, 0, b.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send + ny, ny, MPI_DOUBLE, b.right, 1, recv, ny, MPI_DOUBLE, b.left, 1, b.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send + 2*ny, nx, MPI_DOUBLE, b.bottom, 2,recv + 2*ny + nx, nx, MPI_DOUBLE, b.top, 2, b.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send + 2*ny + nx, nx, MPI_DOUBLE, b.top, 3,recv + 2*ny, nx, MPI_DOUBLE, b.bottom, 3, b.comm, MPI_STATUS_IGNORE);
    check(cudaMemcpy(edge_gpu, recv, (count) * sizeof(double), cudaMemcpyHostToDevice));
    unpack_edges<<<blocks, THREADS>>>(edge_gpu, u, nx, ny, b.stride);
    check(cudaGetLastError());
}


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

double* device_array(int count)
{
    double* data;
    check(cudaMalloc((void**)&data, count * sizeof(double)));
    return data;
}

void scalar(const double* a, const double* b, const double* second, double* partial, double* answer, double result[2], const Block& block, int processes)
{
    int count = block.nx * block.ny;
    int blocks = std::min(256, (count + THREADS - 1) / THREADS);
    dot_partial<<<blocks, THREADS>>>(a, b, second, partial, count, block.ny, block.stride);
    dot_finish<<<1, WARP>>>(partial, blocks * THREADS / WARP, answer);
    check(cudaGetLastError());
    int numbers = second ? 2 : 1;
    double local[2];
    check(cudaMemcpy(local, answer, (numbers) * sizeof(double), cudaMemcpyDeviceToHost));
    if (processes > 1)
    {
        MPI_Allreduce(local, result, numbers, MPI_DOUBLE, MPI_SUM, block.comm);
    }
    else
    {
        for (int i = 0; i < numbers; i++)
        {
            result[i] = local[i];
        }
    }
    for (int i = 0; i < numbers; i++) 
    {
        result[i] *= h1*h2;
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

    // код для проверки что каждый процесс берет свою видеокарту
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED,
                        rank, MPI_INFO_NULL, &local);

    int local_rank;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_free(&local);

    int devices;
    check(cudaGetDeviceCount(&devices));
    if (devices == 0)
    {
        if (rank == 0) std::cerr << "No CUDA device\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int device = local_rank % devices;
    check(cudaSetDevice(device));
    check(cudaFree(0));

    char pci_bus[32];
    check(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device));
    cout << "rank=" << rank << " local_rank=" << local_rank << " visible_gpus=" << devices << " device=" << device << " pci_bus=" << pci_bus << std::endl;
    // конец блока проверки что каждый процесс берет свою видюху          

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
    int blocks = (count + THREADS - 1) / THREADS;
    int edge_count = 2 * (b.nx + b.ny);
    int partial_count = 2 * std::min(256, blocks) * THREADS / WARP;
    int max_iterations = (M - 1) * (N - 1);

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
    MPI_Barrier(b.comm);
    double start = MPI_Wtime();
    double* gd = device_array(size);
    double* gB = device_array(size);
    double* w = device_array(size);
    double* r = device_array(size);
    double* z = device_array(size);
    double* p = device_array(size);
    double* Ap = device_array(size);
    double* partial = device_array(partial_count);
    double* answer = device_array(2);
    double* edge_gpu = 0;
    double *send = 0, *recv = 0;
    
    if (processes > 1)
    {
        edge_gpu = device_array(edge_count);
        check(cudaMallocHost((void**)&send, edge_count * sizeof(double)));
        check(cudaMallocHost((void**)&recv, edge_count * sizeof(double)));
        std::fill(recv, recv + edge_count, 0.0);
    }


    check(cudaMemcpy(gd, d.data(), (size) * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(gB, B.data(), (size) * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemset(w, 0, size * sizeof(double)));
    check(cudaMemset(p, 0, size * sizeof(double)));
    init_vectors<<<blocks, THREADS>>>(gB, gd, r, z, p, count, b.ny, b.stride);
    check(cudaGetLastError());
    
    double sums[2];
    scalar(r, z, 0, partial, answer, sums, b, processes);

    double rho = sums[0], step_norm = 0;
    int iterations = 0;
    bool converged = rho == 0;
    double loop_start = MPI_Wtime();
    while (iterations < max_iterations && !converged)
    {
        if (processes > 1)
        {
            exchange(p, b, edge_gpu, send, recv);
        }
        apply_A<<<blocks, THREADS>>>(p, gd, Ap, count, b.ny, b.stride, h1, h2);
        check(cudaGetLastError());
         // Одна редукция для (Ap,p) и (p,p).
        scalar(Ap, p, p, partial, answer, sums, b, processes);
        double alpha = rho / sums[0];
        step_norm = std::abs(alpha) * std::sqrt(sums[1]);
        update<<<blocks, THREADS>>>(w, r, z, p, Ap, gd, alpha, count, b.ny, b.stride);
        check(cudaGetLastError());
        iterations++;
        scalar(r, z, 0, partial, answer, sums, b, processes);
        double rho_new = sums[0];
        converged = step_norm < 1e-8 || rho_new == 0;
        if (converged) break;
        update_p<<<blocks, THREADS>>>(p, z, rho_new / rho, count, b.ny, b.stride);
        check(cudaGetLastError());
        rho = rho_new;
    }
    check(cudaDeviceSynchronize());
    double solve_end = MPI_Wtime();
    double solve_times[] = {solve_end - start, solve_end - loop_start};
    double max_solve[2];
    MPI_Reduce(solve_times, max_solve, 2, MPI_DOUBLE, MPI_MAX, 0, b.comm);
    // Пересчитываем невязку после основного цикла подсчета.
    if (processes > 1) 
    {
        exchange(w, b, edge_gpu, send, recv);
    }
    apply_A<<<blocks, THREADS>>>(w, gd, Ap, count, b.ny, b.stride, h1, h2);
    check(cudaGetLastError());
    residual<<<blocks, THREADS>>>(gB, Ap, r, count, b.ny, b.stride);
    check(cudaGetLastError());
    scalar(r, r, gB, partial, answer, sums, b, processes);
    double relative_residual = std::sqrt(sums[0] / sums[1]);
    
    int i = M / 2 - first_i + 1;
    int j = N / 2 - first_j + 1;
    double own = 0, center = 0;
    if (1 <= i && i <= b.nx && 1 <= j && j <= b.ny)
    {
        check(cudaMemcpy(&own, w + i*b.stride + j, (1) * sizeof(double), cudaMemcpyDeviceToHost));
    }
    MPI_Reduce(&own, &center, 1, MPI_DOUBLE, MPI_SUM, 0, b.comm);

    for (double* ptr : {gd, gB, w, r, z, p, partial, answer})
    {
        check(cudaFree(ptr));
    }
    if (processes > 1)
    {
        check(cudaFree(edge_gpu));
        check(cudaFreeHost(send));
        check(cudaFreeHost(recv));
    }
    MPI_Comm_free(&b.comm);
    check(cudaDeviceReset());
    MPI_Finalize();
    if (rank == 0)
    {
        cout << std::setprecision(12);
        cout << "M=" << M << " N=" << N << " processes=" << processes << " domain_grid=" << dims[0] << 'x' << dims[1] << '\n';
        cout << "time=" << max_solve[0] << " loop_time=" << max_solve[1] << '\n';
        cout << "iterations=" << iterations << " max_iterations=" << max_iterations << " step_norm=" << step_norm << " converged=" << converged << '\n';
        cout << "w=" << center << '\n';
        cout << "relative_residual=" << relative_residual << '\n';
    }
    return 0;
}