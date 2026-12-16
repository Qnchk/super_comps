#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
using namespace std;

const int THREADS = 256;
const int WARP = 32;

__device__ int grid_index(int q, int ny, int stride)
{
    return (q / ny + 1) * stride + q % ny + 1;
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

void check(cudaError_t status)
{  
    if (status != cudaSuccess)
    {
        cout<<cudaGetErrorString(status)<<endl;
        exit(1);
    }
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

int main()
{
    // check(cudaSetDevice(0));
    // check(cudaFree(0));
    // cout<<"CUDA есть, все круто"<<endl;
    int nx = 41, ny = 19, stride = ny + 2;
    int size = (nx + 2) * stride, count = nx * ny;
    int blocks = (count + THREADS - 1) / THREADS;
    int warps = blocks * THREADS / WARP;
    int edges = 2 * (nx + ny);
    std::vector<double> u(size), result(size, 0), packed(edges);
    double expected_dot = 0, expected_norm = 0;
    std::srand(42);
    for (int k = 0; k < size; k++) 
    {
        u[k] = (std::rand() % 17 - 8) / 8.0;
    }   
    double *gpu_u, *gpu_d, *gpu_Au, *partial, *answer, *edge;
    check(cudaMalloc((void**)&gpu_u, size * sizeof(double)));
    check(cudaMalloc((void**)&gpu_d, size * sizeof(double)));
    check(cudaMalloc((void**)&gpu_Au, size * sizeof(double)));
    check(cudaMalloc((void**)&partial, 2 * warps * sizeof(double)));
    check(cudaMalloc((void**)&answer, 2 * sizeof(double)));
    check(cudaMemcpy(gpu_u, u.data(), size * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<double> d(size, 4.0);
    check(cudaMemcpy(gpu_d, d.data(), size * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemset(gpu_Au, 0, size * sizeof(double)));
    check(cudaMalloc((void**)&edge, edges * sizeof(double)));

    apply_A<<<blocks, THREADS>>>(gpu_u, gpu_d, gpu_Au, count, ny, stride, 1, 1);
    dot_partial<<<blocks, THREADS>>>(gpu_Au, gpu_u, gpu_u, partial, count, ny, stride);
    dot_finish<<<1, WARP>>>(partial, warps, answer);
    check(cudaGetLastError());
    double dots[2];
    check(cudaMemcpy(result.data(), gpu_Au, size * sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(dots, answer, sizeof(dots), cudaMemcpyDeviceToHost));



    //проверяем что на гпу получаем то же самое
    bool ok = true;
    for (int i = 1; i <= nx; i++)
    {
        for (int j = 1; j <= ny; j++)
        {
            int k = i * stride + j;
            double expected = 4*u[k] - (u[k-stride] + u[k+stride]) - (u[k-1] + u[k+1]);
            if (result[k] != expected)
            {
                ok = false;
            }
            expected_dot += expected * u[k];
            expected_norm += u[k] * u[k];
        }
    }
    if (dots[0] != expected_dot || dots[1] != expected_norm) ok = false;


    pack_edges<<<1, THREADS>>>(gpu_u, edge, nx, ny, stride);
    unpack_edges<<<1, THREADS>>>(edge, gpu_Au, nx, ny, stride);
    check(cudaGetLastError());
    check(cudaMemcpy(packed.data(), edge, edges * sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(result.data(), gpu_Au, size * sizeof(double), cudaMemcpyDeviceToHost));
    for (int j = 1; j <= ny; j++)
    {
        if (packed[j-1] != u[stride+j] || packed[ny+j-1] != u[nx*stride+j])
        {
            ok = false;
        }
        if (result[j] != u[stride+j] || result[(nx+1)*stride+j] != u[nx*stride+j])
        {
            ok = false;
        }
    }
    for (int i = 1; i <= nx; i++)
    {
        int k = i * stride;
        if (packed[2*ny+i-1] != u[k+1] || packed[2*ny+nx+i-1] != u[k+ny])
        {
            ok = false;
        }
        if (result[k] != u[k+1] || result[k+ny+1] != u[k+ny])
        {
            ok = false;
        }
        
    }

    check(cudaFree(gpu_u));
    check(cudaFree(gpu_d));
    check(cudaFree(gpu_Au));
    // cout<< (ok ? "apply_A: OK" : "apply_A: failed") << endl;
    check(cudaFree(partial));
    check(cudaFree(answer));
    check(cudaFree(edge));
    cout<<(ok ? "ALL CUDA checks: OK" : "ALL CUDA checks: failed")<<endl;
    return 0;
}
