#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
using namespace std;

const int THREADS = 256;

__device__ int grid_index(int q, int ny, int stride)
{
    return (q / ny + 1) * stride + q % ny + 1;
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

int main()
{
    // check(cudaSetDevice(0));
    // check(cudaFree(0));
    // cout<<"CUDA есть, все круто"<<endl;
    int nx = 41, ny = 19, stride = ny + 2;
    int size = (nx + 2) * stride, count = nx * ny;
    int blocks = (count + THREADS - 1) / THREADS;
    std::vector<double> u(size), result(size, 0);
    std::srand(42);
    for (int k = 0; k < size; k++) 
    {
        u[k] = (std::rand() % 17 - 8) / 8.0;
    }   
    double *gpu_u, *gpu_d, *gpu_Au;
    check(cudaMalloc((void**)&gpu_u, size * sizeof(double)));
    check(cudaMalloc((void**)&gpu_d, size * sizeof(double)));
    check(cudaMalloc((void**)&gpu_Au, size * sizeof(double)));
    check(cudaMemcpy(gpu_u, u.data(), size * sizeof(double), cudaMemcpyHostToDevice));
    std::vector<double> d(size, 4.0);
    check(cudaMemcpy(gpu_d, d.data(), size * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemset(gpu_Au, 0, size * sizeof(double)));

    apply_A<<<blocks, THREADS>>>(gpu_u, gpu_d, gpu_Au, count, ny, stride, 1, 1);
    check(cudaGetLastError());
    check(cudaMemcpy(result.data(), gpu_Au, size * sizeof(double), cudaMemcpyDeviceToHost));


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
        }

    }
    check(cudaFree(gpu_u));
    check(cudaFree(gpu_d));
    check(cudaFree(gpu_Au));
    cout<< (ok ? "apply_A: OK" : "apply_A: failed") << endl;
    return 0;
}
