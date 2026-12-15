#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
using namespace std;

void check(cudaError_t status)
{  
    if (status != cudaSuccess)
    {
        cout<<cudaGetErrorString(status)<<endl;
        exit(1);
    }
}

int main()
{
    check(cudaSetDevice(0));
    check(cudaFree(0));
    cout<<"CUDA есть, все круто"<<endl;
    return 0;
}
