#include <iostream>
#include <mpi.h>
#include <cuda_runtime.h>

using namespace std;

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
    // Если LSF показывает каждому процессу только его GPU, devices будет равно 1.
    int device = local_rank % devices;
    check(cudaSetDevice(device));
    check(cudaFree(0));
    char pci_bus[32];
    check(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), device));
    cout << "rank=" << rank << " local_rank=" << local_rank << " visible_gpus=" << devices << " device=" << device << " pci_bus=" << pci_bus << endl;
    check(cudaDeviceReset());
    MPI_Finalize();
    return 0;
}