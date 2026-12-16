ARCH = sm_60
M = 80
N = 80

.PHONY: mpi_cuda
mpi_cuda: mpi_cuda.cu Makefile
	nvcc -std=c++11 -O2 -arch=$(ARCH) -ccbin mpicc -DOMPI_SKIP_MPICXX=1 -DGRID_M=$(M) -DGRID_N=$(N) mpi_cuda.cu -o mpi_cuda_$(M)x$(N) -lstdc++ -lm

check_gpu: check_gpu.cu Makefile
	nvcc -std=c++11 -O2 -arch=$(ARCH) -ccbin g++ check_gpu.cu -o $@