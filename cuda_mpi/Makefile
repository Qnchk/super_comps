check_gpu: check_gpu.cu
	nvcc -std=c++11 -O2 -arch=sm_60 -ccbin mpicc -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 check_gpu.cu -o $@