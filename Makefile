ARCH = sm_60
HOST_COMP = mpicc
HOST_LINK = mpixlC

poisson_mpi_cuda: poisson_mpi_cuda.cu
	nvcc -O3 -std=c++11 -arch=$(ARCH) -ccbin=$(HOST_COMP) -c poisson_mpi_cuda.cu -o poisson_mpi_cuda.o
	$(HOST_LINK) poisson_mpi_cuda.o -o poisson_mpi_cuda -L/usr/local/cuda-10.2/lib64 -lcudart

clean:
	rm -f poisson_mpi_cuda poisson_mpi_cuda.o
