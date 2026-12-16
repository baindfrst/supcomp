#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
#include <climits>

using namespace std;

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        throw runtime_error(string("CUDA: ") + cudaGetErrorString(err_) + \
                            " at " + __FILE__ + ":" + to_string(__LINE__)); \
    } \
} while (0)

static const int WARP_SIZE = 32;
static const int THREADS_PER_BLOCK = 8 * WARP_SIZE;
struct Triple { double a, b, c; };

struct Profile {
    double cuda_alloc=0, cuda_free=0, gpu_prepare=0, gpu_vector_init=0;
    double gpu_spmv=0, gpu_update=0, gpu_direction=0, gpu_reduce=0;
    double gpu_halo_pack=0, gpu_halo_unpack=0, gpu_restart=0;
    double gpu_h2d=0, gpu_d2h=0, mpi_halo=0, mpi_collective=0;
    double mpi_gather=0, host_csv=0;
};

struct Grid {
    int x_size, y_size, processes;
    int x_blocks=1, y_blocks=1;
    int rank=0, local_x=0, local_y=0, first_x=0, first_y=0;
    int left=MPI_PROC_NULL, right=MPI_PROC_NULL;
    int down=MPI_PROC_NULL, up=MPI_PROC_NULL;
    MPI_Comm comm=MPI_COMM_NULL;
    double x_step, y_step, x_coef, y_coef, q_outbound;

    double *diagonal=nullptr, *right_side=nullptr, *solution=nullptr;
    double *residual=nullptr, *preconditioned_residual=nullptr;
    double *direction=nullptr, *matrix_direction=nullptr;
    double *previous_solution=nullptr;

    Triple *partial_a=nullptr, *partial_b=nullptr;
    double *halo_send_d=nullptr, *halo_recv_d=nullptr;
    double *halo_send_h=nullptr, *halo_recv_h=nullptr;
    int lo=0, ro=0, doff=0, uo=0, halo_count=0;
    Profile profile;

    Grid(int x_count, int y_count, int process_count)
        : x_size(x_count), y_size(y_count), processes(process_count) {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        x_step=8.0/x_size;
        y_step=5.0/y_size;
        x_coef=1.0/(x_step*x_step);
        y_coef=1.0/(y_step*y_step);
        double epsilon=pow(max(x_step,y_step),2);
        q_outbound=1.0/(epsilon*epsilon);

        int nx=x_size-1, ny=y_size-1;
        double best_penalty=numeric_limits<double>::infinity();
        double best_error=numeric_limits<double>::infinity();
        for(int bx=1;bx<=processes;++bx) {
            if(processes%bx!=0) continue;
            int by=processes/bx;
            if(nx<bx || ny<by) continue;
            int min_x=nx/bx, max_x=(nx+bx-1)/bx;
            int min_y=ny/by, max_y=(ny+by-1)/by;
            double worst=max(double(max_x)/min_y,double(max_y)/min_x);
            double penalty=max(0.0,worst-2.0);
            double error=abs(log((double(nx)/bx)/(double(ny)/by)));
            if(penalty<best_penalty-1e-12 ||
               (abs(penalty-best_penalty)<1e-12 && error<best_error)) {
                best_penalty=penalty;
                best_error=error;
                x_blocks=bx;
                y_blocks=by;
            }
        }
        if(!std::isfinite(best_penalty)) throw runtime_error("Grid creation error");
        if(best_penalty>0 && rank==0)
            cerr<<"Warning: no exact MPI partition; using "<<x_blocks
                <<"x"<<y_blocks<<" blocks\n";

        int dims[2]={x_blocks,y_blocks};
        int periods[2]={0,0};
        if(MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&comm)!=MPI_SUCCESS ||
           comm==MPI_COMM_NULL) throw runtime_error("MPI_Cart_create failed");
        MPI_Comm_rank(comm,&rank);
        int coords[2];
        MPI_Cart_coords(comm,rank,2,coords);
        first_x=1+coords[0]*(x_size-1)/x_blocks;
        first_y=1+coords[1]*(y_size-1)/y_blocks;
        local_x=1+(coords[0]+1)*(x_size-1)/x_blocks-first_x;
        local_y=1+(coords[1]+1)*(y_size-1)/y_blocks-first_y;
        MPI_Cart_shift(comm,0,1,&left,&right);
        MPI_Cart_shift(comm,1,1,&down,&up);
        long long nodes=(long long)(local_x+2)*(local_y+2);
        long long unknowns=(long long)local_x*local_y;
        if(nodes>INT_MAX || unknowns>INT_MAX)
            throw runtime_error("Local CUDA indices exceed 32-bit limit");
    }
    int index(int x,int y) const {return y*(local_x+2)+x;}
    int unknowns() const {return local_x*local_y;}
    int total_nodes() const {return (local_x+2)*(local_y+2);}
    void allocate_device();
    void release_device();
};

struct Block {int x_begin,x_end,y_begin,y_end;};
static Block get_block(const Grid& grid,int block_number) {
    int c[2];MPI_Cart_coords(grid.comm,block_number,2,c);
    return {1+c[0]*(grid.x_size-1)/grid.x_blocks,
            1+(c[0]+1)*(grid.x_size-1)/grid.x_blocks,
            1+c[1]*(grid.y_size-1)/grid.y_blocks,
            1+(c[1]+1)*(grid.y_size-1)/grid.y_blocks};
}
static bool inside_trape(double x,double y) {
    return y>=0.0 && y<=3.0 && x>=-3.0+y/3.0 && x<=3.0-y/3.0;
}

struct DeviceGrid {
    int m, n, lx, ly, first_x, first_y;
    double hx, hy, cx, cy, q_out;
};
static DeviceGrid as_device_grid(const Grid& g) {
    DeviceGrid d = {g.x_size, g.y_size, g.local_x, g.local_y,
                    g.first_x, g.first_y, g.x_step, g.y_step,
                    g.x_coef, g.y_coef, g.q_outbound};
    return d;
}


__device__ __forceinline__ double warp_down_double(double v, int offset) {
    unsigned int lo = (unsigned int)__double2loint(v);
    unsigned int hi = (unsigned int)__double2hiint(v);
    lo = __shfl_down(lo, offset, WARP_SIZE);
    hi = __shfl_down(hi, offset, WARP_SIZE);
    return __hiloint2double((int)hi, (int)lo);
}
__device__ __forceinline__ Triple warp_sum(Triple v) { 
    for (int delta = WARP_SIZE / 2; delta > 0; delta /= 2) {
        v.a += warp_down_double(v.a, delta);
        v.b += warp_down_double(v.b, delta);
        v.c += warp_down_double(v.c, delta);
    }
    return v;
}
__device__ __forceinline__ void write_warp(Triple v, Triple* partial, int count) {
    v = warp_sum(v);
    if (threadIdx.x % WARP_SIZE == 0) {
        int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
        if (warp_id < ((long long)count + WARP_SIZE - 1) / WARP_SIZE) partial[warp_id] = v;
    }
}
__device__ __forceinline__ double width_at(double h, double left, double right) {
    double tl = -3.0 + h / 3.0;
    double tr =  3.0 - h / 3.0;
    return fmax(0.0, fmin(right, tr) - fmax(left, tl));
}
__device__ double area_at(double x, double y, double hx, double hy) {
    double left = x - hx * 0.5, right = x + hx * 0.5;
    double bottom=fmax(0.0, y - hy * 0.5), top=fmin(3.0, y + hy * 0.5);
    if (bottom>=top) return 0.0;

    double v[6] = {bottom, top, 3.0 * (left + 3.0), 3.0 * (right + 3.0), 3.0 * (3.0 - left), 3.0 * (3.0 - right)};
    for (int i=1;i<6;++i) {
        double value=v[i]; int j=i;
        while(j>0 && v[j-1]>value) {v[j]=v[j-1];--j;}
        v[j]=value;
    }
    double sum=0.0;
    for (int k=0;k<5;++k) {
        double lo=fmax(bottom,v[k]), hi=fmin(top,v[k+1]);
        if (lo<hi) sum += (width_at(lo, left, right)+width_at(hi, left, right)) * (hi - lo) * 0.5;
    }
    return fmax(0.0, fmin(hx*hy,sum));
}
__device__ __forceinline__ int local_index(int flat, int lx) {
    int x=flat%lx+1, y=flat/lx+1;
    return y*(lx+2)+x;
}

__global__ void prepare_kernel(DeviceGrid g, double* diagonal, double* rhs, Triple* part, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple value={0.0,0.0,0.0};
    if (k<count) {
        int xloc=k%g.lx+1, yloc=k/g.lx+1;
        int gx=g.first_x+xloc-1, gy=g.first_y+yloc-1;
        double x=-4.0+gx*g.hx, y=-1.0+gy*g.hy;
        double a=area_at(x,y,g.hx,g.hy);
        double inside=a/(g.hx*g.hy), pot=(1.0-inside)*g.q_out;
        int node=yloc*(g.lx+2)+xloc;
        diagonal[node]=2.0*g.cx+2.0*g.cy+pot;
        double b=inside+pot*sin(x+y);
        if (gx==1) b+=g.cx*sin(-4.0+y);
        if (gx==g.m-1) b+=g.cx*sin(4.0+y);
        if (gy==1) b+=g.cy*sin(x-1.0);
        if (gy==g.n-1) b+=g.cy*sin(x+4.0);
        rhs[node]=b;
        value.a=a;
    }
    write_warp(value,part,count);
}

__global__ void initialize_vectors_kernel(DeviceGrid g, const double* diagonal, const double* rhs, double* residual, double* z, double* direction, Triple* part, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple value={0.0,0.0,0.0};
    if (k<count) {
        int node=local_index(k,g.lx);
        double r=rhs[node], zz=r/diagonal[node];
        residual[node]=r;
        z[node]=zz;
        direction[node]=zz;
        value.a=r*zz;
    }
    write_warp(value,part,count);
}

__global__ void spmv_dot_kernel(DeviceGrid g, const double* diagonal,const double* input, double* output, Triple* part, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple value={0.0,0.0,0.0};
    if (k<count) {
        int node=local_index(k,g.lx), stride=g.lx+2;
        double result=diagonal[node]*input[node]
           -g.cx*(input[node-1]+input[node+1])
           -g.cy*(input[node-stride]+input[node+stride]);
        output[node]=result;
        value.a=input[node]*result;
    }
    write_warp(value,part,count);
}
__global__ void update_kernel(DeviceGrid g, const double* diagonal, const double* rhs, double* solution, double* previous, double* residual, double* z, const double* direction, const double* Ad, double alpha, Triple* part, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple value={0.0,0.0,0.0};
    if (k<count) {
        int node=local_index(k,g.lx);
        double old=solution[node]; previous[node]=old;
        double change=alpha*direction[node];
        double new_solution=old+change;
        double new_residual=residual[node]-alpha*Ad[node];
        double new_z=new_residual/diagonal[node];
        solution[node]=new_solution;
        residual[node]=new_residual;
        z[node]=new_z;
        value.a=change*change;
        value.b=new_residual*new_z;
        value.c=(rhs[node]+new_residual)*new_solution;
    }
    write_warp(value,part,count);
}
__global__ void direction_kernel(DeviceGrid g, double* direction, const double* z, double beta, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k<count) {
        int node=local_index(k,g.lx);
        direction[node]=z[node]+beta*direction[node];
    }
}
__global__ void restore_kernel(DeviceGrid g, double* solution, const double* previous, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<count) solution[local_index(k,g.lx)]=previous[local_index(k,g.lx)];
}
__global__ void restart_kernel(DeviceGrid g, const double* rhs, const double* diagonal, const double* Ad, const double* solution,
        double* residual, double* z, double* direction, Triple* part, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple value={0.0,0.0,0.0};
    if(k<count) {
        int node=local_index(k,g.lx);
        double r=rhs[node]-Ad[node], zz=r/diagonal[node];
        residual[node]=r;z[node]=zz;direction[node]=zz;
        value.a=r*zz;
        value.b=(rhs[node]+r)*solution[node];
    }
    write_warp(value,part,count);
}

__global__ void reduce_triples_kernel(const Triple* in, Triple* out, int count) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    Triple v={0.0,0.0,0.0};
    if(k<count) v=in[k];
    write_warp(v,out,count);
}

__global__ void pack_halo_kernel(DeviceGrid g, const double* vec,
        double* packed, int left_off, int right_off, int down_off, int up_off) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int s=g.lx+2;
    if(k<g.ly) {
        packed[left_off+k]=vec[(k+1)*s+1];
        packed[right_off+k]=vec[(k+1)*s+g.lx];
    }
    if(k<g.lx) {
        packed[down_off+k]=vec[s+k+1];
        packed[up_off+k]=vec[g.ly*s+k+1];
    }
}
__global__ void unpack_halo_kernel(DeviceGrid g, double* vec,
        const double* packed, int left_off, int right_off, int down_off, int up_off,
        int has_left, int has_right, int has_down, int has_up) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int s=g.lx+2;
    if(k<g.ly) {
        if(has_left)  vec[(k+1)*s]=packed[left_off+k];
        if(has_right) vec[(k+1)*s+g.lx+1]=packed[right_off+k];
    }
    if(k<g.lx) {
        if(has_down) vec[k+1]=packed[down_off+k];
        if(has_up)   vec[(g.ly+1)*s+k+1]=packed[up_off+k];
    }
}


void Grid::allocate_device() {
    double start=MPI_Wtime();
    size_t bytes=(size_t)total_nodes()*sizeof(double);
    double** arrays[]={&diagonal,&right_side,&solution,&previous_solution,
                       &residual,&preconditioned_residual,&direction,&matrix_direction};
    for(double** ptr:arrays) {
        CUDA_CHECK(cudaMalloc((void**)ptr,bytes));
        CUDA_CHECK(cudaMemset(*ptr,0,bytes));
    }
    size_t nwarps=((size_t)unknowns()+WARP_SIZE-1)/WARP_SIZE;
    CUDA_CHECK(cudaMalloc((void**)&partial_a,nwarps*sizeof(Triple)));
    CUDA_CHECK(cudaMalloc((void**)&partial_b,nwarps*sizeof(Triple)));
    lo=0;ro=local_y;doff=2*local_y;uo=doff+local_x;
    halo_count=2*local_y+2*local_x;
    size_t halo_bytes=(size_t)halo_count*sizeof(double);
    CUDA_CHECK(cudaMalloc((void**)&halo_send_d,halo_bytes));
    CUDA_CHECK(cudaMalloc((void**)&halo_recv_d,halo_bytes));
    CUDA_CHECK(cudaHostAlloc((void**)&halo_send_h,halo_bytes,cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&halo_recv_h,halo_bytes,cudaHostAllocDefault));
    fill_n(halo_recv_h,halo_count,0.0);
    CUDA_CHECK(cudaDeviceSynchronize());
    profile.cuda_alloc+=MPI_Wtime()-start;
}
void Grid::release_device() {
    double start=MPI_Wtime();
    double* arrays[]={diagonal,right_side,solution,previous_solution,residual,
                      preconditioned_residual,direction,matrix_direction,
                      halo_send_d,halo_recv_d};
    for(double* p:arrays) if(p) CUDA_CHECK(cudaFree(p));
    if(partial_a) CUDA_CHECK(cudaFree(partial_a));
    if(partial_b) CUDA_CHECK(cudaFree(partial_b));
    if(halo_send_h) CUDA_CHECK(cudaFreeHost(halo_send_h));
    if(halo_recv_h) CUDA_CHECK(cudaFreeHost(halo_recv_h));
    profile.cuda_free+=MPI_Wtime()-start;
}

static void kernel_finish(double start,double& accumulator) {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    accumulator+=MPI_Wtime()-start;
}
static int kernel_blocks(int n) {
    return (int)(((long long)n+THREADS_PER_BLOCK-1)/THREADS_PER_BLOCK);
}

static Triple reduce_global(Grid& grid) {
    int n=(int)(((long long)grid.unknowns()+WARP_SIZE-1)/WARP_SIZE);
    Triple* src=grid.partial_a;
    Triple* dst=grid.partial_b;
    while(n>WARP_SIZE) {
        double start=MPI_Wtime();
        reduce_triples_kernel<<<kernel_blocks(n),THREADS_PER_BLOCK>>>(src,dst,n);
        kernel_finish(start,grid.profile.gpu_reduce);
        n=(n+WARP_SIZE-1)/WARP_SIZE;
        Triple* tmp=src;src=dst;dst=tmp;
    }
    Triple values[WARP_SIZE];
    double start=MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(values,src,(size_t)n*sizeof(Triple),cudaMemcpyDeviceToHost));
    grid.profile.gpu_d2h+=MPI_Wtime()-start;
    Triple local={0.0,0.0,0.0};
    for(int i=0;i<n;i++) {
        local.a+=values[i].a;
        local.b+=values[i].b;
        local.c+=values[i].c;
    }
    double send[3]={local.a,local.b,local.c};
    double recv[3]={0.0,0.0,0.0};
    start=MPI_Wtime();
    MPI_Allreduce(send,recv,3,MPI_DOUBLE,MPI_SUM,grid.comm);
    grid.profile.mpi_collective+=MPI_Wtime()-start;
    return {recv[0],recv[1],recv[2]};
}

static void exchange_halo(Grid& grid,double* input) {
    if(grid.left==MPI_PROC_NULL && grid.right==MPI_PROC_NULL &&
       grid.down==MPI_PROC_NULL && grid.up==MPI_PROC_NULL) return;
    DeviceGrid dg=as_device_grid(grid);
    double start=MPI_Wtime();
    pack_halo_kernel<<<kernel_blocks(max(grid.local_x,grid.local_y)),THREADS_PER_BLOCK>>>(
        dg,input,grid.halo_send_d,grid.lo,grid.ro,grid.doff,grid.uo);
    kernel_finish(start,grid.profile.gpu_halo_pack);

    size_t bytes=(size_t)grid.halo_count*sizeof(double);
    start=MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(grid.halo_send_h,grid.halo_send_d,bytes,cudaMemcpyDeviceToHost));
    grid.profile.gpu_d2h+=MPI_Wtime()-start;

    start=MPI_Wtime();
    MPI_Sendrecv(grid.halo_send_h+grid.lo,grid.local_y,MPI_DOUBLE,grid.left,10,
                 grid.halo_recv_h+grid.ro,grid.local_y,MPI_DOUBLE,grid.right,10,grid.comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(grid.halo_send_h+grid.ro,grid.local_y,MPI_DOUBLE,grid.right,11,
                 grid.halo_recv_h+grid.lo,grid.local_y,MPI_DOUBLE,grid.left,11,grid.comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(grid.halo_send_h+grid.doff,grid.local_x,MPI_DOUBLE,grid.down,20,
                 grid.halo_recv_h+grid.uo,grid.local_x,MPI_DOUBLE,grid.up,20,grid.comm,MPI_STATUS_IGNORE);
    MPI_Sendrecv(grid.halo_send_h+grid.uo,grid.local_x,MPI_DOUBLE,grid.up,21,
                 grid.halo_recv_h+grid.doff,grid.local_x,MPI_DOUBLE,grid.down,21,grid.comm,MPI_STATUS_IGNORE);
    grid.profile.mpi_halo+=MPI_Wtime()-start;

    start=MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(grid.halo_recv_d,grid.halo_recv_h,bytes,cudaMemcpyHostToDevice));
    grid.profile.gpu_h2d+=MPI_Wtime()-start;
    start=MPI_Wtime();
    unpack_halo_kernel<<<kernel_blocks(max(grid.local_x,grid.local_y)),THREADS_PER_BLOCK>>>(
        dg,input,grid.halo_recv_d,grid.lo,grid.ro,grid.doff,grid.uo,
        grid.left!=MPI_PROC_NULL,grid.right!=MPI_PROC_NULL,
        grid.down!=MPI_PROC_NULL,grid.up!=MPI_PROC_NULL);
    kernel_finish(start,grid.profile.gpu_halo_unpack);
}

static double prepare_system(Grid& grid) {
    double start=MPI_Wtime();
    prepare_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
        as_device_grid(grid),grid.diagonal,grid.right_side,grid.partial_a,grid.unknowns());
    kernel_finish(start,grid.profile.gpu_prepare);
    return reduce_global(grid).a;
}

static double multiply_matrix(Grid& grid,double* input,double* output,bool need_dot=true) {
    exchange_halo(grid,input);
    double start=MPI_Wtime();
    spmv_dot_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
        as_device_grid(grid),grid.diagonal,input,output,grid.partial_a,grid.unknowns());
    kernel_finish(start,grid.profile.gpu_spmv);
    return need_dot ? reduce_global(grid).a : 0.0;
}

struct SolveResult {int iterations=0,restarts=0;double last_step=0.0;bool converged=false;};

static SolveResult solve_system(Grid& grid) {
    const double tolerance=1e-8;
    const long long total_unknowns=1LL*(grid.x_size-1)*(grid.y_size-1);
    const int max_iterations=(int)min(total_unknowns,1LL*INT_MAX);
    SolveResult result;

    double start=MPI_Wtime();
    initialize_vectors_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
        as_device_grid(grid),grid.diagonal,grid.right_side,
        grid.residual,grid.preconditioned_residual,grid.direction,
        grid.partial_a,grid.unknowns());
    kernel_finish(start,grid.profile.gpu_vector_init);
    double residual_product=reduce_global(grid).a;
    double previous_functional=0.0;

    for(int iteration=0;iteration<max_iterations;iteration++) {
        double direction_product=multiply_matrix(grid,grid.direction,grid.matrix_direction);
        if(direction_product<=0.0 || !std::isfinite(direction_product) ||
           !std::isfinite(residual_product)) break;

        double step_length=residual_product/direction_product;
        if(!std::isfinite(step_length)) break;

        start=MPI_Wtime();
        update_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
            as_device_grid(grid),grid.diagonal,grid.right_side,
            grid.solution,grid.previous_solution,grid.residual,
            grid.preconditioned_residual,grid.direction,grid.matrix_direction,
            step_length,grid.partial_a,grid.unknowns());
        kernel_finish(start,grid.profile.gpu_update);
        Triple sums=reduce_global(grid);
        double step_squares=sums.a;
        double next_residual_product=sums.b;
        double functional_sum=sums.c;
        result.iterations=iteration+1;
        result.last_step=sqrt(grid.x_step*grid.y_step*step_squares);
        double current_functional=-0.5*grid.x_step*grid.y_step*functional_sum;
        double functional_tolerance=1024.0*numeric_limits<double>::epsilon()*
            max(1.0,max(abs(previous_functional),abs(current_functional)));

        if(!std::isfinite(current_functional) ||
           current_functional>previous_functional+functional_tolerance) {
            start=MPI_Wtime();
            restore_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
                as_device_grid(grid),grid.solution,grid.previous_solution,grid.unknowns());
            kernel_finish(start,grid.profile.gpu_restart);

            multiply_matrix(grid,grid.solution,grid.matrix_direction,false);
            start=MPI_Wtime();
            restart_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
                as_device_grid(grid),grid.right_side,grid.diagonal,grid.matrix_direction,
                grid.solution,grid.residual,grid.preconditioned_residual,
                grid.direction,grid.partial_a,grid.unknowns());
            kernel_finish(start,grid.profile.gpu_restart);
            Triple restored=reduce_global(grid);
            residual_product=restored.a;
            previous_functional=-0.5*grid.x_step*grid.y_step*restored.b;
            result.restarts++;
            if(residual_product<=0.0 || !std::isfinite(previous_functional)) break;
            continue;
        }

        previous_functional=current_functional;
        if(result.last_step<tolerance) {result.converged=true;break;}
        if(next_residual_product<=0.0 || !std::isfinite(next_residual_product) ||
           residual_product<=0.0) break;

        double direction_weight=next_residual_product/residual_product;
        residual_product=next_residual_product;
        start=MPI_Wtime();
        direction_kernel<<<kernel_blocks(grid.unknowns()),THREADS_PER_BLOCK>>>(
            as_device_grid(grid),grid.direction,grid.preconditioned_residual,
            direction_weight,grid.unknowns());
        kernel_finish(start,grid.profile.gpu_direction);
    }
    return result;
}

static void save_solution(Grid& grid,const string& file_name) {
    vector<double> stored(grid.total_nodes());
    double start=MPI_Wtime();
    CUDA_CHECK(cudaMemcpy(stored.data(),grid.solution,
               (size_t)grid.total_nodes()*sizeof(double),cudaMemcpyDeviceToHost));
    grid.profile.gpu_d2h+=MPI_Wtime()-start;
    vector<double> local_values(grid.unknowns());
    for(int y=1;y<=grid.local_y;y++) for(int x=1;x<=grid.local_x;x++)
        local_values[(y-1)*grid.local_x+x-1]=stored[grid.index(x,y)];

    vector<int> counts,offsets;
    vector<double> collected;
    if(grid.rank==0) {
        counts.resize(grid.processes);offsets.resize(grid.processes);
        int total=0;
        for(int p=0;p<grid.processes;p++) {
            Block block=get_block(grid,p);
            counts[p]=(block.x_end-block.x_begin)*(block.y_end-block.y_begin);
            offsets[p]=total;
            total+=counts[p];
        }
        collected.resize(total);
    }
    start=MPI_Wtime();
    MPI_Gatherv(local_values.data(),(int)local_values.size(),MPI_DOUBLE,
                grid.rank==0?collected.data():nullptr,
                grid.rank==0?counts.data():nullptr,
                grid.rank==0?offsets.data():nullptr,MPI_DOUBLE,0,grid.comm);
    grid.profile.mpi_gather+=MPI_Wtime()-start;
    if(grid.rank!=0) return;

    start=MPI_Wtime();
    vector<double> full((size_t)(grid.x_size+1)*(grid.y_size+1),0.0);
    for(int p=0;p<grid.processes;p++) {
        Block block=get_block(grid,p);
        int width=block.x_end-block.x_begin;
        for(int y=block.y_begin;y<block.y_end;y++)
            for(int x=block.x_begin;x<block.x_end;x++)
                full[(size_t)y*(grid.x_size+1)+x]=
                    collected[offsets[p]+(y-block.y_begin)*width+x-block.x_begin];
    }
    ofstream file(file_name);
    if(!file) throw runtime_error("Cannot open output file: "+file_name);
    file<<setprecision(17)<<"x,y,u,inside_D\n";
    for(int y=0;y<=grid.y_size;y++) for(int x=0;x<=grid.x_size;x++) {
        double xx=-4.0+x*grid.x_step, yy=-1.0+y*grid.y_step;
        bool outer=(x==0||y==0||x==grid.x_size||y==grid.y_size);
        double u=outer?sin(xx+yy):full[(size_t)y*(grid.x_size+1)+x];
        file<<xx<<','<<yy<<','<<u<<','<<inside_trape(xx,yy)<<'\n';
    }
    grid.profile.host_csv+=MPI_Wtime()-start;
}

static void select_device(int world_rank) {
    MPI_Comm local=MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,world_rank,MPI_INFO_NULL,&local);
    int local_rank=0;
    MPI_Comm_rank(local,&local_rank);
    MPI_Comm_free(&local);
    int n=0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    if(n<=0) throw runtime_error("No CUDA GPU available");
    CUDA_CHECK(cudaSetDevice(local_rank%n));
}

static void print_profile(const Grid& grid,double mpi_init_seconds,double total_seconds) {
    const Profile& p=grid.profile;
    const int fields=17;
    double values[fields]={p.cuda_alloc,p.cuda_free,p.gpu_prepare,p.gpu_vector_init,
        p.gpu_spmv,p.gpu_update,p.gpu_direction,p.gpu_reduce,
        p.gpu_halo_pack,p.gpu_halo_unpack,p.gpu_restart,
        p.gpu_h2d,p.gpu_d2h,p.mpi_halo,p.mpi_collective,p.mpi_gather,p.host_csv};
    double global[fields]={0};
    MPI_Allreduce(values,global,fields,MPI_DOUBLE,MPI_MAX,grid.comm);
    if(grid.rank==0) {
        cout<<"# mpi_init_s_rank0="<<mpi_init_seconds<<'\n';
        cout<<"# total_s_excluding_mpi_init_finalize="<<total_seconds<<'\n';
        cout<<"# PROFILE_MAX_PER_RANK_SECONDS (not additive)\n";
        cout<<"# cuda_alloc,cuda_free,gpu_prepare,gpu_vector_init,gpu_spmv,gpu_update,gpu_direction,gpu_reduce,gpu_halo_pack,gpu_halo_unpack,gpu_restart,gpu_h2d,gpu_d2h,mpi_halo,mpi_collective,mpi_gather,host_csv\n";
        cout<<"PROFILE";
        for(int i=0;i<fields;i++) cout<<','<<global[i];
        cout<<'\n';
    }
}

int main(int argc,char** argv) {
    auto mpi_start=chrono::steady_clock::now();
    MPI_Init(&argc,&argv);
    double mpi_init_seconds=chrono::duration<double>(chrono::steady_clock::now()-mpi_start).count();

    int rank=0,processes=1;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&processes);
    int x_size=80,y_size=80;
    string output_file;
    try {
        for(int argument=1;argument<argc;argument++) {
            string option=argv[argument++];
            if(argument>=argc) throw runtime_error("Missing value for "+option);
            if(option=="--m") x_size=stoi(argv[argument]);
            else if(option=="--n") y_size=stoi(argv[argument]);
            else if(option=="--output") output_file=argv[argument];
            else throw runtime_error("Unknown arg: "+option);
        }
        if(x_size<2||y_size<2) throw runtime_error("Invalid grid size");
        if(1LL*(x_size-1)*(y_size-1)<processes)
            throw runtime_error("More MPI processes than interior grid nodes");

        auto total_start=chrono::steady_clock::now();
        select_device(rank);
        Grid grid(x_size,y_size,processes);
        grid.allocate_device();
        double area=prepare_system(grid);

        MPI_Barrier(grid.comm);
        double start_time=MPI_Wtime();
        SolveResult result=solve_system(grid);
        double local_seconds=MPI_Wtime()-start_time;
        double elapsed_seconds=0.0;
        MPI_Allreduce(&local_seconds,&elapsed_seconds,1,MPI_DOUBLE,MPI_MAX,grid.comm);

        if(!output_file.empty()) save_solution(grid,output_file);
        grid.release_device();

        MPI_Barrier(grid.comm);
        double total_local=chrono::duration<double>(chrono::steady_clock::now()-total_start).count();
        double total_seconds=0.0;
        MPI_Allreduce(&total_local,&total_seconds,1,MPI_DOUBLE,MPI_MAX,grid.comm);

        bool success=result.converged && abs(area-15.0)<1e-7;
        int local_success=success?1:0,global_success=0;
        MPI_Allreduce(&local_success,&global_success,1,MPI_INT,MPI_MIN,grid.comm);
        if(grid.rank==0) {
            cout<<setprecision(12)
                <<x_size<<','<<y_size<<','<<processes<<','
                <<grid.x_blocks<<','<<grid.y_blocks<<','
                <<result.iterations<<','<<elapsed_seconds<<','
                <<result.last_step<<','<<result.restarts<<','
                <<global_success<<'\n';
        }
        print_profile(grid,mpi_init_seconds,total_seconds);
        MPI_Comm_free(&grid.comm);
        auto finalize_start=chrono::steady_clock::now();
        MPI_Finalize();
        double finalize_seconds=chrono::duration<double>(chrono::steady_clock::now()-finalize_start).count();
        if(rank==0) cout<<"# mpi_finalize_s_rank0="<<finalize_seconds<<'\n';
        return global_success?0:2;
    } catch(const exception& error) {
        cerr<<"MPI rank "<<rank<<": "<<error.what()<<'\n';
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
}

