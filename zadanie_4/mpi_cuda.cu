#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include <cuda_runtime.h>
#include "common.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <limits>
#include <climits>
#include <chrono>
#include <sstream>
#include <cstring>

static void check(cudaError_t e,const char* expr) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(expr)+": "+cudaGetErrorString(e));
}
#define CUDA(x) check((x),#x)
const int BLOCK=256, MAX_BLOCKS=4096;
enum Phase { INIT_KERNEL, PACK, STENCIL, DOT_FIRST, DOT_LAST, UPDATE,
             PRECOND, DIRECTION, RESIDUAL, H2D, D2H, MPI_HALO, MPI_REDUCE,
             INIT_WALL, SOLVE_WALL, CLEANUP, PHASES };
const char* names[PHASES]={"init_kernel","pack","stencil","dot_first","dot_last","update",
    "precondition","direction","residual","h2d","d2h","mpi_halo","mpi_reduce",
    "initialization","solve","cleanup"};
struct Timer {
    double t[PHASES];
    Timer(){std::fill(t,t+PHASES,0.0);}
    template<class F> void kernel(Phase p,F f) {
        double s=MPI_Wtime(); f(); CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        t[p]+=MPI_Wtime()-s;
    }
    void copy(Phase p,void* d,const void* s,size_t bytes,cudaMemcpyKind k) {
        double a=MPI_Wtime(); CUDA(cudaMemcpy(d,s,bytes,k)); t[p]+=MPI_Wtime()-a;
    }
};
static int blocks(int n) {return std::min(MAX_BLOCKS,(n-1)/BLOCK+1);}
__global__ void setup(double *diag,double *B,double *w,double *r,double *z,double *p,
                      int n,int nx,int i0,int j0,int M,int N,
                      double hx,double hy,double ix,double iy,double eps) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) {
        int i=k%nx+i0,j=k/nx+j0;
        double d,b;
        coefficients(i,j,M,N,hx,hy,ix,iy,eps,d,b);
        diag[k]=d; B[k]=r[k]=b; w[k]=0; p[k]=z[k]=b/d;
    }
}
__global__ void pack(const double* u,double* s,int nx,int ny) {
    int n=2*(nx+ny);
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) {
        if(k<ny) s[k]=u[k*nx];
        else if(k<2*ny) s[k]=u[(k-ny)*nx+nx-1];
        else if(k<2*ny+nx) s[k]=u[k-2*ny];
        else s[k]=u[(ny-1)*nx+k-2*ny-nx];
    }
}
__global__ void stencil(const double* u,const double* d,double* au,
                        const double* h,int n,int nx,int ny,double ix,double iy) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) {
        int i=k%nx,j=k/nx;
        double a=d[k]*u[k];
        a-=ix*(i?u[k-1]:h[j]);
        a-=ix*(i<nx-1?u[k+1]:h[ny+j]);
        a-=iy*(j?u[k-nx]:h[2*ny+i]);
        a-=iy*(j<ny-1?u[k+nx]:h[2*ny+nx+i]);
        au[k]=a;
    }
}
// Warp shuffle uses registers only (available since compute capability 3.0).
// Every warp writes one partial to global memory; a second kernel reduces partials.
__device__ inline double warp_sum(double v) {
    for(int d=16;d>0;d/=2) v+=__shfl_down(v,d);
    return v;
}
__global__ void dot_partial(const double* a,const double* b,double* out,int n) {
    double v=0;
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x)
        v+=a[k]*b[k];
    v=warp_sum(v);
    if((threadIdx.x&31)==0) out[blockIdx.x*(blockDim.x/32)+threadIdx.x/32]=v;
}
__global__ void dot_last(const double* a,double* out,int n) {
    double v=0;
    for(int k=threadIdx.x;k<n;k+=blockDim.x) v+=a[k];
    v=warp_sum(v);
    if((threadIdx.x&31)==0) out[threadIdx.x/32]=v;
}
__global__ void update(double* w,double* r,const double* p,const double* Ap,int n,double alpha) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) {
        w[k]+=alpha*p[k]; r[k]-=alpha*Ap[k];
    }
}
__global__ void precondition(const double* r,const double* diag,double* z,int n) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) z[k]=r[k]/diag[k];
}
__global__ void direction(double* p,const double* z,int n,double beta) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) p[k]=z[k]+beta*p[k];
}
__global__ void residual(const double* B,const double* Aw,double* r,int n) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<n;k+=blockDim.x*gridDim.x) r[k]=B[k]-Aw[k];
}

struct GPUProblem {
    int M,N,rank,size,n,ng,nh,npart;
    Domain d;
    double hx,hy,ix,iy,eps;
    double *diag,*B,*w,*r,*z,*p,*Ap,*hs,*hr,*partial,*last;
    std::vector<double> send,recv;
    Timer &tm;
    GPUProblem(int m,int nn,int rk,int sz,Timer& t)
      :M(m),N(nn),rank(rk),size(sz),d(m,nn,rk,sz,MPI_PROC_NULL),
       hx(5.0/m),hy(5.0/nn),ix(1/(hx*hx)),iy(1/(hy*hy)),
       eps(std::pow(std::max(hx,hy),2)),tm(t) {
        long long count=1LL*d.nx*d.ny;
        if(count>INT_MAX-MAX_BLOCKS*BLOCK || count<=0) throw std::runtime_error("Local domain too large");
        n=int(count); ng=blocks(n); nh=2*(d.nx+d.ny); npart=ng*(BLOCK/32);
        size_t bytes=size_t(n)*sizeof(double), free0,total0;
        CUDA(cudaMemGetInfo(&free0,&total0));
        size_t requested=7*bytes+sizeof(double)*(2*size_t(nh)+npart+BLOCK/32);
        std::cout<<"rank="<<rank<<" gpu_free_bytes="<<free0<<" gpu_total_bytes="<<total0
                 <<" gpu_allocated_bytes="<<requested
                 <<" gpu_allocated_fraction="<<double(requested)/total0<<std::endl;
        if(requested>free0) throw std::runtime_error("Insufficient GPU memory");
        alloc(diag,n); alloc(B,n); alloc(w,n); alloc(r,n); alloc(z,n); alloc(p,n); alloc(Ap,n);
        alloc(hs,nh); alloc(hr,nh); alloc(partial,npart); alloc(last,BLOCK/32);
        send.resize(nh); recv.assign(nh,0.0);
        CUDA(cudaMemset(hr,0,size_t(nh)*sizeof(double)));
        tm.kernel(INIT_KERNEL,[&](){
            setup<<<ng,BLOCK>>>(diag,B,w,r,z,p,n,d.nx,d.i0,d.j0,M,N,hx,hy,ix,iy,eps);
        });
    }
    static void alloc(double*& a,int n){CUDA(cudaMalloc((void**)&a,size_t(n)*sizeof(double)));}
    // Host-staged halo exchange; receives on MPI_PROC_NULL retain zero.
    void apply(const double* u,double* au) {
        if(size>1) {
            tm.kernel(PACK,[&](){pack<<<blocks(nh),BLOCK>>>(u,hs,d.nx,d.ny);});
            tm.copy(D2H,send.data(),hs,size_t(nh)*sizeof(double),cudaMemcpyDeviceToHost);
            double s=MPI_Wtime();
            int nx=d.nx,ny=d.ny;
            MPI_Sendrecv(send.data(),ny,MPI_DOUBLE,d.left,0,recv.data()+ny,ny,MPI_DOUBLE,d.right,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+ny,ny,MPI_DOUBLE,d.right,1,recv.data(),ny,MPI_DOUBLE,d.left,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+2*ny,nx,MPI_DOUBLE,d.down,2,recv.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,2,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,3,recv.data()+2*ny,nx,MPI_DOUBLE,d.down,3,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            tm.t[MPI_HALO]+=MPI_Wtime()-s;
            tm.copy(H2D,hr,recv.data(),size_t(nh)*sizeof(double),cudaMemcpyHostToDevice);
        }
        tm.kernel(STENCIL,[&](){stencil<<<ng,BLOCK>>>(u,diag,au,hr,n,d.nx,d.ny,ix,iy);});
    }
    double dot(const double* a,const double* b) {
        tm.kernel(DOT_FIRST,[&](){dot_partial<<<ng,BLOCK>>>(a,b,partial,n);});
        tm.kernel(DOT_LAST,[&](){dot_last<<<1,BLOCK>>>(partial,last,npart);});
        double tmp[BLOCK/32];
        tm.copy(D2H,tmp,last,sizeof(tmp),cudaMemcpyDeviceToHost);
        double local=0,global=0;
        for(int i=0;i<BLOCK/32;++i) local+=tmp[i];
        double s=MPI_Wtime();
        MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        tm.t[MPI_REDUCE]+=MPI_Wtime()-s;
        return global;
    }
    double norm(const double* a){return std::sqrt(dot(a,a)*hx*hy);}
    void dump(const std::string& prefix) {
        if(1LL*(M-1)*(N-1)>1000000) throw std::runtime_error("Dump only allowed for small grids");
        std::vector<double> data(n);
        CUDA(cudaMemcpy(data.data(),w,size_t(n)*sizeof(double),cudaMemcpyDeviceToHost));
        std::ostringstream path; path<<prefix<<".rank"<<rank<<".csv";
        std::ofstream out(path.str().c_str());
        if(!out) throw std::runtime_error("Cannot write solution");
        out<<"i,j,w\n"<<std::setprecision(17);
        for(int k=0;k<n;++k) out<<d.i0+k%d.nx<<","<<d.j0+k/d.nx<<","<<data[k]<<"\n";
    }
    void release(){
        double* arrays[]={diag,B,w,r,z,p,Ap,hs,hr,partial,last};
        for(size_t i=0;i<sizeof(arrays)/sizeof(arrays[0]);++i) CUDA(cudaFree(arrays[i]));
    }
};
int main(int argc,char** argv) {
    typedef std::chrono::steady_clock Clock;
    auto mpi_start=Clock::now();
    MPI_Init(&argc,&argv);
    double mpi_init=std::chrono::duration<double>(Clock::now()-mpi_start).count();
    int rank,size; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&size);
    int status=0;
    try {
        int M=argc>1?std::stoi(argv[1]):80,N=argc>2?std::stoi(argv[2]):M;
        int steps=argc>3?std::stoi(argv[3]):0;
        double delta=argc>4?std::stod(argv[4]):1e-10, tol=argc>5?std::stod(argv[5]):1e-10;
        if(M<2 || N<2 || steps<0 || !(delta>0 && tol>0) ||
           1LL*(M-1)*(N-1)>INT_MAX-MAX_BLOCKS*BLOCK)
            throw std::invalid_argument("Invalid grid, steps or tolerances");
        int max_iter=(M-1)*(N-1);
        if(steps>max_iter) throw std::invalid_argument("steps exceeds unknown count");
        MPI_Barrier(MPI_COMM_WORLD);
        double t0=MPI_Wtime();
        Timer tm;
        MPI_Comm local;
        MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
        int lr,ls; MPI_Comm_rank(local,&lr); MPI_Comm_size(local,&ls);
        int count=0;CUDA(cudaGetDeviceCount(&count));
        if(count==0 || (count!=1 && lr>=count)) throw std::runtime_error("Insufficient visible GPUs");
        int device=count==1?0:lr;
        CUDA(cudaSetDevice(device));
        CUDA(cudaFree(0));
        char bus[32]={0};
        CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),device));
        std::vector<char> buses(ls*32,0);
        MPI_Allgather(bus,32,MPI_CHAR,buses.data(),32,MPI_CHAR,local);
        for(int i=0;i<ls;++i) for(int j=i+1;j<ls;++j)
            if(std::strcmp(&buses[i*32],&buses[j*32])==0)
                throw std::runtime_error("Two MPI ranks selected the same physical GPU");
        MPI_Comm_free(&local);
        cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,device));
        char host[MPI_MAX_PROCESSOR_NAME];int len;
        MPI_Get_processor_name(host,&len);
        std::cout<<"rank="<<rank<<" host="<<host<<" device="<<device
                 <<" pci="<<bus<<" gpu="<<prop.name<<" cc="<<prop.major<<"."<<prop.minor<<std::endl;
        GPUProblem pb(M,N,rank,size,tm);
        double rz=pb.dot(pb.r,pb.z), norm_b=pb.norm(pb.B), rn=pb.norm(pb.r);
        double un=std::numeric_limits<double>::infinity();
        tm.t[INIT_WALL]=MPI_Wtime()-t0;
        double ts=MPI_Wtime();
        int it=0;
        int limit=steps?steps:max_iter;
        while(it<limit && (steps || rn>tol*std::max(norm_b,1e-30) || un>=delta)) {
            pb.apply(pb.p,pb.Ap);
            double den=pb.dot(pb.p,pb.Ap);
            if(!(den>0) || !std::isfinite(den) || !(rz>0)) throw std::runtime_error("PCG breakdown");
            double alpha=rz/den;
            tm.kernel(UPDATE,[&](){update<<<pb.ng,BLOCK>>>(pb.w,pb.r,pb.p,pb.Ap,pb.n,alpha);});
            ++it;
            un=std::abs(alpha)*pb.norm(pb.p);
            rn=pb.norm(pb.r);
            if(!steps && un<delta && rn<=tol*std::max(norm_b,1e-30)) break;
            if(it==limit) break;
            tm.kernel(PRECOND,[&](){precondition<<<pb.ng,BLOCK>>>(pb.r,pb.diag,pb.z,pb.n);});
            double next=pb.dot(pb.r,pb.z),beta=next/rz;
            tm.kernel(DIRECTION,[&](){direction<<<pb.ng,BLOCK>>>(pb.p,pb.z,pb.n,beta);});
            rz=next;
        }
        pb.apply(pb.w,pb.Ap);
        tm.kernel(RESIDUAL,[&](){residual<<<pb.ng,BLOCK>>>(pb.B,pb.Ap,pb.r,pb.n);});
        double rel=pb.norm(pb.r)/std::max(norm_b,1e-30);
        tm.t[SOLVE_WALL]=MPI_Wtime()-ts;
        int px=pb.d.px,py=pb.d.py;
        double hx=pb.hx,hy=pb.hy,eps=pb.eps;
        // Optional field export is outside the measured solve; reported separately.
        double elapsed_before_dump=MPI_Wtime()-t0;
        double dump_time=0;
        if(argc>6) {
            double s=MPI_Wtime(); pb.dump(argv[6]); dump_time=MPI_Wtime()-s;
        }
        double s=MPI_Wtime();pb.release();tm.t[CLEANUP]=MPI_Wtime()-s;
        double elapsed=elapsed_before_dump+tm.t[CLEANUP], max_elapsed=0;
        double maxima[PHASES],init_max=0,dump_max=0;
        MPI_Reduce(tm.t,maxima,PHASES,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&elapsed,&max_elapsed,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&mpi_init,&init_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&dump_time,&dump_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        bool converged=(rel<=tol && un<delta);
        if(rank==0) {
            std::cout<<std::setprecision(14)
              <<"variant=1.1 M="<<M<<" N="<<N<<" hx="<<hx<<" hy="<<hy
              <<" epsilon="<<eps<<" unknowns="<<max_iter<<"\n"
              <<"processes="<<size<<" gpus="<<size<<" decomposition="<<px<<"x"<<py<<"\n"
              <<"mode="<<(steps?"fixed_iterations":"convergence")<<" iterations="<<it
              <<" converged="<<(converged?1:0)<<" update_norm="<<un
              <<" recursive_residual_norm="<<rn<<" true_relative_residual="<<rel<<"\n"
              <<"elapsed_seconds="<<max_elapsed<<"\n"
              <<"time_mpi_init="<<init_max<<" time_dump="<<dump_max<<"\n";
            for(int j=0;j<PHASES;++j) std::cout<<"time_"<<names[j]<<"="<<maxima[j]<<"\n";
        }
        if(!steps && !converged) status=2;
    } catch(const std::exception& e) {
        std::cerr<<"Rank "<<rank<<" ERROR: "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);return 1;
    }
    auto finish=Clock::now();MPI_Finalize();
    if(rank==0) std::cout<<"time_mpi_finalize_rank0="<<
        std::chrono::duration<double>(Clock::now()-finish).count()<<std::endl;
    return status;
}
