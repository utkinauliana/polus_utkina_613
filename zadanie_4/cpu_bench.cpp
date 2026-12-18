#ifdef USE_MPI
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#endif
#ifdef USE_OMP
#include <omp.h>
#endif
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
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
enum Phase { INIT_KERNEL, PACK, STENCIL, DOT_FIRST, UPDATE, PRECOND, DIRECTION,
             RESIDUAL, MPI_HALO, MPI_REDUCE, INIT_WALL, SOLVE_WALL, CLEANUP, PHASES };
const char* names[PHASES]={"init_kernel","pack","stencil","dot_first","update",
    "precondition","direction","residual","mpi_halo","mpi_reduce",
    "initialization","solve","cleanup"};
struct Timer {
    double t[PHASES];
    Timer(){std::fill(t,t+PHASES,0.0);}
    template<class F> void run(Phase p,F f){double s=now();f();t[p]+=now()-s;}
};
struct CPUProblem {
    int M,N,rank,size,n;
    Domain d;
    double hx,hy,ix,iy,eps;
    std::vector<double> diag,B,w,r,z,p,Ap,send,recv;
    Timer &tm;
    CPUProblem(int m,int nn,int rk,int sz,int nullrank,Timer& t)
      :M(m),N(nn),rank(rk),size(sz),d(m,nn,rk,sz,nullrank),
       hx(5.0/m),hy(5.0/nn),ix(1/(hx*hx)),iy(1/(hy*hy)),
       eps(std::pow(std::max(hx,hy),2)),tm(t) {
        long long count=1LL*d.nx*d.ny;
        if(count>INT_MAX || count<=0) throw std::runtime_error("Local domain too large");
        n=int(count);
        diag.resize(n);B.resize(n);w.resize(n);r.resize(n);z.resize(n);p.resize(n);Ap.resize(n);
        send.resize(2*(d.nx+d.ny));recv.assign(send.size(),0);
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int j=0;j<d.ny;++j) for(int i=0;i<d.nx;++i) {
                int k=j*d.nx+i;
                coefficients(i+d.i0,j+d.j0,M,N,hx,hy,ix,iy,eps,diag[k],B[k]);
                w[k]=0;r[k]=B[k];p[k]=z[k]=r[k]/diag[k];
            }
    tm.t[INIT_KERNEL] += now() - phase_begin;
}
    }
    void apply(const std::vector<double>& u,std::vector<double>& au) {
        int nx=d.nx,ny=d.ny;
#ifdef USE_MPI
        if(size>1) {
            {
    double phase_begin = now();
                for(int j=0;j<ny;++j){send[j]=u[j*nx];send[ny+j]=u[j*nx+nx-1];}
                for(int i=0;i<nx;++i){send[2*ny+i]=u[i];send[2*ny+nx+i]=u[(ny-1)*nx+i];}
    tm.t[PACK] += now() - phase_begin;
}
            double s=now();
            MPI_Sendrecv(send.data(),ny,MPI_DOUBLE,d.left,0,recv.data()+ny,ny,MPI_DOUBLE,d.right,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+ny,ny,MPI_DOUBLE,d.right,1,recv.data(),ny,MPI_DOUBLE,d.left,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+2*ny,nx,MPI_DOUBLE,d.down,2,recv.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,2,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send.data()+2*ny+nx,nx,MPI_DOUBLE,d.up,3,recv.data()+2*ny,nx,MPI_DOUBLE,d.down,3,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            tm.t[MPI_HALO]+=now()-s;
        }
#endif
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int j=0;j<ny;++j) for(int i=0;i<nx;++i) {
                int k=j*nx+i;double a=diag[k]*u[k];
                a-=ix*(i?u[k-1]:recv[j]);
                a-=ix*(i<nx-1?u[k+1]:recv[ny+j]);
                a-=iy*(j?u[k-nx]:recv[2*ny+i]);
                a-=iy*(j<ny-1?u[k+nx]:recv[2*ny+nx+i]);
                au[k]=a;
            }
    tm.t[STENCIL] += now() - phase_begin;
}
    }
    double dot(const std::vector<double>& a,const std::vector<double>& b) {
        double local=0;
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for reduction(+:local) schedule(static)
#endif
            for(int k=0;k<n;++k) local+=a[k]*b[k];
    tm.t[DOT_FIRST] += now() - phase_begin;
}
#ifdef USE_MPI
        double global=0,s=now();
        MPI_Allreduce(&local,&global,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        tm.t[MPI_REDUCE]+=now()-s;return global;
#else
        return local;
#endif
    }
    double norm(const std::vector<double>& a){return std::sqrt(dot(a,a)*hx*hy);}
    void update(double alpha) {
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int k=0;k<n;++k){w[k]+=alpha*p[k];r[k]-=alpha*Ap[k];}
    tm.t[UPDATE] += now() - phase_begin;
}
    }
    void precondition() {
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int k=0;k<n;++k) z[k]=r[k]/diag[k];
    tm.t[PRECOND] += now() - phase_begin;
}
    }
    void direction(double beta) {
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int k=0;k<n;++k) p[k]=z[k]+beta*p[k];
    tm.t[DIRECTION] += now() - phase_begin;
}
    }
    void residual() {
        {
    double phase_begin = now();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
            for(int k=0;k<n;++k) r[k]=B[k]-Ap[k];
    tm.t[RESIDUAL] += now() - phase_begin;
}
    }
    void dump(const std::string& prefix) const {
        if(1LL*(M-1)*(N-1)>1000000) throw std::runtime_error("Dump only allowed for small grids");
        std::ostringstream path;path<<prefix<<".rank"<<rank<<".csv";
        std::ofstream out(path.str().c_str());if(!out) throw std::runtime_error("Cannot write solution");
        out<<"i,j,w\n"<<std::setprecision(17);
        for(int k=0;k<n;++k) out<<d.i0+k%d.nx<<","<<d.j0+k/d.nx<<","<<w[k]<<"\n";
    }
    void release(){
        std::vector<double>* arrays[]={&diag,&B,&w,&r,&z,&p,&Ap,&send,&recv};
        for(size_t i=0;i<sizeof(arrays)/sizeof(arrays[0]);++i) std::vector<double>().swap(*arrays[i]);
    }
};
int main(int argc,char** argv) {
    int rank=0,size=1,threads=1,nullrank=-1;
    double mpi_init=0,mpi_init_max=0;
#ifdef USE_MPI
    double tmi=now();
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if(provided<MPI_THREAD_FUNNELED){MPI_Abort(MPI_COMM_WORLD,1);return 1;}
    mpi_init=now()-tmi;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);MPI_Comm_size(MPI_COMM_WORLD,&size);nullrank=MPI_PROC_NULL;
#endif
#ifdef USE_OMP
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    int status=0;
    try {
        int M=argc>1?std::stoi(argv[1]):80,N=argc>2?std::stoi(argv[2]):M;
        int steps=argc>3?std::stoi(argv[3]):0;
        double delta=argc>4?std::stod(argv[4]):1e-10,tol=argc>5?std::stod(argv[5]):1e-10;
        if(M<2 || N<2 || steps<0 || !(delta>0 && tol>0) || 1LL*(M-1)*(N-1)>INT_MAX)
            throw std::invalid_argument("Invalid grid, steps or tolerances");
        int max_iter=(M-1)*(N-1);
        if(steps>max_iter) throw std::invalid_argument("steps exceeds unknown count");
#ifdef USE_MPI
        int tmin,threads_max;MPI_Allreduce(&threads,&tmin,1,MPI_INT,MPI_MIN,MPI_COMM_WORLD);
        MPI_Allreduce(&threads,&threads_max,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        if(tmin!=threads_max) throw std::runtime_error("Inconsistent OpenMP team size");
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        Timer tm;double t0=now();
        CPUProblem pb(M,N,rank,size,nullrank,tm);
        double rz=pb.dot(pb.r,pb.z),nb=pb.norm(pb.B),rn=pb.norm(pb.r);
        double un=std::numeric_limits<double>::infinity();
        tm.t[INIT_WALL]=now()-t0;
        int it=0,limit=steps?steps:max_iter;double ts=now();
        while(it<limit && (steps || rn>tol*std::max(nb,1e-30) || un>=delta)) {
            pb.apply(pb.p,pb.Ap);double den=pb.dot(pb.p,pb.Ap);
            if(!(den>0) || !std::isfinite(den) || !(rz>0)) throw std::runtime_error("PCG breakdown");
            double alpha=rz/den;pb.update(alpha);++it;un=std::abs(alpha)*pb.norm(pb.p);rn=pb.norm(pb.r);
            if(!steps && un<delta && rn<=tol*std::max(nb,1e-30)) break;
            if(it==limit) break;
            pb.precondition();double next=pb.dot(pb.r,pb.z);pb.direction(next/rz);rz=next;
        }
        pb.apply(pb.w,pb.Ap);pb.residual();double rel=pb.norm(pb.r)/std::max(nb,1e-30);
        tm.t[SOLVE_WALL]=now()-ts;
        int px=pb.d.px,py=pb.d.py;double hx=pb.hx,hy=pb.hy,eps=pb.eps;
        double elapsed=now()-t0,dump_time=0;
        if(argc>6){double s=now();pb.dump(argv[6]);dump_time=now()-s;}
        double s=now();pb.release();tm.t[CLEANUP]=now()-s;elapsed+=tm.t[CLEANUP];
        double maxima[PHASES],tmax=elapsed,dump_max=dump_time;
#ifdef USE_MPI
        MPI_Reduce(tm.t,maxima,PHASES,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&elapsed,&tmax,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&mpi_init,&mpi_init_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        MPI_Reduce(&dump_time,&dump_max,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
#else
        std::copy(tm.t,tm.t+PHASES,maxima);
#endif
        bool converged=(rel<=tol && un<delta);
        if(rank==0) {
            std::cout<<std::setprecision(14)<<"variant=1.1 M="<<M<<" N="<<N
                    <<" hx="<<hx<<" hy="<<hy<<" epsilon="<<eps<<" unknowns="<<max_iter<<"\n"
                    <<"processes="<<size<<" threads_per_process="<<threads<<" total_threads="<<size*threads
                    <<" decomposition="<<px<<"x"<<py<<"\n"
                    <<"mode="<<(steps?"fixed_iterations":"convergence")<<" iterations="<<it
                    <<" converged="<<(converged?1:0)<<" update_norm="<<un
                    <<" recursive_residual_norm="<<rn<<" true_relative_residual="<<rel<<"\n"
                    <<"elapsed_seconds="<<tmax<<"\n"
                    <<"time_mpi_init="<<mpi_init_max<<" time_dump="<<dump_max<<"\n";
            for(int j=0;j<PHASES;++j)std::cout<<"time_"<<names[j]<<"="<<maxima[j]<<"\n";
            std::cout<<"time_dot_last=0\ntime_h2d=0\ntime_d2h=0\n";
        }
        if(!steps && !converged)status=2;
    } catch(const std::exception& e) {
        std::cerr<<"Rank "<<rank<<" ERROR: "<<e.what()<<std::endl;
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#endif
        return 1;
    }
#ifdef USE_MPI
    double tf=now();MPI_Finalize();
    if(rank==0)std::cout<<"time_mpi_finalize_rank0="<<now()-tf<<std::endl;
#else
    std::cout<<"time_mpi_finalize_rank0=0\n";
#endif
    return status;
}
