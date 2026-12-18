#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Timings added to the original sequential solver; numerical arithmetic unchanged.
static double seconds_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double t_init_kernel=0,t_init_vector=0,t_stencil=0,t_norm=0,t_dot=0;
static double t_update=0,t_precondition=0,t_direction=0,t_residual=0;

// Variant 1.1: triangle (-1,0), (2,0), (0,3).
struct Point { double x, y; };
using Polygon = std::vector<Point>;

Polygon clip(const Polygon& in, double a, double b, double c) {
    // Retain a*x+b*y+c >= 0.
    Polygon out;
    if (in.empty()) return out;
    for (size_t k=0; k<in.size(); ++k) {
        const Point p=in[k], q=in[(k+1)%in.size()];
        const double fp=a*p.x+b*p.y+c, fq=a*q.x+b*q.y+c;
        const bool ip=fp>=0.0, iq=fq>=0.0;
        if (ip != iq) {
            const double t=fp/(fp-fq);
            out.push_back({p.x+t*(q.x-p.x),p.y+t*(q.y-p.y)});
        }
        if (iq) out.push_back(q);
    }
    return out;
}

double triangle_fraction(double x, double y, double hx, double hy) {
    Polygon p={{x-hx/2,y-hy/2},{x+hx/2,y-hy/2},
               {x+hx/2,y+hy/2},{x-hx/2,y+hy/2}};
    p=clip(p,0,1,0);             // y >= 0
    p=clip(p,3,-1,3);           // y <= 3(x+1)
    p=clip(p,-1.5,-1,3);        // y <= 3-1.5x
    if (p.size()<3) return 0.0;
    double twice=0;
    for (size_t i=0;i<p.size();++i) {
        const Point a=p[i], b=p[(i+1)%p.size()];
        twice+=a.x*b.y-b.x*a.y;
    }
    return std::max(0.0, std::min(1.0, std::abs(twice)/(2*hx*hy)));
}

struct Problem {
    int M,N,nx,ny;
    double hx,hy,invx,invy,epsilon;
    std::vector<double> Q,diag,B;
    int id(int i,int j) const { return (j-1)*nx+(i-1); }
    double x(int i) const {return -2+hx*i;}
    double y(int j) const {return -1+hy*j;}
    double boundary(int i,int j) const {return std::sin(x(i)+y(j));}
    explicit Problem(int m,int n) : M(m),N(n),nx(m-1),ny(n-1),hx(5.0/m),hy(5.0/n),
        invx(1/(hx*hx)),invy(1/(hy*hy)),epsilon(std::pow(std::max(hx,hy),2)),
        Q(nx*ny),diag(nx*ny),B(nx*ny) {
        if(M<2 || N<2) throw std::invalid_argument("M,N must be >= 2");
        double ts=seconds_now();
        for(int j=1;j<N;++j) for(int i=1;i<M;++i) {
            const int k=id(i,j);
            const double fraction=triangle_fraction(x(i),y(j),hx,hy);
            Q[k]=(1-fraction)/(epsilon*epsilon);
            diag[k]=2*invx+2*invy+Q[k];
            B[k]=fraction+Q[k]*boundary(i,j);
            if(i==1) B[k]+=invx*boundary(0,j);
            if(i==M-1) B[k]+=invx*boundary(M,j);
            if(j==1) B[k]+=invy*boundary(i,0);
            if(j==N-1) B[k]+=invy*boundary(i,N);
        }
        t_init_kernel+=seconds_now()-ts;
    }
    void apply(const std::vector<double>& u, std::vector<double>& au) const {
        double ts=seconds_now();
        for(int j=1;j<N;++j) for(int i=1;i<M;++i) {
            int k=id(i,j);
            double a=diag[k]*u[k];
            if(i>1) a-=invx*u[id(i-1,j)];
            if(i<M-1) a-=invx*u[id(i+1,j)];
            if(j>1) a-=invy*u[id(i,j-1)];
            if(j<N-1) a-=invy*u[id(i,j+1)];
            au[k]=a;
        }
        t_stencil+=seconds_now()-ts;
    }
    double norm(const std::vector<double>& v) const {
        double ts=seconds_now();
        long double s=0;
        for(double x:v) s+=static_cast<long double>(x)*x;
        double result=std::sqrt(static_cast<double>(s*hx*hy));
        t_norm+=seconds_now()-ts;
        return result;
    }
};

double dot(const std::vector<double>& a,const std::vector<double>& b) {
    double ts=seconds_now();
    long double s=0;
    for(size_t k=0;k<a.size();++k) s+=static_cast<long double>(a[k])*b[k];
    double result=static_cast<double>(s);
    t_dot+=seconds_now()-ts;
    return result;
}

int main(int argc,char**argv) {
    try {
        const int M=argc>1?std::stoi(argv[1]):20;
        const int N=argc>2?std::stoi(argv[2]):M;
        // These tolerances are provisional engineering defaults, NOT approved requirements.
        const double delta=argc>3?std::stod(argv[3]):1e-10;
        const double relative_residual_tolerance=argc>4?std::stod(argv[4]):1e-10;
        if(!(delta>0 && relative_residual_tolerance>0)) throw std::invalid_argument("tolerances must be positive");
        const int steps=argc>5?std::stoi(argv[5]):0;
        if(steps<0 || 1LL*(M-1)*(N-1)<steps) throw std::invalid_argument("Invalid fixed steps");
        const auto t0=std::chrono::steady_clock::now();
        Problem pb(M,N);
        std::vector<double> w(pb.nx*pb.ny,0),r=pb.B,z(r.size()),p(r.size()),Ap(r.size());
        double ts=seconds_now();
        for(size_t i=0;i<r.size();++i) p[i]=z[i]=r[i]/pb.diag[i];
        t_init_vector+=seconds_now()-ts;
        double rz=dot(r,z);
        const double norm_b=pb.norm(pb.B);
        double update_norm=std::numeric_limits<double>::infinity();
        double residual_norm=pb.norm(r);
        int it=0;
        const int max_iter=static_cast<int>(w.size());
        double init_time=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        double solve_start=seconds_now();
        for(; it<max_iter && (steps>0 ? it<steps : (residual_norm>relative_residual_tolerance*std::max(norm_b,1e-30) || update_norm>=delta));) {
            pb.apply(p,Ap);
            double den=dot(p,Ap);
            if(!(den>0) || !std::isfinite(den)) throw std::runtime_error("PCG breakdown");
            const double alpha=rz/den;
            ts=seconds_now();
            for(size_t i=0;i<w.size();++i) {
                w[i]+=alpha*p[i];
                r[i]-=alpha*Ap[i];
            }
            t_update+=seconds_now()-ts;
            ++it;
            update_norm=std::abs(alpha)*pb.norm(p);
            residual_norm=pb.norm(r);
            if((steps>0 && it==steps) || (steps==0 && update_norm<delta && residual_norm<=relative_residual_tolerance*std::max(norm_b,1e-30))) break;
            ts=seconds_now();
            for(size_t i=0;i<r.size();++i) z[i]=r[i]/pb.diag[i];
            t_precondition+=seconds_now()-ts;
            double next_rz=dot(r,z);
            if(!(rz>0)) throw std::runtime_error("PCG invalid r.z");
            double beta=next_rz/rz;
            ts=seconds_now();
            for(size_t i=0;i<p.size();++i) p[i]=z[i]+beta*p[i];
            t_direction+=seconds_now()-ts;
            rz=next_rz;
        }
        // Recompute the true residual, not just the recursively accumulated one.
        pb.apply(w,Ap);
        ts=seconds_now();
        for(size_t i=0;i<r.size();++i) r[i]=pb.B[i]-Ap[i];
        t_residual+=seconds_now()-ts;
        double true_relres=pb.norm(r)/std::max(norm_b,1e-30);
        double solve_time=seconds_now()-solve_start;
        auto t1=std::chrono::steady_clock::now();
        const size_t unknowns=w.size();
        bool converged=(true_relres<=relative_residual_tolerance && update_norm<delta);
        ts=seconds_now();
        std::vector<double>* arrays[]={&pb.Q,&pb.diag,&pb.B,&w,&r,&z,&p,&Ap};
        for(size_t k=0;k<sizeof(arrays)/sizeof(arrays[0]);++k) std::vector<double>().swap(*arrays[k]);
        double cleanup_time=seconds_now()-ts;
        double original_scope=std::chrono::duration<double>(t1-t0).count();
        std::cout<<std::setprecision(14)
            <<"variant=1.1 M="<<M<<" N="<<N<<" hx="<<pb.hx<<" hy="<<pb.hy
            <<" epsilon="<<pb.epsilon<<" unknowns="<<unknowns<<"\n"
            <<"mode="<<(steps?"fixed_iterations":"convergence")<<" converged="<<(converged?1:0)<<" iterations="<<it<<" max_iterations="<<max_iter
            <<" update_norm="<<update_norm<<" recursive_residual_norm="<<residual_norm
            <<" true_relative_residual="<<true_relres<<"\n"
            <<"elapsed_seconds="<<original_scope+cleanup_time<<"\n"
            <<"elapsed_original_scope_seconds="<<original_scope<<"\n"
            <<"time_initialization="<<init_time<<"\n"
            <<"time_init_kernel="<<t_init_kernel<<"\n"
            <<"time_init_vector="<<t_init_vector<<"\n"
            <<"time_solve="<<solve_time<<"\n"
            <<"time_stencil="<<t_stencil<<"\n"
            <<"time_dot_first="<<t_dot+t_norm<<"\n"
            <<"time_dot="<<t_dot<<"\n"
            <<"time_norm="<<t_norm<<"\n"
            <<"time_update="<<t_update<<"\n"
            <<"time_precondition="<<t_precondition<<"\n"
            <<"time_direction="<<t_direction<<"\n"
            <<"time_residual="<<t_residual<<"\n"
            <<"time_cleanup="<<cleanup_time<<"\n"
            <<"time_mpi_init=0\ntime_mpi_halo=0\ntime_mpi_reduce=0\ntime_h2d=0\ntime_d2h=0\n";
        if(steps==0 && !converged) {
            std::cerr<<"WARNING: stop criteria were not both met\n";
            return 2;
        }
    } catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
