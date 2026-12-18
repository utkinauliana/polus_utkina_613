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
#include <omp.h>

// Variant 1.1: triangle (-1,0), (2,0), (0,3).
// Matrix-free diagonally preconditioned conjugate gradients.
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
    return std::max(0.0,std::min(1.0,std::abs(twice)/(2*hx*hy)));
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
        #pragma omp parallel for schedule(static)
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
    }
    void apply(const std::vector<double>& u, std::vector<double>& au) const {
        #pragma omp parallel for schedule(static)
        for(int j=1;j<N;++j) for(int i=1;i<M;++i) {
            int k=id(i,j);
            double a=diag[k]*u[k];
            if(i>1) a-=invx*u[id(i-1,j)];
            if(i<M-1) a-=invx*u[id(i+1,j)];
            if(j>1) a-=invy*u[id(i,j-1)];
            if(j<N-1) a-=invy*u[id(i,j+1)];
            au[k]=a;
        }
    }
    double norm(const std::vector<double>& v) const {
        long double s=0;
        #pragma omp parallel for reduction(+:s) schedule(static)
        for(long k=0;k<static_cast<long>(v.size());++k) s+=static_cast<long double>(v[k])*v[k];
        return std::sqrt(static_cast<double>(s*hx*hy));
    }
};

double dot(const std::vector<double>& a,const std::vector<double>& b) {
    long double s=0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for(long k=0;k<static_cast<long>(a.size());++k) s+=static_cast<long double>(a[k])*b[k];
    return static_cast<double>(s);
}

int main(int argc,char**argv) {
    try {
        const int M=argc>1?std::stoi(argv[1]):20;
        const int N=argc>2?std::stoi(argv[2]):M;
        // These tolerances are provisional engineering defaults, NOT approved requirements.
        const double delta=argc>3?std::stod(argv[3]):1e-10;
        const double relative_residual_tolerance=argc>4?std::stod(argv[4]):1e-10;
        if(!(delta>0 && relative_residual_tolerance>0)) throw std::invalid_argument("tolerances must be positive");
        const auto t0=std::chrono::steady_clock::now();
        Problem pb(M,N);
        std::vector<double> w(pb.nx*pb.ny,0),r=pb.B,z(r.size()),p(r.size()),Ap(r.size());
        #pragma omp parallel for schedule(static)
        for(long i=0;i<static_cast<long>(r.size());++i) p[i]=z[i]=r[i]/pb.diag[i];
        double rz=dot(r,z);
        const double norm_b=pb.norm(pb.B);
        double update_norm=std::numeric_limits<double>::infinity();
        double residual_norm=pb.norm(r);
        int it=0;
        const int max_iter=static_cast<int>(w.size());
        for(; it<max_iter && (residual_norm>relative_residual_tolerance*std::max(norm_b,1e-30) || update_norm>=delta);) {
            pb.apply(p,Ap);
            double den=dot(p,Ap);
            if(!(den>0) || !std::isfinite(den)) throw std::runtime_error("PCG breakdown");
            const double alpha=rz/den;
            #pragma omp parallel for schedule(static)
            for(long i=0;i<static_cast<long>(w.size());++i) {
                w[i]+=alpha*p[i];
                r[i]-=alpha*Ap[i];
            }
            ++it;
            update_norm=std::abs(alpha)*pb.norm(p);
            residual_norm=pb.norm(r);
            if(update_norm<delta && residual_norm<=relative_residual_tolerance*std::max(norm_b,1e-30)) break;
            #pragma omp parallel for schedule(static)
            for(long i=0;i<static_cast<long>(r.size());++i) z[i]=r[i]/pb.diag[i];
            double next_rz=dot(r,z);
            if(!(rz>0)) throw std::runtime_error("PCG invalid r.z");
            double beta=next_rz/rz;
            #pragma omp parallel for schedule(static)
            for(long i=0;i<static_cast<long>(p.size());++i) p[i]=z[i]+beta*p[i];
            rz=next_rz;
        }
        // Recompute the true residual, not just the recursively accumulated one.
        pb.apply(w,Ap);
        #pragma omp parallel for schedule(static)
        for(long i=0;i<static_cast<long>(r.size());++i) r[i]=pb.B[i]-Ap[i];
        double true_relres=pb.norm(r)/std::max(norm_b,1e-30);
        auto t1=std::chrono::steady_clock::now();
	int actual_threads = 0;

	#pragma omp parallel
	{
    	#pragma omp atomic
    	actual_threads++;
	}

	std::cout << "actual_threads=" << actual_threads << "\n";
        std::cout<<std::setprecision(14)
            <<"threads="<<omp_get_max_threads()<<"\n"
            <<"variant=1.1 M="<<M<<" N="<<N<<" hx="<<pb.hx<<" hy="<<pb.hy
            <<" epsilon="<<pb.epsilon<<" unknowns="<<w.size()<<"\n"
            <<"iterations="<<it<<" max_iterations="<<max_iter
            <<" update_norm="<<update_norm<<" recursive_residual_norm="<<residual_norm
            <<" true_relative_residual="<<true_relres<<"\n"
            <<"elapsed_seconds="<<std::chrono::duration<double>(t1-t0).count()<<"\n";
        if(true_relres>relative_residual_tolerance || update_norm>=delta) {
            std::cerr<<"WARNING: stop criteria were not both met\n";
            return 2;
        }
    } catch(const std::exception& e) {std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}

