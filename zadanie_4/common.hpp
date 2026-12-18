#ifndef COMMON_HPP
#define COMMON_HPP
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstddef>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
struct Point { double x, y; };
// Exact clipping of a cell by the three half-planes of variant 1.1.
HD inline int clip_cell(const Point* in, int n, Point* out,
                        double a, double b, double c) {
    int m=0;
    for(int k=0;k<n;++k) {
        Point p=in[k], q=in[(k+1)%n];
        double fp=a*p.x+b*p.y+c, fq=a*q.x+b*q.y+c;
        bool ip=fp>=0, iq=fq>=0;
        if(ip!=iq) {
            double t=fp/(fp-fq);
            out[m++]=Point{p.x+t*(q.x-p.x), p.y+t*(q.y-p.y)};
        }
        if(iq) out[m++]=q;
    }
    return m;
}
HD inline double fraction(double x,double y,double hx,double hy) {
    const double l=x-hx/2, r=x+hx/2, b=y-hy/2, t=y+hy/2;
    // The full-cell and empty-cell tests avoid polygon clipping for interior cells.
    if(t<0 || 3*r-b+3<0 || -1.5*l-b+3<0) return 0;
    if(b>=0 && 3*l-t+3>=0 && -1.5*r-t+3>=0) return 1;
    Point a[12], z[12];
    a[0]=Point{l,b}; a[1]=Point{r,b}; a[2]=Point{r,t}; a[3]=Point{l,t};
    int n=clip_cell(a,4,z,0,1,0);
    n=clip_cell(z,n,a,3,-1,3);
    n=clip_cell(a,n,z,-1.5,-1,3);
    if(n<3) return 0;
    double area=0;
    for(int i=0;i<n;++i) {
        Point p=z[i], q=z[(i+1)%n]; area+=p.x*q.y-q.x*p.y;
    }
    double v=fabs(area)/(2*hx*hy);
    return v<0?0:(v>1?1:v);
}
HD inline void coefficients(int gi,int gj,int M,int N,double hx,double hy,
                            double invx,double invy,double eps,
                            double &diagonal,double &rhs) {
    double x=-2+hx*gi,y=-1+hy*gj;
    double f=fraction(x,y,hx,hy);
    double q=(1-f)/(eps*eps);
    diagonal=2*invx+2*invy+q;
    rhs=f+q*sin(x+y);
    if(gi==1) rhs+=invx*sin(-2+y);
    if(gi==M-1) rhs+=invx*sin((-2+hx*M)+y);
    if(gj==1) rhs+=invy*sin(x-1);
    if(gj==N-1) rhs+=invy*sin(x+(-1+hy*N));
}
struct Domain {
    int px,py,nx,ny,i0,j0,left,right,down,up;
    Domain(int M,int N,int rank,int size,int nullrank=-1) {
        px=py=0;
        double best=1e100;
        for(int a=1;a<=size;++a) {
            if(size%a) continue;
            int b=size/a;
            if(a>M || b>N) continue;
            int xmin=M/a,xmax=xmin+(M%a!=0);
            int ymin=N/b,ymax=ymin+(N%b!=0);
            if(double(xmin)/ymax<0.5 || double(xmax)/ymin>2.0) continue;
            double score=std::abs(std::log((double(M)/a)/(double(N)/b)));
            if(score<best) {best=score;px=a;py=b;}
        }
        if(!px) throw std::runtime_error("No valid decomposition");
        int cx=rank%px,cy=rank/px;
        nx=M/px+(cx<M%px)-(cx==px-1);
        ny=N/py+(cy<N%py)-(cy==py-1);
        i0=1+cx*(M/px)+std::min(cx,M%px);
        j0=1+cy*(N/py)+std::min(cy,N%py);
        if(nx<=0 || ny<=0) throw std::runtime_error("Empty domain");
        left=cx?rank-1:nullrank;
        right=cx<px-1?rank+1:nullrank;
        down=cy?rank-px:nullrank;
        up=cy<py-1?rank+px:nullrank;
    }
};
#endif
