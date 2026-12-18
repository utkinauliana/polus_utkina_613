#include <mpi.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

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

struct Domain {
    int px, py, nx, ny;
    int i0, j0;
    int left, right, down, up;
    Domain(int M, int N, int rank, int size) {
        int X = M;
        int Y = N;
        px = 0;
        py = 0;
        double best = 1e100;
        for (int a = 1; a <= size; ++a) {
            if (size % a != 0) continue;
            int b = size / a;
            if (a > X || b > Y) continue;
            int xmin = X / a;
            int xmax = xmin + (X % a != 0);
            int ymin = Y / b;
            int ymax = ymin + (Y % b != 0);
            if (double(xmin) / ymax < 0.5 ||
                double(xmax) / ymin > 2.0)
                continue;
            double score = std::abs(
                std::log((double(X) / a) /
                         (double(Y) / b))
            );
            if (score < best) {
                best = score;
                px = a;
                py = b;
            }
        }
        if (px == 0)
            throw std::runtime_error(
                "No valid decomposition"
            );
        int cx = rank % px;
        int cy = rank / px;
        nx = X / px + (cx < X % px);
        ny = Y / py + (cy < Y % py);
        i0 = 1 + cx * (X / px)
             + std::min(cx, X % px);
        j0 = 1 + cy * (Y / py)
             + std::min(cy, Y % py);
        if (cx == px - 1) --nx;
        if (cy == py - 1) --ny;

        if (nx <= 0 || ny <= 0)
            throw std::runtime_error("Empty domain");

        left = cx > 0
             ? rank - 1 : MPI_PROC_NULL;
        right = cx < px - 1
              ? rank + 1 : MPI_PROC_NULL;
        down = cy > 0
             ? rank - px : MPI_PROC_NULL;
        up = cy < py - 1
           ? rank + px : MPI_PROC_NULL;
    }
};
struct Problem {
    int M, N, nx, ny;
    double hx, hy, invx, invy, epsilon;
    Domain d;
    std::vector<double> Q, diag, B;
    int id(int i, int j) const {
        return j * nx + i;
    }
    double x(int i) const {
        return -2 + hx * i;
    }
    double y(int j) const {
        return -1 + hy * j;
    }
    double boundary(int i, int j) const {
        return std::sin(x(i) + y(j));
    }
    Problem(int m, int n, int rank, int size)
        : M(m), N(n),
          hx(5.0 / m), hy(5.0 / n),
          invx(1 / (hx * hx)),
          invy(1 / (hy * hy)),
          epsilon(std::pow(std::max(hx, hy), 2)),
          d(m, n, rank, size) {
        nx = d.nx;
        ny = d.ny;
        Q.resize(nx * ny);
        diag.resize(nx * ny);
        B.resize(nx * ny);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int gi = d.i0 + i;
                int gj = d.j0 + j;
                int k = id(i, j);
                double fraction = triangle_fraction(
                    x(gi), y(gj), hx, hy
                );
                Q[k] = (1 - fraction)
                       / (epsilon * epsilon);
                diag[k] = 2 * invx
                        + 2 * invy + Q[k];
                B[k] = fraction
                     + Q[k] * boundary(gi, gj);
                if (gi == 1)
                    B[k] += invx * boundary(0, gj);
                if (gi == M - 1)
                    B[k] += invx * boundary(M, gj);
                if (gj == 1)
                    B[k] += invy * boundary(gi, 0);
                if (gj == N - 1)
                    B[k] += invy * boundary(gi, N);
            }
        }
    }
    void apply(const std::vector<double>& u,
               std::vector<double>& au) const {
        std::vector<double> sl(ny), sr(ny);
        std::vector<double> rl(ny, 0), rr(ny, 0);
        std::vector<double> sd(nx), su(nx);
        std::vector<double> rd(nx, 0), ru(nx, 0);
        for (int j = 0; j < ny; ++j) {
            sl[j] = u[id(0, j)];
            sr[j] = u[id(nx - 1, j)];
        }
        for (int i = 0; i < nx; ++i) {
            sd[i] = u[id(i, 0)];
            su[i] = u[id(i, ny - 1)];
        }
        MPI_Sendrecv(
            sl.data(), ny, MPI_DOUBLE, d.left, 0,
            rr.data(), ny, MPI_DOUBLE, d.right, 0,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        MPI_Sendrecv(
            sr.data(), ny, MPI_DOUBLE, d.right, 1,
            rl.data(), ny, MPI_DOUBLE, d.left, 1,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        MPI_Sendrecv(
            sd.data(), nx, MPI_DOUBLE, d.down, 2,
            ru.data(), nx, MPI_DOUBLE, d.up, 2,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        MPI_Sendrecv(
            su.data(), nx, MPI_DOUBLE, d.up, 3,
            rd.data(), nx, MPI_DOUBLE, d.down, 3,
            MPI_COMM_WORLD, MPI_STATUS_IGNORE
        );
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                int k = id(i, j);
                double a = diag[k] * u[k];
                a -= invx * (
                    i > 0 ? u[id(i - 1, j)] : rl[j]
                );
                a -= invx * (
                    i < nx - 1
                    ? u[id(i + 1, j)] : rr[j]
                );
                a -= invy * (
                    j > 0 ? u[id(i, j - 1)] : rd[i]
                );
                a -= invy * (
                    j < ny - 1
                    ? u[id(i, j + 1)] : ru[i]
                );
                au[k] = a;
            }
        }
    }
    double norm(const std::vector<double>& v) const {
        long double local = 0;
        long double global = 0;
        #pragma omp parallel for reduction(+:local) schedule(static)
        for (size_t k = 0; k < v.size(); ++k)
            local += static_cast<long double>(v[k])
                   * v[k];
        MPI_Allreduce(
            &local, &global, 1,
            MPI_LONG_DOUBLE, MPI_SUM,
            MPI_COMM_WORLD
        );
        return std::sqrt(
            static_cast<double>(global * hx * hy)
        );
    }
};
double dot(const std::vector<double>& a,
           const std::vector<double>& b) {
    long double local = 0;
    long double global = 0;
    #pragma omp parallel for reduction(+:local) schedule(static)
    for (size_t k = 0; k < a.size(); ++k)
        local += static_cast<long double>(a[k]) * b[k];
    MPI_Allreduce(
        &local, &global, 1,
        MPI_LONG_DOUBLE, MPI_SUM,
        MPI_COMM_WORLD
    );
    return static_cast<double>(global);
}
int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        std::cerr << "ERROR: MPI_THREAD_FUNNELED not available\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    omp_set_dynamic(0);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int threads = 0;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    int min_threads = 0, max_threads = 0;
    MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (min_threads != max_threads || threads != omp_get_max_threads()) {
        if (rank == 0) std::cerr << "ERROR: unexpected OpenMP team size\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    int status = 0;
    try {
        int M = argc > 1 ? std::stoi(argv[1]) : 20;
        int N = argc > 2 ? std::stoi(argv[2]) : M;
        double delta =
            argc > 3 ? std::stod(argv[3]) : 1e-10;
        double relative_residual_tolerance =
            argc > 4 ? std::stod(argv[4]) : 1e-10;
        if (M < 2 || N < 2)
            throw std::invalid_argument(
                "M,N must be >= 2"
            );
        if (!(delta > 0 &&
              relative_residual_tolerance > 0))
            throw std::invalid_argument(
                "Tolerances must be positive"
            );
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        Problem pb(M, N, rank, size);
        std::vector<double> w(pb.nx * pb.ny, 0);
        std::vector<double> r = pb.B;
        std::vector<double> z(r.size());
        std::vector<double> p(r.size());
        std::vector<double> Ap(r.size());
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < r.size(); ++i)
            p[i] = z[i] = r[i] / pb.diag[i];
        double rz = dot(r, z);
        double norm_b = pb.norm(pb.B);
        double update_norm =
            std::numeric_limits<double>::infinity();
        double residual_norm = pb.norm(r);
        int it = 0;
        int max_iter = (M - 1) * (N - 1);
        while (
            it < max_iter &&
            (
                residual_norm >
                relative_residual_tolerance *
                std::max(norm_b, 1e-30)
                || update_norm >= delta
            )
        ) {
            pb.apply(p, Ap);
            double den = dot(p, Ap);
            if (!(den > 0) || !std::isfinite(den))
                throw std::runtime_error(
                    "PCG breakdown"
                );
            double alpha = rz / den;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < w.size(); ++i) {
                w[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
            }
            ++it;
            update_norm = std::abs(alpha) * pb.norm(p);
            residual_norm = pb.norm(r);
            if (
                update_norm < delta &&
                residual_norm <=
                relative_residual_tolerance *
                std::max(norm_b, 1e-30)
            )
                break;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < r.size(); ++i)
                z[i] = r[i] / pb.diag[i];
            double next_rz = dot(r, z);
            if (!(rz > 0))
                throw std::runtime_error(
                    "PCG invalid r.z"
                );
            double beta = next_rz / rz;
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < p.size(); ++i)
                p[i] = z[i] + beta * p[i];
            rz = next_rz;
        }
        pb.apply(w, Ap);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < r.size(); ++i)
            r[i] = pb.B[i] - Ap[i];
        double true_relres =
            pb.norm(r) / std::max(norm_b, 1e-30);
        double local_time = MPI_Wtime() - t0;
        double elapsed = 0;
        MPI_Reduce(
            &local_time, &elapsed, 1,
            MPI_DOUBLE, MPI_MAX, 0,
            MPI_COMM_WORLD
        );
        if (rank == 0) {
            std::cout << std::setprecision(14)
                << "variant=1.1"
                << " M=" << M
                << " N=" << N
                << " hx=" << pb.hx
                << " hy=" << pb.hy
                << " epsilon=" << pb.epsilon
                << " unknowns=" << max_iter << "\n"
                << "processes=" << size
                << " threads_per_process=" << threads
                << " total_threads=" << static_cast<long long>(size) * threads
                << " decomposition="
                << pb.d.px << "x" << pb.d.py << "\n"
                << "iterations=" << it
                << " max_iterations=" << max_iter
                << " update_norm=" << update_norm
                << " recursive_residual_norm="
                << residual_norm
                << " true_relative_residual="
                << true_relres << "\n"
                << "elapsed_seconds="
                << elapsed << "\n";
        }
        if (true_relres > relative_residual_tolerance
            || update_norm >= delta) {
            if (rank == 0)
                std::cerr
                    << "WARNING: stop criteria "
                    << "were not both met\n";
            status = 2;
        }
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank
                  << " ERROR: " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return status;
}
