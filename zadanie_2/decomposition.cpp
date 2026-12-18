
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace std;

vector<int> split(int total, int parts) {
    vector<int> sizes(parts, total / parts);

    int remainder = total % parts;

    for (int i = 0; i < remainder; i++) {
        sizes[i]++;
    }

    return sizes;
}

int main(int argc, char* argv[]) {
    if (argc != 4) {
        cout << "Usage: ./decomposition M N P" << endl;
        return 1;
    }

    int M = stoi(argv[1]);
    int N = stoi(argv[2]);
    int P = stoi(argv[3]);

    if (M <= 0 || N <= 0 || P <= 0) {
        cout << "All parameters must be positive." << endl;
        return 1;
    }

    int bestPx = 0;
    int bestPy = 0;
    double bestScore = 1e100;

\
    for (int px = 1; px <= P; px++) {
        if (P % px != 0) {
            continue;
        }

        int py = P / px;

        vector<int> xs = split(M, px);
        vector<int> ys = split(N, py);

        bool valid = true;


        for (int x : xs) {
            for (int y : ys) {
                double ratio = double(x) / y;

                if (ratio < 0.5 || ratio > 2.0) {
                    valid = false;
                }
            }
        }

        if (!valid) {
            continue;
        }

        double score = abs(
            log((double(M) / px) / (double(N) / py))
        );

        if (score < bestScore) {
            bestScore = score;
            bestPx = px;
            bestPy = py;
        }
    }

    if (bestPx == 0) {
        cout << "No valid decomposition found." << endl;
        return 1;
    }

    vector<int> xs = split(M, bestPx);
    vector<int> ys = split(N, bestPy);

    cout << "Grid: " << M << " x " << N << endl;
    cout << "Processes: " << P << endl;
    cout << "Decomposition: " << bestPx
         << " x " << bestPy << endl << endl;

    int rank = 0;
    int total = 0;

    for (int j = 0; j < bestPy; j++) {
        for (int i = 0; i < bestPx; i++) {
            cout << "Process " << rank
                 << ": x = " << xs[i]
                 << ", y = " << ys[j] << endl;

            total += xs[i] * ys[j];
            rank++;
        }
    }

    cout << endl;
    cout << "Total nodes: " << total << endl;
    cout << "Expected nodes: " << M * N << endl;

    return 0;
}


