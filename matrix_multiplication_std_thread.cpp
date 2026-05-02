#include <iostream>
#include <vector>
#include <thread>
 
using Matrix = std::vector<std::vector<short>>;
using std::vector;
 
template<typename T>
std::istream& operator>>(std::istream& in, vector<vector<T>>& mat) {
    for (auto& row : mat) for (auto& elem : row) in >> elem;
    return in;
}
 
template<typename T>
std::ostream& operator<<(std::ostream& in, const vector<vector<T>>& mat) {
    for (auto& row : mat) {
        for (auto& elem : row) in << elem << " ";
        in << "\n";
    }
    return in;
}
 
vector<vector<long long>> operator*(const Matrix& A, const Matrix& B) {
    static constexpr int NUM_THREADS = 16;
    int n = A.size();
    int threads = std::min(NUM_THREADS, n);
    int part = (n + threads - 1) / threads;
 
    vector<vector<long long>> C(n, vector<long long>(n, 0));
 
    vector<vector<short>> BT(n, vector<short>(n));
    for (int k = 0; k < n; k++) {
        for (int j = 0; j < n; j++) {
            BT[j][k] = B[k][j];
        }
    }
 
    auto task = [&](int p) {
        int start = p * part;
        int end = std::min(start + part, n);
        for (int i = start; i < end; i++) {
            for (int j = 0; j < n; j++) {
                long long sum = 0;
                for (int k = 0; k < n; k++) {
                    sum += (int)A[i][k] * BT[j][k];
                }
                C[i][j] = sum;
            }
        }
    };
 
    vector<std::thread> T;
    for (int i = 0; i < threads; i++) T.emplace_back(task, i);
 
    for (auto& t : T) t.join();
 
    return C;
}
 
 
 
int main() {
    std::ios_base::sync_with_stdio(0);
    std::cin.tie(0);
    std::size_t n; std::cin >> n;
 
    Matrix A(n, vector<short>(n)), B(n, vector<short>(n));
 
    std::cin >> A >> B;
 
    auto C = A * B;
 
    std::cout << C;
 
    return 0;
}