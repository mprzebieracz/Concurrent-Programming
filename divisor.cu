#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
using llong = long long;
 
__global__ void smallest_divisor_kernel(llong * T, llong * R, int n) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;
 
    llong x = T[tid];
    if (x % 2 == 0) { R[tid] = 2; return; }
 
    const int small_primes[] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    for (int i = 0; i < 10; i++) {
        int p = small_primes[i];
        if ((llong)p * p > x) break;
        if (x % p == 0) { R[tid] = p; return; }
    }
 
    for (llong d = 37; d * d <= x; d += 2) {
        if (x % d == 0) { R[tid] = d; return; }
    }
 
    R[tid] = x;
}
 
int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(NULL);
 
    int t; cin >> t;
 
    vector<llong> T(t);
    for (int i = 0; i < t; i++) cin >> T[i];
    vector<llong> R(t);
 
    {
        int TPB = 128;
        int numB = (127+T.size())/128;
 
        llong * T_d;
        llong * R_d;
 
        cudaMalloc(&T_d, T.size() * sizeof(llong));
        cudaMalloc(&R_d, R.size() * sizeof(llong));
 
        cudaMemcpy(T_d, T.data(), T.size() * sizeof(llong), cudaMemcpyHostToDevice);
 
        smallest_divisor_kernel<<<numB, TPB>>>(T_d, R_d, T.size());
        cudaDeviceSynchronize();
        cudaMemcpy(R.data(), R_d, R.size() * sizeof(llong), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        for (auto r : R) {
            cout << r << "\n";
        }
    }
    return 0;
}