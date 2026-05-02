#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
using llong = long long;
 
 
__global__ void _3sum(const llong* A, int n, int* result) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n) return;
 
    if (atomicAdd(result, 0) != 0) return;
 
    llong target = -A[i];
    int left = 0, right = n - 1;
    while (left <= right) {
        llong sum = A[left] + A[right];
        if (sum == target) {
            atomicExch(result, 1);
            return;
        }
        else if (sum < target) {
            left++;
        }
        else {
            right--;
        }
    }
}
 
 
void solve() {
    int n; cin >> n;
    vector<llong> T(n);
    for (int i = 0; i < n; i++) cin >> T[i];
    sort(T.begin(), T.end());
 
    {
        llong *d_T;
        int *d_result;
        int h_result = 0;
 
        cudaMalloc(&d_T, n * sizeof(llong));
        cudaMalloc(&d_result, sizeof(int));
        cudaMemcpy(d_T, T.data(), n * sizeof(llong), cudaMemcpyHostToDevice);
        cudaMemcpy(d_result, &h_result, sizeof(int), cudaMemcpyHostToDevice);
 
        _3sum<<<(127 + n) / 128, 128>>>(d_T, n, d_result);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        cout << (h_result ? "YES\n" : "NO\n");
    }
}
 
int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(NULL);
 
    int t; cin >> t;
    while (t--) solve();
 
    return 0;
}