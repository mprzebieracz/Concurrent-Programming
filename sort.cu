#include <bits/stdc++.h>
#include <cuda_runtime.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
 
using namespace std;
 
__global__ void mark_kernel(int n, int k, int * A, int * M) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    if (id >= n) return;
    int bit = (A[id] >> k) & 1;
    M[id] = 1 - bit;
}
 
 
__global__ void sort_kernel(int n, int k, int * A, int * B, int * M) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    if (id >= n) return;
    bool bit = (A[id] >> k) & 1;
 
    if (bit) {
        int total_zeros = M[n - 1];
        int ones_before = id - M[id];
        B[total_zeros + ones_before] = A[id];
    }
    else {
        int zeros_before = M[id] - 1;
        B[zeros_before] = A[id];
    }
}
 
void gpusort(int n, int * A) {
    int * B, * M;
    cudaMalloc(&B, n * sizeof(int));
    cudaMalloc(&M, n * sizeof(int));
 
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
 
    for (int b = 0; b < 32; b++) {
        mark_kernel<<<numBlocks, blockSize>>>(n, b, A, M);
        cudaDeviceSynchronize();
 
        thrust::inclusive_scan(thrust::device, M, M + n, M);
 
        sort_kernel<<<numBlocks, blockSize>>>(n, b, A, B, M);
        cudaDeviceSynchronize();
 
        swap(A, B);
    }
 
    cudaFree(B);
    cudaFree(M);
}