#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
 
 
__global__ void matmul_kernel(int n, float * A, float * B, float * C) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
 
    if (i < n && j < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += A[i * n + k] * B[k * n + j];
        }
        C[i * n + j] = sum;
    }
}
 
void matmul(int n, float * A, float * B, float * C) {
    dim3 block(16, 16);
    dim3 grid((n + block.x - 1) / block.x,
              (n + block.y - 1) / block.y);
 
    matmul_kernel<<<grid, block>>>(n, A, B, C);
    cudaDeviceSynchronize();
}