#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
 
#define BLOCK_SIZE 256
#define OFFSET(n) ((n) >> 4)
 
__global__ void prescan_kernel(int n, int64_t * A, int64_t * S, int64_t * B) {
    extern __shared__ int64_t temp[];
    int block_offset = blockIdx.x * BLOCK_SIZE;
    int idx = threadIdx.x;
    int i = idx, j = idx + BLOCK_SIZE / 2;
 
    if (i + block_offset >= n) temp[i + OFFSET(i)] = 0;
    else temp[i + OFFSET(i)] = A[i + block_offset];
    if (j + block_offset >= n) temp[j + OFFSET(j)] = 0;
    else temp[j + OFFSET(j)] = A[j + block_offset];
 
    int d = 1;
    for (int num_t = BLOCK_SIZE / 2; num_t > 0; num_t >>= 1, d <<= 1) {
        __syncthreads();
        if (idx < num_t) {
            int i = d * (2 * idx + 1) - 1;
            int j = d * (2 * idx + 2) - 1;
            i += OFFSET(i);
            j += OFFSET(j);
            temp[j] += temp[i];
        }
    }
 
    __syncthreads();
    if (idx == 0) {
        int last_idx = BLOCK_SIZE - 1;
        last_idx += OFFSET(last_idx);
        B[blockIdx.x] = temp[last_idx];
        temp[last_idx] = 0;
    }
 
    d = BLOCK_SIZE / 2;
 
    for (int num_t = 1; num_t < BLOCK_SIZE; num_t <<= 1, d >>= 1) {
        __syncthreads();
        if (idx < num_t) {
            int i = d * (2 * idx + 1) - 1;
            int j = d * (2 * idx + 2) - 1;
            i += OFFSET(i);
            j += OFFSET(j);
            int64_t pom = temp[i];
            temp[i] = temp[j];
            temp[j] += pom;
        }
    }
 
    __syncthreads();
    i = idx;
    j = idx + BLOCK_SIZE / 2;
 
    int ri = i + block_offset;
    int rj = j + block_offset;
    if (ri >= n) return;
    S[ri] = temp[i + OFFSET(i)] + A[ri];
    if (rj >= n) return;
    S[rj] = temp[j + OFFSET(j)] + A[rj];
}
 
__global__ void block_add_kernel(int n, int64_t * S, int64_t * B) {
    int id = threadIdx.x + blockIdx.x * blockDim.x;
    if (blockIdx.x == 0) return;
    if (id < n) S[id] += B[blockIdx.x - 1];
}
 
 
void prefixsum(int n, int64_t * A, int64_t * S) {
    int numBlocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int sharedMemSize = (BLOCK_SIZE + OFFSET(BLOCK_SIZE)) * sizeof(int64_t);
    int numThreads = BLOCK_SIZE / 2;
 
    int64_t * B;
    cudaMalloc(&B, numBlocks * sizeof(int64_t));
 
    prescan_kernel<<<numBlocks, numThreads, sharedMemSize>>>(n, A, S, B);
    cudaDeviceSynchronize();
 
    int64_t * B_h = new int64_t[numBlocks];
    cudaMemcpy(B_h, B, numBlocks * sizeof(int64_t), cudaMemcpyDeviceToHost);
    for (int i = 1; i < numBlocks; i++) {
        B_h[i] += B_h[i - 1];
    }
    cudaMemcpy(B, B_h, numBlocks * sizeof(int64_t), cudaMemcpyHostToDevice);
    delete[] B_h;
 
    block_add_kernel<<<numBlocks, BLOCK_SIZE>>>(n, S, B);
    cudaDeviceSynchronize();
 
    cudaFree(B);
}