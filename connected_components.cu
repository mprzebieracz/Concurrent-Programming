#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
 
#define BLOCK_SIZE 256
 
__global__ void init_kernel(int n, int *cc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
 
    cc[idx] = idx;
}
 
__global__ void cc_kernel(int m, const int *edges, int *cc, int *changed, int direction) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m) return;
 
    int u = edges[2 * idx];
    int v = edges[2 * idx + 1];
 
    int p_u = cc[u];
    int p_v = cc[v];
 
    if (p_u != p_v) {
        int mx = max(p_u, p_v);
        int mn = min(p_u, p_v);
 
        if (direction) {
            int old = atomicMin(&cc[mx], mn);
            if (old > mn) {
                *changed = 1;
            }
        }
        else {
            int old = atomicMax(&cc[mn], mx);
            if (old < mx) {
                *changed = 1;
            }
        }
    }
}
 
__global__ void compress_kernel(int n, int *cc, int *changed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
 
    if (cc[idx] != cc[cc[idx]]) {
        cc[idx] = cc[cc[idx]];
        *changed = 1;
    }
}
 
void find_cc(int n, int m, int* edges, int* cc) {
    int numBlocksN = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int numBlocksM = (m > 0) ? (m + BLOCK_SIZE - 1) / BLOCK_SIZE : 1;
 
    srand(time(NULL));
 
    init_kernel<<<numBlocksN, BLOCK_SIZE>>>(n, cc);
 
    int *dq;
    cudaMalloc(&dq, sizeof(int));
 
    int q = 1;
    while (q) {
        q = 0;
        cudaMemset(dq, 0, sizeof(int));
 
        int direction = rand() % 2;
 
        cc_kernel<<<numBlocksM, BLOCK_SIZE>>>(m, edges, cc, dq, direction);
        compress_kernel<<<numBlocksN, BLOCK_SIZE>>>(n, cc, dq);
 
        cudaMemcpy(&q, dq, sizeof(int), cudaMemcpyDeviceToHost);
    }
 
    cudaFree(dq);
}