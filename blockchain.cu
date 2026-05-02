#include <bits/stdc++.h>
#include <cuda_runtime.h>
 
using namespace std;
 
static constexpr int maxBlockLength = 100000;
 
constexpr int64_t ROUNDS = 1024;
 
struct Hash {
    uint32_t h[4];
    __host__ __device__ Hash() {}
    __host__ __device__ Hash(uint32_t v) {
        h[0]=h[1]=h[2]=h[3]=v;
    }
    __host__ __device__ Hash(uint32_t v1, uint32_t v2, uint32_t v3, uint32_t v4) {
        h[0]=v1; h[1]=v2; h[2]=v3; h[3]=v4;
    }
    __host__ __device__ uint32_t& operator[](int idx) { return h[idx]; }
    __host__ __device__ uint32_t operator[](int idx) const { return h[idx]; }
    __host__ __device__ void print() {
        uint8_t* data = reinterpret_cast<uint8_t*>(h);
        for (int i=0; i<16; ++i)
            printf("%02x",data[i]);
        printf("\n");
    }
};
 
struct Seed {
    uint32_t w[4];
};
 
struct Result {
    int found;
    Seed seed;
    Hash hash;
};
 
__device__ inline constexpr uint32_t rotl(uint32_t value, uint32_t amount) {
    return (value << amount) | (value >> (32-amount));
}
 
__constant__ constexpr uint32_t k[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};
 
__constant__ constexpr uint32_t s[64] = {
    7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,
    5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,
    4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,
    6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21
};
 
__device__ void md5_transform(uint32_t * h, const uint32_t* M) {
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
 
    for (uint32_t i=0; i<64; ++i) {
        uint32_t F, g;
        if (i<16) {
            F = (b & c) | (~b & d);
            g = i;
        } else if (i<32) {
            F = (d & b) | (~d & c);
            g = (5*i+1) & 0xf;
        } else if (i<48) {
            F = b ^ c ^ d;
            g = (3*i+5) & 0xf;
        } else {
            F = c ^ (b | ~d);
            g = (7*i) & 0xf;
        }
 
        F = F + a + k[i] + M[g];
        a = d;
        d = c;
        c = b;
        b = b + rotl(F, s[i]);
    }
 
    h[0]+=a;
    h[1]+=b;
    h[2]+=c;
    h[3]+=d;
}
 
__device__ Hash md5_device(const Hash* prev_hash, const Seed* seed, const uint8_t* msg, int msg_len) {
    Hash h(0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476);
 
    uint64_t total_len = msg_len + 32;
    uint64_t numBlocks = (total_len + 1 + 8 + 63) / 64;
 
    uint32_t block[16];
    for (uint64_t b = 0; b < numBlocks; b++) {
        for(int i = 0; i < 16; i++) block[i] = 0;
 
        uint64_t block_start = b * 64;
 
        if (b == 0) {
            block[0] = (*prev_hash)[0];
            block[1] = (*prev_hash)[1];
            block[2] = (*prev_hash)[2];
            block[3] = (*prev_hash)[3];
 
            block[4] = (*seed).w[0];
            block[5] = (*seed).w[1];
            block[6] = (*seed).w[2];
            block[7] = (*seed).w[3];
 
            for (int i = 8; i < 16; i++) {
                uint32_t packed = 0;
                for (int j = 0; j < 4; j++) {
                    uint64_t global_idx = block_start + (i * 4) + j;
                    if (global_idx < total_len) {
                        packed |= (uint32_t)(msg[global_idx - 32]) << (j * 8);
                    }
                    else if (global_idx == total_len) {
                        packed |= 0x80 << (j * 8);
                    }
                }
                block[i] = packed;
            }
        }
        else {
            for (int i = 0; i < 16; i++) {
                uint32_t packed = 0;
                for (int j = 0; j < 4; j++) {
                    uint64_t global_idx = block_start + (i * 4) + j;
                    if (global_idx < total_len) {
                        packed |= (uint32_t)(msg[global_idx - 32]) << (j * 8);
                    } else if (global_idx == total_len) {
                        packed |= 0x80 << (j * 8);
                    }
                }
                block[i] = packed;
            }
        }
 
        if (b == numBlocks - 1) {
            uint64_t bit_len = total_len * 8;
            block[14] = (uint32_t)(bit_len);
            block[15] = (uint32_t)(bit_len >> 32);
        }
 
        md5_transform(h.h, block);
    }
 
    return h;
}
 
__device__ bool checkHash(const Hash& h1, int T) {
    int bits = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t word = h1[i];
        #pragma unroll
        for (int byte_idx = 0; byte_idx < 4; byte_idx++) {
            uint8_t byte = (word >> (byte_idx * 8)) & 0xFF;
            for (int k = 7; k >= 0; k--) {
                if ((byte >> k) & 1) return false;
                if (++bits >= T) return true;
            }
        }
    }
    return bits >= T;
}
 
 
__device__ __host__ inline void getSeed(uint32_t* s, const uint32_t* base, uint64_t offset) {
    uint64_t sum = (uint64_t)base[0] + (offset & 0xFFFFFFFF);
    s[0] = (uint32_t)sum;
    uint64_t carry = sum >> 32;
 
    sum = (uint64_t)base[1] + (offset >> 32) + carry;
    s[1] = (uint32_t)sum;
    carry = sum >> 32;
 
    sum = (uint64_t)base[2] + carry;
    s[2] = (uint32_t)sum;
    s[3] = base[3] + (uint32_t)(sum >> 32);
}
 
__global__ void seed_kernel(Seed base, Hash prev_hash, int T, const uint8_t * msg, int msg_len, Result* result) {
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = gridDim.x * blockDim.x;
 
    uint64_t end = ROUNDS * stride;
 
    for (uint64_t idx = tid; idx < end; idx += stride) {
        if (*((volatile int*)&result->found)) return;
 
        uint32_t s[4];
        getSeed(s, base.w, idx);
        Seed seed = {s[0], s[1], s[2], s[3]};
 
        Hash h = md5_device(&prev_hash, &seed, msg, msg_len);
 
        if (checkHash(h, T)) {
            if (atomicExch(&result->found, 1) == 0) {
                result->seed = seed;
                result->hash = h;
            }
            return;
        }
    }
}
 
constexpr int64_t NUM_BLOCKS = 512;
constexpr int64_t NUM_THREADS = 256;
 
 
int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);
 
    int z, t;
    cin >> z >> t;
 
    string xd; getline(cin, xd);
 
    vector<string> messages(z);
    for (int i = 0; i < z; i++) {
        getline(cin, messages[i]);
    }
 
    Result* d_result;
    uint8_t* d_msg;
    cudaMalloc(&d_result, sizeof(Result));
    cudaMalloc(&d_msg, maxBlockLength);
 
    Hash prev_hash(0, 0, 0, 0);
 
    for (int i = 0; i < z; i++) {
        const string& msg = messages[i];
        size_t msg_len = msg.size();
 
        cudaMemcpy(d_msg, msg.data(), msg_len, cudaMemcpyHostToDevice);
        cudaMemset(d_result, 0, sizeof(Result));
        Seed base_seed = {0, 0, 0, 0};
 
        while (1) {
            seed_kernel<<<NUM_BLOCKS, NUM_THREADS>>>(base_seed, prev_hash, t, d_msg, msg_len, d_result);
 
            Result h_result;
            cudaMemcpy(&h_result, d_result, sizeof(Result), cudaMemcpyDeviceToHost);
 
            if (h_result.found) {
                Hash seed{h_result.seed.w[0], h_result.seed.w[1], h_result.seed.w[2], h_result.seed.w[3]};
                seed.print();
                prev_hash = h_result.hash;
                break;
            }
            else {
                uint64_t increment = NUM_BLOCKS * NUM_THREADS * ROUNDS;
                uint32_t s[4];
                getSeed(s, base_seed.w, increment);
                base_seed = {s[0], s[1], s[2], s[3]};
            }
        }
    }
 
}