#include <cuda_runtime.h>
#include "../cuda_error.cuh"

const int MAX_K = 5;
constexpr int BLOCKDIM = 32;

__global__ void conv1d_kernel(const float* u, const float* filter,
                              const float* bias, float* out,
                              int B, int L, int D, int K) {
    // TODO (Part 2.2): Implement!
    __shared__ float shared_filter[BLOCKDIM * MAX_K];

    int l = blockIdx.x * blockDim.x + threadIdx.x;  // sequence
    int d = blockIdx.y * blockDim.y + threadIdx.y;  // channel
    int b = blockIdx.z;   // batch dimension

    if (b >= B || d >= D || l >= L) return;  // Boundary check

    

    if (threadIdx.x == 0) {
        for (int k = 0; k < K; k++) {
            shared_filter[threadIdx.y * K + k] = filter[d * K + k];
        }
    }
    __syncthreads();

    const int pad = K / 2;  // Padding
    float acc = 0.0f;
    float signal;

    // Perform 1D convolution
    for (int k = 0; k < K; k++) {
        int pos = l - pad + k;
        if (pos >= 0 && pos < L){
            signal = u[b * D * L + d * L + pos];
        }
        else{
            signal = 0.0f;
        }
        acc += shared_filter[threadIdx.y * K + k] * signal;
    }

    out[b * D * L + d * L + l] = acc + bias[d];
}

inline void launch_kernel(const float* u, const float* filter,
                          const float* bias, float* out,
                          uint B, uint L, uint D, uint K) {
    // TODO (Part 2.2): Set execution configuration parameters
    dim3 blockDims(BLOCKDIM, 8);
    dim3 gridDims( (L + blockDims.x - 1) / blockDims.x, 
                    (D + blockDims.y - 1) / blockDims.y, 
                   B);


    cudaFuncSetCacheConfig(conv1d_kernel, cudaFuncCachePreferL1);
    conv1d_kernel<<<gridDims, blockDims>>>(u, filter, bias, out, B, L, D, K);
    cudaCheckError(cudaPeekAtLastError());
}