#ifndef KERNELS
#define KERNELS

#include <stdio.h>

// Kernel implementations of SGEMM (Single precision GEneral Matrix Multiply)
// Performs the operation C = α*(A@B)+β*C for matrices A, B, C and scalars α, β
// where A is MxK, B is KxN, and C is MxN

// -------------------------------------------------------------------------------------
// Sequential implementations
__host__ __device__ constexpr int ceil_div(int x, int y) {
    return (x + y - 1) / y;
}

void sgemm_sequential(int M, int K, int N, float alpha, const float *A,
                      const float *B, float beta, float *C) {
    // TODO (Part 1.0): Implement!
    // A: M*K(index: r*K+c), B: K*N(index: r*N + c), C: M*N(index: r*N + C)
    for (int m = 0; m < M; ++m){
        for (int n = 0; n < N; ++n){
            for (int k = 0; k < K; ++k){
                C[m*N + n] = alpha * A[m*K + k] * B[k*N + n] + beta * C[m*N + n];
            }
        }
    }
}

// -------------------------------------------------------------------------------------
// Kernel 1 implementation

__global__ void sgemm_naive(int M, int K, int N, float alpha, const float *A,
                            const float *B, float beta, float *C) {
    // TODO (Part 1.1): Implement!
    int index_row = blockIdx.x * blockDim.x + threadIdx.x;
    int index_col = blockIdx.y * blockDim.y + threadIdx.y;

    if (index_row < M && index_col < N){
        for (int k = 0; k < K; ++k){
            C[index_row * N + index_col] = alpha * A[index_row * K + k] * B[k * N + index_col] + 
            beta * C[index_row * N + index_col];
        }
    }
        
}

// -------------------------------------------------------------------------------------
// Kernel 2 implementation

__global__ void sgemm_global_coalescing(int M, int K, int N, float alpha, const float *A,
                                       const float *B, float beta, float *C) {
    // TODO (Part 1.2): Implement!
    int index_row = blockIdx.y; //block per row of C
    int index_col = blockDim.x * blockIdx.x + threadIdx.x; //threads sweep across all columns
    // int index_row = blockIdx.x;
    // int index_col = blockDim.y * blockIdx.y + threadIdx.y;

    if (index_row < M && index_col < N){
        for (int k = 0; k < K; ++k){
            C[index_row * N + index_col] = alpha * A[index_row * K + k] * B[k * N + index_col] + 
            beta * C[index_row * N + index_col];
        }
    }

}

// -------------------------------------------------------------------------------------
// Kernel 3 implementation

template <const int BLOCKDIM>
__global__ void sgemm_shared_mem_cache(int M, int K, int N, float alpha, const float *A,
                                       const float *B, float beta, float *C) {
    __shared__ float blockA[BLOCKDIM * BLOCKDIM];
    __shared__ float blockB[BLOCKDIM * BLOCKDIM];

    // TODO (Part 1.3): Implement!
    int row = blockIdx.y * BLOCKDIM + threadIdx.y;
    int col = blockIdx.x * BLOCKDIM + threadIdx.x;

    float acc = 0.0f;

    // Loop over tiles of input matrices
    for (int tile = 0; tile < K; tile += BLOCKDIM) {
        // Load tiles into shared memory (coalesced for both A and B)
        // if (row < M && tile + threadIdx.x < K){
        blockA[threadIdx.y * BLOCKDIM + threadIdx.x] = (row < M && tile + threadIdx.x < K) ?
        A[row * K + tile + threadIdx.x] : 0.0f;
        // }
        // else{
        //     blockA[threadIdx.y * BLOCKDIM + threadIdx.x] = 0.0f
        // }
       
        // if (tile + threadIdx.y < K && col < N){
        blockB[threadIdx.y * BLOCKDIM + threadIdx.x] = (tile + threadIdx.y < K && col < N) ?
        B[(tile + threadIdx.y) * N + col] : 0.0f;
        // }
        // else{
        //     blockB[threadIdx.y * BLOCKDIM + threadIdx.x] = 0.0f
        // }
        

        __syncthreads();

        // Compute partial dot product
        for (int k = 0; k < BLOCKDIM; ++k) {
            float a_val = blockA[threadIdx.y * BLOCKDIM + k];
            float b_val = blockB[k * BLOCKDIM + threadIdx.x];
            acc += a_val * b_val;
        }

        __syncthreads();
    }

    // Write final result
    if (row < M && col < N){
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

// -------------------------------------------------------------------------------------
// Kernel 4 implementation

template <const int BM, const int BN, const int BK, const int TM>
__global__ void __launch_bounds__((BM * BN) / TM, 1)
sgemm_1D_thread_tiling(int M, int N, int K, float alpha, const float *A, 
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.4): Implement!
    int tid = threadIdx.y * BN + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;

    int glob_row = blockIdx.y * BM;
    int glob_col = blockIdx.x * BN;

    int thread_col = tid % BN; // Thread's assigned column in C (0..BN-1)
    int thread_row_group = tid / BN; // Thread's assigned row group in C (0..BM/TM-1)
    int thread_row_start = thread_row_group * TM; // Thread's starting row in C (within block)

    float acc[TM] = {0.0f};


    // Loop over K in chunks of BK
    for (int tile = 0; tile < K; tile += BK) {
        for (int load = tid; load < BM * BK; load += threads_per_block){
            int loc_row = load / BK;
            int loc_col = load % BK;
            if (glob_row + loc_row < M && tile + loc_col < K){
                blockA[loc_row * BK + loc_col] = A[(glob_row + loc_row) * K + (tile + loc_col)];
            }
            else{
                blockA[loc_row * BK + loc_col] = 0.0f;
            }
        }

        for (int load = tid; load < BK * BN; load += threads_per_block){
            int loc_row = load / BN;
            int loc_col = load % BN;
            if (tile + loc_row < K && glob_col + loc_col < N){
                blockB[loc_row * BN + loc_col] = B[(tile + loc_row) * N + (glob_col + loc_col)];
            }
            else{
                blockB[loc_row * BN + loc_col] = 0.0f;
            }
        }

        __syncthreads();

        // Compute partial dot product
        for (int k = 0; k < BK; ++k) {
            // float a_val = blockA[threadIdx.y * BK + k];
            float b_val = blockB[k * BN + thread_col];
            for (int i = 0; i < TM; ++i){
                acc[i] += blockA[(thread_row_start + i) * BK + k] * b_val;
            }
        }

        __syncthreads();
    }

    // Store results to C
    for (int i = 0; i < TM; ++i) {
        int row = glob_row + thread_row_start + i;
        int col = glob_col + thread_col;
        if (row < M && col < N) {
            C[row * N + col] = alpha * acc[i] + beta * C[row * N + col];
        }
    }

}

// -------------------------------------------------------------------------------------
// Kernel 5 implementation

template <const int BM, const int BN, const int BK, const int TM, const int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN), 1)
sgemm_2D_thread_tiling(int M, int N, int K, float alpha, const float *A,
                      const float *B, float beta, float *C) {
    __shared__ float blockA[BM * BK];
    __shared__ float blockB[BK * BN];

    // TODO (Part 1.5): Implement!
    const int thread_id = threadIdx.x;
    const int threads_per_block = (BM * BN) / (TM * TN);

    // Compute thread's local tile position
    const int tile_col_id = thread_id % (BN / TN);  // TN-wide steps in columns
    const int tile_row_id = thread_id / (BN / TN);  // TM-high steps in rows

    const int global_row = blockIdx.y * BM + tile_row_id * TM;
    const int global_col = blockIdx.x * BN + tile_col_id * TN;

    // Accumulator
    float acc[TM][TN] = {0};

    for (int tile_k = 0; tile_k < K; tile_k += BK) {
        // Load A: BM x BK
        for (int idx = thread_id; idx < BM * BK; idx += threads_per_block) {
            int a_row = blockIdx.y * BM + (idx / BK);
            int a_col = tile_k + (idx % BK);
            // blockA[idx] = A[a_row * K + a_col];
            blockA[idx] = (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;
        }

        // Load B: BK x BN
        for (int idx = thread_id; idx < BK * BN; idx += threads_per_block) {
            int b_row = tile_k + (idx / BN);
            int b_col = blockIdx.x * BN + (idx % BN);
            blockB[idx] = (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;
        }

        __syncthreads();

        // Compute tile of C
        for (int k_inner = 0; k_inner < BK; ++k_inner) {
            for (int tm = 0; tm < TM; ++tm) {
                float a_val = blockA[(tile_row_id * TM + tm) * BK + k_inner];
                for (int tn = 0; tn < TN; ++tn) {
                    float b_val = blockB[k_inner * BN + tile_col_id * TN + tn];
                    acc[tm][tn] += a_val * b_val;
                }
            }
        }

        __syncthreads();
    }

    // Store result
    for (int tm = 0; tm < TM; ++tm) {
        for (int tn = 0; tn < TN; ++tn) {
            int row = global_row + tm;
            int col = global_col + tn;
            if (row < M && col < N){
                C[row * N + col] = alpha * acc[tm][tn] + beta * C[row * N + col];
            }
        }
    }
}

// -------------------------------------------------------------------------------------
// Kernel launcher

inline void launch_kernel(long kernel_num, int M, int K, int N, float alpha, 
                          const float *d_A, const float *d_B, float beta, float *d_C) {
    if(kernel_num == 1) {
        // TODO (Part 1.1): Set execution configuration parameters
        dim3 thr_per_blk(32, 32);
        dim3 blk_in_grid((M + thr_per_blk.x - 1) / thr_per_blk.x, 
                        (N + thr_per_blk.y - 1) / thr_per_blk.y);
        
        sgemm_naive<<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 2) {
        // TODO (Part 1.2): Set execution configuration parameters
        dim3 thr_per_blk(32);
        dim3 blk_in_grid((N + thr_per_blk.x - 1) / thr_per_blk.x, M); //one row of C per block
        // dim3 thr_per_blk(1, 32);
        // dim3 blk_in_grid(M, (N + thr_per_blk.x - 1) / thr_per_blk.x);

        sgemm_global_coalescing<<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 3) {
        const uint BLOCKDIM = 32;

        // TODO (Part 1.3): Set execution configuration parameters
        dim3 thr_per_blk(BLOCKDIM, BLOCKDIM);
        dim3 blk_in_grid(ceil_div(N, BLOCKDIM),  // <— ceil‑div!
        ceil_div(M, BLOCKDIM));

        sgemm_shared_mem_cache<BLOCKDIM><<<blk_in_grid, thr_per_blk>>>(M, K, N, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 4) {
        const uint BM = 64;
        const uint BN = 64;
        const uint BK = 8;
        const uint TM = 8;

        // TODO (Part 1.4): Set execution configuration parameters
        dim3 blk_in_grid(ceil_div(N, BN),  // <— ceil‑div!
        ceil_div(M, BM));
        dim3 thr_per_blk(BN, BM / TM);

        sgemm_1D_thread_tiling<BM, BN, BK, TM><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else if(kernel_num == 5) {
        const uint BM = 128;
        const uint BN = 128;
        const uint BK = 8;
        const uint TM = 8;
        const uint TN = 8;

        // TODO (Part 1.5): Set execution configuration parameters
        dim3 blk_in_grid(ceil_div(N, BN),  // <— ceil‑div!
        ceil_div(M, BM));
        dim3 thr_per_blk((BM * BN) / (TM * TN));

        sgemm_2D_thread_tiling<BM, BN, BK, TM, TN><<<blk_in_grid, thr_per_blk>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    } else {
        fprintf(stderr, "Error: %lu is not a valid kernel number.\n", kernel_num);
        exit(1);
    }
}

#endif // KERNELS