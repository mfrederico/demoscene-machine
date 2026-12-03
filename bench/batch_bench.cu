// batch_bench.cu — batched GPU->CPU port with 128-bit packets.
//
// N GPU threads each write one 16-byte request {seq, op, a, b} into a ring in
// mapped host memory with a single vector store. One doorbell per batch. The CPU
// executor(s) process the batch, write 16-byte responses {seq, status, result, 0},
// then ring one "done" flag. All N GPU threads then read their response.
// => one PCIe round trip per batch instead of per request.
#include "../port/latent_port.cuh"
#include <algorithm>
#include <barrier>
#include <cstdio>
#include <cstdlib>

using namespace lp;

constexpr int MAXN = 1024;


struct Shared {
    alignas(64) uint32_t bell_seq;   // GPU -> CPU: batch number
    uint32_t bell_n;                 //            requests in batch
    alignas(64) uint32_t done_seq;   // CPU -> GPU
    alignas(64) Pkt req[MAXN];
    alignas(64) Rsp rsp[MAXN];
};

__device__ __forceinline__ void st128(void* p, uint4 v) {
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld128(const void* p) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__global__ void k_batch(Shared* sh, uint32_t* d_seq, int iters, uint32_t* errors, uint32_t* lat_ns) {
    __shared__ uint32_t s;
    const int n = blockDim.x, t = threadIdx.x;
    uint32_t err = 0;
    for (int i = 0; i < iters; i++) {
        if (t == 0) s = ++(*d_seq);
        __syncthreads();
        uint32_t op = 1 + (uint32_t)(i * 7 + t) % OP_MAX;
        uint32_t a = (uint32_t)(i * 2654435761u) ^ (t * 40503u), b = (uint32_t)(i + t) % 97u + 1u;
        uint64_t t0 = gtime();
        st128(&sh->req[t], make_uint4(s, op, a, b));       // one 16-byte packet
        __threadfence_system();
        __syncthreads();
        if (t == 0) {
            volatile Shared* v = sh;
            v->bell_n = n;
            __threadfence_system();
            v->bell_seq = s;                                 // one doorbell per batch
            while (v->done_seq != s) {}
            __threadfence_system();
        }
        __syncthreads();
        uint4 r = ld128(&sh->rsp[t]);                        // coalesced 16 B * N read
        if (t == 0 && lat_ns) lat_ns[i] = (uint32_t)(gtime() - t0);
        uint32_t want; alu(op, a, b, &want);
        if (r.x != s || r.y != ST_OK || r.z != want) err++;
        __syncthreads();
    }
    if (err) atomicAdd(errors, err);
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 2000;
    uint32_t work = argc > 2 ? atoi(argv[2]) : 0;
    lp_check(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync), "flags");
    Shared *sh, *d_sh;
    lp_check(cudaHostAlloc(&sh, sizeof(Shared), cudaHostAllocMapped), "alloc");
    memset(sh, 0, sizeof(Shared));
    lp_check(cudaHostGetDevicePointer(&d_sh, sh, 0), "devptr");
    uint32_t *d_seq, *d_err, *d_lat;
    cudaMalloc(&d_seq, 4); cudaMemset(d_seq, 0, 4);
    cudaMalloc(&d_err, 4);
    cudaMalloc(&d_lat, 4 * iters);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    printf("128-bit packets, one doorbell per batch; executor work %u ns/request\n", work);
    printf("batch | thr | batch RT p50 us | per-request us | M req/s | torn/err\n");
    const int cpus[] = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11};
    for (int K : {1, 4, 10}) {
        if (!work && K > 1) break;               // trivial work: 1 thread is enough
        std::atomic<bool> stop{false};
        std::atomic<uint32_t> torn{0};
        std::barrier sync(K);
        std::vector<std::thread> th;
        const uint32_t start_seq = __atomic_load_n(&sh->bell_seq, __ATOMIC_ACQUIRE);  // same epoch for all threads
        for (int k = 0; k < K; k++) {
            th.emplace_back([&, k] {
                cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpus[k], &set);
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
                uint32_t last = start_seq;
                while (true) {
                    uint32_t s;
                    while ((s = __atomic_load_n(&sh->bell_seq, __ATOMIC_ACQUIRE)) == last) {
                        if (stop.load(std::memory_order_relaxed)) return;
                        _mm_pause();
                    }
                    uint32_t n = __atomic_load_n(&sh->bell_n, __ATOMIC_RELAXED);
                    for (uint32_t j = k; j < n; j += K) {          // thread k takes every K-th
                        Pkt p = sh->req[j];   // ordered by acquire on bell_seq
                        if (p.seq != s) torn++;                       // stale/torn packet check
                        uint32_t r; bool ok = alu(p.op, p.a, p.b, &r);
                        burn_ns(work);
                        Rsp out{p.seq, ok ? ST_OK : ST_BADOP, r, 0};
                        sh->rsp[j] = out;     // published by release on done_seq
                    }
                    sync.arrive_and_wait();
                    if (k == 0) __atomic_store_n(&sh->done_seq, s, __ATOMIC_RELEASE);
                    last = s;
                }
            });
        }
        for (int n : {1, 8, 32, 64, 128, 256, 512, 1024}) {
            int it = work ? std::max(50, (int)(iters * 4000.0 / (n * (work + 100.0) / K + 8000))) : iters;
            cudaMemset(d_err, 0, 4);
            k_batch<<<1, n>>>(d_sh, d_seq, 20, d_err, nullptr);
            lp_check(cudaDeviceSynchronize(), "warm");
            cudaMemset(d_err, 0, 4);
            torn = 0;
            cudaEventRecord(e0);
            k_batch<<<1, n>>>(d_sh, d_seq, it, d_err, d_lat);
            cudaEventRecord(e1);
            lp_check(cudaEventSynchronize(e1), "run");
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            uint32_t err; cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost);
            std::vector<uint32_t> lat(it);
            cudaMemcpy(lat.data(), d_lat, 4 * it, cudaMemcpyDeviceToHost);
            std::sort(lat.begin(), lat.end());
            double per_batch_us = ms * 1000.0 / it;
            printf(" %4d | %3d | %8.2f        | %8.3f       | %7.2f | %u/%u\n", n, K,
                   lat[it / 2] / 1000.0, per_batch_us / n, (double)n * it / ms / 1000.0,
                   torn.load(), err);
        }
        stop = true;
        for (auto& x : th) x.join();
    }
    return 0;
}
