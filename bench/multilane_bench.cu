// multilane_bench.cu — parallel GPU->CPU port scaling.
// lanes = concurrent GPU callers (one block each), threads = CPU executors.
// work_ns = extra CPU time per call, emulating heavier executors (ELF calls).
#include "../port/latent_port.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

using namespace lp;

__global__ void k_lanes(Mailbox* mbs, uint32_t* seq, int iters, uint32_t* errors) {
    if (threadIdx.x) return;
    int lane = blockIdx.x;
    uint32_t err = 0;
    for (int i = 0; i < iters; i++) {
        uint32_t op = 1 + (uint32_t)(i + lane) % OP_MAX;
        uint32_t a = (uint32_t)(i * 2654435761u) ^ lane, b = (uint32_t)i * 7u + lane + 1u, r, want;
        uint32_t st = port_call(&mbs[lane], &seq[lane], op, a, b, &r, 1000000000ull);
        alu(op, a, b, &want);
        if (st == ST_TIMEOUT) { err += iters - i; break; }
        if (st != ST_OK || r != want) err++;
    }
    atomicAdd(errors, err);
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 2000;
    lp_check(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleBlockingSync), "flags");
    // physical cores 1-5 first, then their hyperthread siblings; core 0/6 left to the launcher
    std::vector<int> cpus = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11};
    uint32_t* d_err; lp_check(cudaMalloc(&d_err, 4), "malloc");
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    const int lane_set[] = {1, 2, 4, 8, 16, 32, 64};
    const int thr_set[]  = {1, 2, 4, 5, 10};
    const uint32_t work_set[] = {0, 2000};

    for (uint32_t work : work_set) {
        printf("\n=== executor work per call: %u ns ===\n", work);
        printf("throughput in k calls/s (mean per-call latency in us)\n");
        printf("lanes |");
        for (int t : thr_set) printf("      %2d thr     |", t);
        printf("\n------+");
        for (size_t i = 0; i < sizeof(thr_set) / sizeof(int); i++) printf("-----------------+");
        printf("\n");
        for (int lanes : lane_set) {
            printf(" %4d |", lanes);
            for (int t : thr_set) {
                if (t > lanes) { printf("        -        |"); continue; }
                ExecutorPool pool(lanes, t, cpus, work);
                int it = std::max(200, iters / (work ? 4 : 1));
                // warm-up
                cudaMemset(d_err, 0, 4);
                k_lanes<<<lanes, 32>>>(pool.device_mailboxes(), pool.device_seq(), 50, d_err);
                lp_check(cudaDeviceSynchronize(), "warm");
                cudaMemset(d_err, 0, 4);
                uint64_t s0 = pool.served();
                cudaEventRecord(e0);
                k_lanes<<<lanes, 32>>>(pool.device_mailboxes(), pool.device_seq(), it, d_err);
                cudaEventRecord(e1);
                lp_check(cudaEventSynchronize(e1), "run");
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                uint32_t err; cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost);
                uint64_t calls = (uint64_t)lanes * it;
                if (err || pool.served() - s0 != calls)
                    printf(" ERR %u/%llu   |", err, (unsigned long long)(pool.served() - s0));
                else
                    printf(" %6.0f (%6.2f) |", calls / ms, ms * 1000.0 / it);
            }
            printf("\n");
        }
    }
    return 0;
}
