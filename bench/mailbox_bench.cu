// mailbox_bench.cu — GPU -> CPU "latent port" round-trip benchmark.
//
// A GPU thread writes a request (opcode + args) straight into mapped, pinned
// host memory over PCIe, rings a doorbell, and spins until a pinned CPU
// executor thread writes the result back. No memcpy, no host sync.
//
// Modes:
//   1. pingpong   — one long-running kernel doing N round trips (pure latency)
//   2. per-launch — one kernel launch per round trip (one "token" per launch)
//   3. graph      — same as 2, captured into a CUDA graph and replayed
//                   (proves the device-side sequence counter works under graphs)
//   4. hostfunc   — baseline: kernel -> cudaLaunchHostFunc -> kernel
//
// Every result is checked against the expected ALU answer on the GPU.

#include <cuda_runtime.h>
#include <pthread.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) {            \
    fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x,              \
            cudaGetErrorString(e_)); std::exit(1); } } while (0)

enum : uint32_t { OP_ADD = 1, OP_MUL = 2, OP_XOR = 3 };
enum : uint32_t { ST_OK = 0, ST_BADOP = 1 };

// Request and response on separate cache lines so the CPU's spin on req_seq
// and the GPU's spin on resp_seq don't bounce the same line.
struct Mailbox {
    alignas(64) uint32_t req_seq;
    uint32_t op;
    uint32_t args[4];
    alignas(64) uint32_t resp_seq;
    uint32_t status;
    uint32_t result[4];
};

__host__ __device__ inline uint32_t alu(uint32_t op, uint32_t a, uint32_t b) {
    switch (op) {
        case OP_ADD: return a + b;
        case OP_MUL: return a * b;
        case OP_XOR: return a ^ b;
        default:     return 0xDEADBEEF;
    }
}

// ---------------------------------------------------------------- device side

__device__ __forceinline__ uint64_t gtime() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// PEEK -> CPU -> POKE. Returns false on timeout (executor fault).
__device__ __forceinline__ bool port_call(Mailbox* mb, uint32_t seq, uint32_t op,
                                          uint32_t a0, uint32_t a1, uint32_t* r0,
                                          uint64_t timeout_ns) {
    volatile Mailbox* v = mb;
    v->op = op;
    v->args[0] = a0;
    v->args[1] = a1;
    __threadfence_system();          // payload visible before doorbell
    v->req_seq = seq;                // doorbell: posted PCIe write into host RAM
    uint64_t t0 = gtime();
    while (v->resp_seq != seq) {     // each read is a PCIe read of host RAM
        if (gtime() - t0 > timeout_ns) return false;
    }
    __threadfence_system();          // don't read result before seeing doorbell
    *r0 = v->result[0];
    return v->status == ST_OK;
}

constexpr uint64_t TIMEOUT_NS = 1000000000ull;  // 1 s

__global__ void k_pingpong(Mailbox* mb, uint32_t* d_seq, int iters,
                           uint32_t* lat_ns, uint32_t* errors) {
    if (threadIdx.x | blockIdx.x) return;
    uint32_t err = 0;
    for (int i = 0; i < iters; i++) {
        uint32_t s = ++(*d_seq);
        uint32_t op = OP_ADD + (i % 3);
        uint32_t a = (uint32_t)i * 2654435761u, b = (uint32_t)i + 7u, r = 0;
        uint64_t t0 = gtime();
        bool ok = port_call(mb, s, op, a, b, &r, TIMEOUT_NS);
        lat_ns[i] = (uint32_t)(gtime() - t0);
        if (!ok) { err += iters - i; break; }
        if (r != alu(op, a, b)) err++;
    }
    *errors = err;
}

// One "token": the custom op you'd drop between layer L and L+1.
__global__ void k_port_step(Mailbox* mb, uint32_t* d_seq, uint32_t* errors) {
    if (threadIdx.x | blockIdx.x) return;
    uint32_t s = ++(*d_seq);         // device-side counter => graph-replay safe
    uint32_t a = s * 40503u, b = s ^ 0x5A5A5A5Au, r = 0;
    bool ok = port_call(mb, s, OP_MUL, a, b, &r, TIMEOUT_NS);
    if (!ok || r != alu(OP_MUL, a, b)) atomicAdd(errors, 1u);
}

__global__ void k_empty() {}

// hostfunc baseline: write request, (host func runs), read result.
__global__ void k_hf_write(Mailbox* mb, uint32_t* d_seq) {
    if (threadIdx.x | blockIdx.x) return;
    uint32_t s = ++(*d_seq);
    volatile Mailbox* v = mb;
    v->op = OP_ADD; v->args[0] = s; v->args[1] = s * 3u;
    __threadfence_system();
}
__global__ void k_hf_read(Mailbox* mb, uint32_t* d_seq, uint32_t* errors) {
    if (threadIdx.x | blockIdx.x) return;
    uint32_t s = *d_seq;
    volatile Mailbox* v = mb;
    if (v->result[0] != s + s * 3u) atomicAdd(errors, 1u);
}

// ------------------------------------------------------------------ host side

struct Executor {
    Mailbox* mb;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> served{0};
    int cpu;
    std::thread th;

    void run() {
        if (cpu >= 0) {
            cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        uint32_t last = __atomic_load_n(&mb->resp_seq, __ATOMIC_ACQUIRE);
        uint64_t n = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t s = __atomic_load_n(&mb->req_seq, __ATOMIC_ACQUIRE);
            if (s == last) { _mm_pause(); continue; }
            uint32_t op = __atomic_load_n(&mb->op, __ATOMIC_RELAXED);
            uint32_t a  = __atomic_load_n(&mb->args[0], __ATOMIC_RELAXED);
            uint32_t b  = __atomic_load_n(&mb->args[1], __ATOMIC_RELAXED);
            bool good = (op >= OP_ADD && op <= OP_XOR);
            mb->result[0] = alu(op, a, b);
            mb->status = good ? ST_OK : ST_BADOP;
            __atomic_store_n(&mb->resp_seq, s, __ATOMIC_RELEASE);
            last = s;
            served.store(++n, std::memory_order_relaxed);
        }
    }
    void start() { th = std::thread([this] { run(); }); }
    void join()  { stop = true; th.join(); }
};

static void hostfunc_exec(void* p) {
    Mailbox* mb = static_cast<Mailbox*>(p);
    mb->result[0] = alu(mb->op, mb->args[0], mb->args[1]);
}

static double pct(std::vector<uint32_t>& v, double p) {
    size_t i = std::min(v.size() - 1, (size_t)(p / 100.0 * (v.size() - 1) + 0.5));
    return v[i] / 1000.0;
}

template <class F>
static float time_ms(cudaStream_t st, F&& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, st));
    f();
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms;
}

int main(int argc, char** argv) {
    int pp_iters  = argc > 1 ? atoi(argv[1]) : 100000;
    int step_iters = argc > 2 ? atoi(argv[2]) : 20000;
    int exec_cpu  = argc > 3 ? atoi(argv[3]) : 2;

    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    int can_map = 0, kto = 0;
    CK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
    CK(cudaDeviceGetAttribute(&kto, cudaDevAttrKernelExecTimeout, 0));
    printf("GPU: %s (sm_%d%d)  canMapHost=%d  kernelWatchdog=%d  executor cpu=%d\n",
           prop.name, prop.major, prop.minor, can_map, kto, exec_cpu);
    if (!can_map) { fprintf(stderr, "device cannot map host memory\n"); return 1; }

    Mailbox *mb, *d_mb, *hf, *d_hf;
    CK(cudaHostAlloc(&mb, sizeof(Mailbox), cudaHostAllocMapped));
    CK(cudaHostAlloc(&hf, sizeof(Mailbox), cudaHostAllocMapped));
    memset(mb, 0, sizeof(Mailbox)); memset(hf, 0, sizeof(Mailbox));
    CK(cudaHostGetDevicePointer(&d_mb, mb, 0));
    CK(cudaHostGetDevicePointer(&d_hf, hf, 0));

    uint32_t *d_seq, *d_err, *d_lat;
    CK(cudaMalloc(&d_seq, 4)); CK(cudaMemset(d_seq, 0, 4));
    CK(cudaMalloc(&d_err, 4));
    CK(cudaMalloc(&d_lat, sizeof(uint32_t) * pp_iters));
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    Executor ex; ex.mb = mb; ex.cpu = exec_cpu; ex.start();
    auto get_err = [&] { uint32_t e; CK(cudaMemcpy(&e, d_err, 4, cudaMemcpyDeviceToHost)); return e; };

    // warm-up
    CK(cudaMemset(d_err, 0, 4));
    k_pingpong<<<1, 1, 0, st>>>(d_mb, d_seq, std::min(1000, pp_iters), d_lat, d_err);
    CK(cudaStreamSynchronize(st)); CK(cudaGetLastError());

    // 1. pingpong -------------------------------------------------------------
    CK(cudaMemset(d_err, 0, 4));
    uint64_t served0 = ex.served;
    auto w0 = std::chrono::steady_clock::now();
    float ms = time_ms(st, [&] { k_pingpong<<<1, 1, 0, st>>>(d_mb, d_seq, pp_iters, d_lat, d_err); });
    auto w1 = std::chrono::steady_clock::now();
    CK(cudaGetLastError());
    std::vector<uint32_t> lat(pp_iters);
    CK(cudaMemcpy(lat.data(), d_lat, 4ull * pp_iters, cudaMemcpyDeviceToHost));
    std::sort(lat.begin(), lat.end());
    double wall_us = std::chrono::duration<double, std::micro>(w1 - w0).count();
    printf("\n[1] pingpong: %d round trips in one kernel, errors=%u, served=%llu\n",
           pp_iters, get_err(), (unsigned long long)(ex.served - served0));
    printf("    mean %.2f us/rt (events)  %.2f us/rt (wall)  => %.0f k calls/s\n",
           ms * 1000.0 / pp_iters, wall_us / pp_iters, pp_iters / ms);
    printf("    globaltimer: p50 %.2f  p90 %.2f  p99 %.2f  p99.9 %.2f  max %.2f us\n",
           pct(lat, 50), pct(lat, 90), pct(lat, 99), pct(lat, 99.9), lat.back() / 1000.0);

    // 2. per-launch -------------------------------------------------------------
    float ms_empty = time_ms(st, [&] { for (int i = 0; i < step_iters; i++) k_empty<<<1, 1, 0, st>>>(); });
    CK(cudaMemset(d_err, 0, 4));
    float ms_step = time_ms(st, [&] { for (int i = 0; i < step_iters; i++) k_port_step<<<1, 1, 0, st>>>(d_mb, d_seq, d_err); });
    CK(cudaGetLastError());
    printf("\n[2] per-launch: %d launches, errors=%u\n", step_iters, get_err());
    printf("    empty kernel %.2f us/launch   port kernel %.2f us/launch   port cost %.2f us\n",
           ms_empty * 1000 / step_iters, ms_step * 1000 / step_iters,
           (ms_step - ms_empty) * 1000 / step_iters);

    // 3. CUDA graph replay ------------------------------------------------------
    const int G = 200, R = std::max(1, step_iters / G);
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < G; i++) k_port_step<<<1, 1, 0, st>>>(d_mb, d_seq, d_err);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, st)); CK(cudaStreamSynchronize(st));   // warm
    CK(cudaMemset(d_err, 0, 4));
    served0 = ex.served;
    float ms_graph = time_ms(st, [&] { for (int r = 0; r < R; r++) CK(cudaGraphLaunch(ge, st)); });
    printf("\n[3] graph replay: %d x %d nodes, errors=%u, served=%llu (expect %d)\n",
           R, G, get_err(), (unsigned long long)(ex.served - served0), R * G);
    printf("    %.2f us/port call inside graph\n", ms_graph * 1000 / (R * G));

    // 4. cudaLaunchHostFunc baseline ------------------------------------------
    const int H = std::min(step_iters, 5000);
    CK(cudaMemset(d_err, 0, 4));
    float ms_hf = time_ms(st, [&] {
        for (int i = 0; i < H; i++) {
            k_hf_write<<<1, 1, 0, st>>>(d_hf, d_seq);
            CK(cudaLaunchHostFunc(st, hostfunc_exec, hf));
            k_hf_read<<<1, 1, 0, st>>>(d_hf, d_seq, d_err);
        }
    });
    printf("\n[4] cudaLaunchHostFunc baseline: %d calls, errors=%u\n", H, get_err());
    printf("    %.2f us/call\n", ms_hf * 1000 / H);

    ex.join();
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    CK(cudaFreeHost(mb)); CK(cudaFreeHost(hf));
    return 0;
}
