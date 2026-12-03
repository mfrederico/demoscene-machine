// latent_port_ext.cu — PyTorch op: peek a slice of the residual stream, run the
// decoded instruction on the CPU executor pool, poke the result back in place.
//
// Per token row r of h[rows, D]:
//   IN  slice h[r, in_off : in_off+69]
//       [0]       enable  (fires only if value > enable_thresh)
//       [1..4]    opcode  (4 bits, sign = bit, LSB first)
//       [5..36]   a       (32 bits)
//       [37..68]  b       (32 bits)
//   OUT slice h[r, out_off : out_off+33]  (written only when the port fired)
//       [0]       ok      (+scale ok, -scale fault)
//       [1..32]   result  (32 bits, +scale = 1, -scale = 0)
//
// Grid = min(rows, lanes) blocks; block b uses mailbox lane b, so up to `lanes`
// tokens hit the CPU executors concurrently.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include "latent_port.cuh"

using namespace lp;

constexpr int IN_W = 69, OUT_W = 33;

template <typename T>
__global__ void k_latent_port(T* __restrict__ h, int64_t rows, int64_t D,
                              int in_off, int out_off, float enable_thresh, float scale,
                              Mailbox* mbs, uint32_t* seq, uint64_t timeout_ns,
                              unsigned long long* stats /* [fired, ok, fault, timeout] */) {
    __shared__ float vin[IN_W];
    __shared__ uint32_t res, st;
    __shared__ bool fire;
    const int lane = blockIdx.x;
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        T* row = h + r * D;
        if (threadIdx.x < IN_W) vin[threadIdx.x] = (float)row[in_off + threadIdx.x];
        __syncthreads();
        if (threadIdx.x == 0) {
            fire = vin[0] > enable_thresh;
            if (fire) {
                uint32_t op = 0, a = 0, b = 0;
                for (int i = 0; i < 4; i++)  op |= (uint32_t)(vin[1 + i] > 0.f) << i;
                for (int i = 0; i < 32; i++) a  |= (uint32_t)(vin[5 + i] > 0.f) << i;
                for (int i = 0; i < 32; i++) b  |= (uint32_t)(vin[37 + i] > 0.f) << i;
                uint32_t rr;
                st = port_call(&mbs[lane], &seq[lane], op, a, b, &rr, timeout_ns);
                res = rr;
                atomicAdd(&stats[0], 1ull);
                atomicAdd(&stats[st == ST_OK ? 1 : (st == ST_TIMEOUT ? 3 : 2)], 1ull);
            }
        }
        __syncthreads();
        if (fire && threadIdx.x < OUT_W) {
            float v;
            if (threadIdx.x == 0) v = (st == ST_OK) ? scale : -scale;
            else v = ((res >> (threadIdx.x - 1)) & 1u) ? scale : -scale;
            row[out_off + threadIdx.x] = (T)v;
        }
        __syncthreads();
    }
}

// ===================================================================== batched
// gather -> doorbell -> scatter, as three kernels on one stream (kernel
// boundaries give the grid-wide barrier). State lives in device memory so the
// sequence is CUDA-graph safe. st = [count, seq, timeout_seq, unused].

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

template <typename T>
__global__ void k_gather(T* __restrict__ h, int64_t rows, int64_t D, int in_off, int out_off,
                         float enable_thresh, float scale, Pkt* ring, int cap,
                         uint32_t* st, int32_t* d_row, unsigned long long* stats) {
    __shared__ float vin[IN_W];
    __shared__ bool fire, overflow;
    const uint32_t next_seq = st[1] + 1;
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        T* row = h + r * D;
        if (threadIdx.x < IN_W) vin[threadIdx.x] = (float)row[in_off + threadIdx.x];
        __syncthreads();
        if (threadIdx.x == 0) {
            fire = vin[0] > enable_thresh;
            overflow = false;
            if (fire) {
                uint32_t op = 0, a = 0, b = 0;
                for (int i = 0; i < 4; i++)  op |= (uint32_t)(vin[1 + i] > 0.f) << i;
                for (int i = 0; i < 32; i++) a  |= (uint32_t)(vin[5 + i] > 0.f) << i;
                for (int i = 0; i < 32; i++) b  |= (uint32_t)(vin[37 + i] > 0.f) << i;
                uint32_t slot = atomicAdd(&st[0], 1u);
                atomicAdd(&stats[0], 1ull);
                if (slot < (uint32_t)cap) {
                    // one 16-byte packet; op carries the token row so the CPU can keep order
                    st128(&ring[slot], make_uint4(next_seq, op | ((uint32_t)r << 8), a, b));
                    d_row[slot] = (int32_t)r;
                } else {
                    overflow = true;
                    atomicAdd(&stats[2], 1ull);
                }
            }
        }
        __syncthreads();
        if (overflow && threadIdx.x < OUT_W) row[out_off + threadIdx.x] = (T)(-scale);
        __syncthreads();
    }
}

__global__ void k_doorbell(BatchBell* bell, uint32_t* st, int cap, uint64_t timeout_ns) {
    uint32_t n = min(st[0], (uint32_t)cap);
    if (n == 0) return;                          // nothing fired: no PCIe traffic at all
    uint32_t s = st[1] + 1;
    st[1] = s;
    volatile BatchBell* v = bell;
    __threadfence_system();                      // all packets visible before the bell
    v->bell_n = n;
    __threadfence_system();
    v->bell_seq = s;
    uint64_t t0 = gtime();
    while (v->done_seq != s) {
        if (gtime() - t0 > timeout_ns) { st[2] = s; break; }
    }
    __threadfence_system();
}

template <typename T>
__global__ void k_scatter(T* __restrict__ h, int64_t D, int out_off, float scale,
                          const Rsp* rsp, const uint32_t* st, int cap, const int32_t* d_row,
                          unsigned long long* stats) {
    __shared__ uint4 r;
    __shared__ bool ok;
    const uint32_t n = min(st[0], (uint32_t)cap), s = st[1];
    const bool timed_out = st[2] == s;
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        if (threadIdx.x == 0) {
            r = ld128(&rsp[i]);
            ok = !timed_out && r.x == s && r.y == ST_OK;
            atomicAdd(&stats[ok ? 1 : (timed_out ? 3 : 2)], 1ull);
        }
        __syncthreads();
        T* row = h + (int64_t)d_row[i] * D;
        if (threadIdx.x < OUT_W) {
            float v;
            if (threadIdx.x == 0) v = ok ? scale : -scale;
            else v = (ok && ((r.z >> (threadIdx.x - 1)) & 1u)) ? scale : -scale;
            row[out_off + threadIdx.x] = (T)v;
        }
        __syncthreads();
    }
}

// ===================================================================== state

struct Port {
    bool batched = false;
    std::unique_ptr<ExecutorPool> pool;     // lanes mode
    std::unique_ptr<BatchPool> bpool;       // batched mode
    torch::Tensor stats;                    // int64[4]: fired, ok, fault, timeout
    torch::Tensor st;                       // int32[4]: count, seq, timeout_seq, -
    torch::Tensor rowmap;                   // int32[cap]
};

static std::unique_ptr<Port> g_port;

static void common_init() {
    auto i64 = torch::dtype(torch::kInt64).device(torch::kCUDA);
    g_port->stats = torch::zeros({4}, i64);
}

void start(int64_t lanes, int64_t threads, std::vector<int64_t> cpus, int64_t work_ns) {
    if (g_port) throw std::runtime_error("port already started; call stop() first");
    std::vector<int> c(cpus.begin(), cpus.end());
    g_port = std::make_unique<Port>();
    g_port->pool = std::make_unique<ExecutorPool>((int)lanes, (int)threads, c, (uint32_t)work_ns);
    common_init();
}

void start_batched(int64_t capacity, int64_t threads, std::vector<int64_t> cpus, int64_t work_ns) {
    if (g_port) throw std::runtime_error("port already started; call stop() first");
    std::vector<int> c(cpus.begin(), cpus.end());
    g_port = std::make_unique<Port>();
    g_port->batched = true;
    g_port->bpool = std::make_unique<BatchPool>((int)capacity, (int)threads, c, (uint32_t)work_ns);
    common_init();
    auto i32 = torch::dtype(torch::kInt32).device(torch::kCUDA);
    g_port->st = torch::zeros({4}, i32);
    g_port->rowmap = torch::zeros({capacity}, i32);
}

void stop() { g_port.reset(); }

// In-place. h: CUDA tensor [..., D], contiguous.
void forward(torch::Tensor h, int64_t in_off, int64_t out_off, double enable_thresh,
             double scale, int64_t timeout_us) {
    if (!g_port) throw std::runtime_error("port not started");
    TORCH_CHECK(h.is_cuda() && h.is_contiguous(), "h must be a contiguous CUDA tensor");
    const int64_t D = h.size(-1), rows = h.numel() / D;
    TORCH_CHECK(in_off >= 0 && in_off + IN_W <= D && out_off >= 0 && out_off + OUT_W <= D,
                "port slices out of range");
    TORCH_CHECK(out_off >= in_off + IN_W || out_off + OUT_W <= in_off, "in/out slices overlap");
    if (rows == 0) return;
    c10::cuda::CUDAGuard guard(h.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* stats = reinterpret_cast<unsigned long long*>(g_port->stats.data_ptr<int64_t>());
    const uint64_t tmo = (uint64_t)timeout_us * 1000ull;

    if (!g_port->batched) {
        int grid = (int)std::min<int64_t>(rows, g_port->pool->lanes());
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, h.scalar_type(), "latent_port", [&] {
            k_latent_port<scalar_t><<<grid, 96, 0, stream>>>(
                h.data_ptr<scalar_t>(), rows, D, (int)in_off, (int)out_off, (float)enable_thresh,
                (float)scale, g_port->pool->device_mailboxes(), g_port->pool->device_seq(), tmo, stats);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    auto* bp = g_port->bpool.get();
    auto* st = reinterpret_cast<uint32_t*>(g_port->st.data_ptr<int32_t>());
    auto* rowmap = g_port->rowmap.data_ptr<int32_t>();
    const int cap = bp->capacity();
    C10_CUDA_CHECK(cudaMemsetAsync(st, 0, sizeof(uint32_t), stream));     // count = 0
    int g_grid = (int)std::min<int64_t>(rows, 1024);
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, h.scalar_type(), "latent_port_b", [&] {
        k_gather<scalar_t><<<g_grid, 96, 0, stream>>>(
            h.data_ptr<scalar_t>(), rows, D, (int)in_off, (int)out_off, (float)enable_thresh,
            (float)scale, bp->d_req(), cap, st, rowmap, stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        k_doorbell<<<1, 1, 0, stream>>>(bp->d_bell(), st, cap, tmo);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        k_scatter<scalar_t><<<256, 64, 0, stream>>>(
            h.data_ptr<scalar_t>(), D, (int)out_off, (float)scale, bp->d_rsp(), st, cap, rowmap, stats);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}

torch::Tensor stats() {
    if (!g_port) throw std::runtime_error("port not started");
    return g_port->stats;
}

std::vector<int64_t> served_per_thread() {
    if (!g_port) throw std::runtime_error("port not started");
    auto v = g_port->batched ? g_port->bpool->served_per_thread() : g_port->pool->served_per_thread();
    return std::vector<int64_t>(v.begin(), v.end());
}

int64_t batches() {
    if (!g_port || !g_port->batched) return 0;
    return (int64_t)g_port->bpool->batches();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("start", &start, "start lane executor pool", py::arg("lanes"), py::arg("threads"),
          py::arg("cpus"), py::arg("work_ns") = 0);
    m.def("start_batched", &start_batched, "start batched executor pool", py::arg("capacity"),
          py::arg("threads"), py::arg("cpus"), py::arg("work_ns") = 0);
    m.def("stop", &stop);
    m.def("forward", &forward, "peek/execute/poke in place");
    m.def("stats", &stats);
    m.def("served_per_thread", &served_per_thread);
    m.def("batches", &batches);
    m.attr("IN_W") = IN_W;
    m.attr("OUT_W") = OUT_W;
}
