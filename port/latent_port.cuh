// latent_port.cuh — shared GPU<->CPU mailbox port.
//
// N "lanes": each lane is one mailbox in pinned, mapped host memory. A GPU
// thread (one per lane) writes a request and rings the lane's doorbell; an
// ExecutorPool of K pinned CPU threads serves the lanes (lane i -> thread i % K)
// and writes the result back. Lanes run fully in parallel on both sides.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#ifndef __CUDACC_RTC__
#include <pthread.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace lp {

enum : uint32_t { OP_NOP = 0, OP_ADD = 1, OP_SUB = 2, OP_MUL = 3, OP_XOR = 4,
                  OP_AND = 5, OP_OR = 6, OP_SHL = 7, OP_SHR = 8, OP_LT = 9,
                  OP_DIVU = 10, OP_REMU = 11, OP_MAX = 11 };
enum : uint32_t { ST_OK = 0, ST_BADOP = 1, ST_TIMEOUT = 2 };

// Request and response on separate 64-byte lines; whole mailbox is 128 B so
// neighbouring lanes never share a cache line.
struct alignas(128) Mailbox {
    alignas(64) uint32_t req_seq;
    uint32_t op;
    uint32_t args[2];
    alignas(64) uint32_t resp_seq;
    uint32_t status;
    uint32_t result;
};

__host__ __device__ inline bool alu(uint32_t op, uint32_t a, uint32_t b, uint32_t* r) {
    switch (op) {
        case OP_ADD:  *r = a + b; return true;
        case OP_SUB:  *r = a - b; return true;
        case OP_MUL:  *r = a * b; return true;
        case OP_XOR:  *r = a ^ b; return true;
        case OP_AND:  *r = a & b; return true;
        case OP_OR:   *r = a | b; return true;
        case OP_SHL:  *r = a << (b & 31); return true;
        case OP_SHR:  *r = a >> (b & 31); return true;
        case OP_LT:   *r = a < b; return true;
        case OP_DIVU: *r = b ? a / b : 0xFFFFFFFFu; return true;
        case OP_REMU: *r = b ? a % b : a; return true;
        default:      *r = 0; return false;
    }
}

// ------------------------------------------------------------------ device

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t gtime() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Single-thread call on one lane. Returns status (ST_OK / ST_BADOP / ST_TIMEOUT).
__device__ __forceinline__ uint32_t port_call(Mailbox* mb, uint32_t* lane_seq,
                                              uint32_t op, uint32_t a, uint32_t b,
                                              uint32_t* result, uint64_t timeout_ns) {
    volatile Mailbox* v = mb;
    uint32_t s = ++(*lane_seq);       // per-lane counter in device memory
    v->op = op;
    v->args[0] = a;
    v->args[1] = b;
    __threadfence_system();
    v->req_seq = s;                   // doorbell
    uint64_t t0 = gtime();
    while (v->resp_seq != s) {
        if (gtime() - t0 > timeout_ns) { *result = 0; return ST_TIMEOUT; }
    }
    __threadfence_system();
    *result = v->result;
    return v->status;
}
#endif

// -------------------------------------------------------------------- host

#ifndef __CUDACC_RTC__
inline void lp_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// ------------------------------------------------------------ chipset bridge
// Opcodes 12-14 talk to the demo chipset host through /dev/shm/bincode_chip
// (layout in chipset/chiplib.py). Writes are queued and latched by the host at
// the next frame; reads return the host's published status.
//   12 CHIP_WRITE reg=a val=b          -> current frame
//   13 CHIP_READ  reg=a                -> status value
//   14 CHIP_STR   up to 8 ASCII chars  -> one SCR_CHAR write per char; returns chars sent
//                 little-endian: b = chars 0..3, a = chars 4..7, NUL = unused
// In batched mode the GPU tags each packet's op with its token row (op | row << 8) so
// chip ops can be replayed in token order (see BatchPool::run).
enum : uint32_t { OP_CHIP_WRITE = 12, OP_CHIP_READ = 13, OP_CHIP_STR = 14 };
enum : uint32_t { REG_SCR_CHAR = 0x10 };
inline bool is_chip_op(uint32_t op) { return op >= OP_CHIP_WRITE && op <= OP_CHIP_STR; }

class ChipBridge {
public:
    static ChipBridge& get() { static ChipBridge b; return b; }

    bool write(uint32_t reg, uint32_t val, uint32_t* r) {
        if (!ensure()) return false;
        push(reg, val);
        *r = __atomic_load_n(&u_[16], __ATOMIC_ACQUIRE);                    // current frame
        return true;
    }
    bool read(uint32_t reg, uint32_t* r) {
        if (!ensure()) return false;
        static const int idx[] = {0, 1, 2, 3, 5, 6, 0, 10};        // frame,row,beat,fx,msg_len,faults,-,fault_info
        if (reg < 0x80 || reg > 0x87 || reg == 0x86) { *r = 0; return true; }
        *r = __atomic_load_n(&u_[16 + idx[reg - 0x80]], __ATOMIC_ACQUIRE);
        return true;
    }
    bool str(uint32_t a, uint32_t b, uint32_t* r) {
        if (!ensure()) return false;
        uint32_t sent = 0, dummy;
        for (int k = 0; k < 8; k++) {
            uint32_t c = ((k < 4 ? b : a) >> (8 * (k & 3))) & 0xFF;
            if (!c) continue;
            push(REG_SCR_CHAR, c);
            sent++;
        }
        (void)dummy;
        *r = sent;
        return true;
    }

private:
    void push(uint32_t reg, uint32_t val) {
        uint32_t slot = __atomic_fetch_add(&u_[2], 1u, __ATOMIC_ACQ_REL);   // multi-producer
        uint32_t* e = ent_ + (size_t)(slot % cap_) * 4;
        e[1] = reg; e[2] = val;
        __atomic_store_n(&e[0], slot + 1, __ATOMIC_RELEASE);               // publish
    }
    static constexpr uint32_t MAGIC = 0xB1C0DE01u, MAGIC_GUEST = 0xB1C0DE02u;
    bool guest_ = false;
    std::atomic<uint32_t> last_hb_{0};
    std::atomic<int64_t> last_change_ms_{0};
    uint32_t* u_ = nullptr;
    uint32_t* ent_ = nullptr;
    uint32_t cap_ = 0;
    std::atomic<int64_t> next_try_ms_{0};
    std::atomic<bool> mapping_{false};

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // Liveness. MAGIC (..01, Python/Unicorn host): word 20 is the host's steady-clock ms.
    // MAGIC_GUEST (..02, firmware inside QEMU): word 20 is a frame counter the guest bumps;
    // alive while it keeps changing (the guest cannot see host time).
    bool alive() {
        uint32_t hb = __atomic_load_n(&u_[20], __ATOMIC_ACQUIRE);
        if (!guest_) return (uint32_t)((uint32_t)now_ms() - hb) < 1000u;
        int64_t now = now_ms();
        if (hb != last_hb_.exchange(hb)) { last_change_ms_ = now; return true; }
        return now - last_change_ms_.load() < 1000;
    }
    bool ensure() {
        if (u_) return alive();
        int64_t now = now_ms();
        if (now < next_try_ms_.load() || mapping_.exchange(true)) return false;
        next_try_ms_ = now + 1000;                                          // retry at most 1/s
        // BINCODE_CHIP_SHM / BINCODE_CHIP_OFF: where the ring lives. Default: the Python host's
        // ring file. For QEMU: the guest-RAM backing file and the ring's offset inside it, so
        // packets are written straight into the RISC-V machine's physical memory.
        const char* path = std::getenv("BINCODE_CHIP_SHM");
        const char* offs = std::getenv("BINCODE_CHIP_OFF");
        uint64_t off = offs ? std::strtoull(offs, nullptr, 0) : 0;
        int fd = ::open(path ? path : "/dev/shm/bincode_chip", O_RDWR);
        if (fd >= 0) {
            struct stat sb;
            if (fstat(fd, &sb) == 0 && (uint64_t)sb.st_size >= off + 4 * 32) {
                void* p = mmap(nullptr, sb.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if (p != MAP_FAILED) {
                    auto* u = reinterpret_cast<uint32_t*>(static_cast<char*>(p) + off);
                    if ((u[0] == MAGIC || u[0] == MAGIC_GUEST) &&
                        off + (uint64_t)4 * (32 + 4ull * u[1]) <= (uint64_t)sb.st_size) {
                        guest_ = u[0] == MAGIC_GUEST;
                        last_change_ms_ = now;
                        cap_ = u[1]; ent_ = u + 32; u_ = u;
                    } else {
                        munmap(p, sb.st_size);
                    }
                }
            }
            ::close(fd);
        }
        mapping_ = false;
        return u_ && alive();
    }
};

// Host-side executor: chipset ops, then the ALU.
inline bool exec_op(uint32_t op, uint32_t a, uint32_t b, uint32_t* r) {
    op &= 0xFF;                                         // upper bits may carry the token row
    if (op == OP_CHIP_WRITE) return ChipBridge::get().write(a, b, r);
    if (op == OP_CHIP_READ)  return ChipBridge::get().read(a, r);
    if (op == OP_CHIP_STR)   return ChipBridge::get().str(a, b, r);
    return alu(op, a, b, r);
}

// Optional extra per-call CPU work, to emulate heavier executors (ELF calls).
inline void burn_ns(uint32_t ns) {
    if (!ns) return;
    auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(ns);
    while (std::chrono::steady_clock::now() < end) _mm_pause();
}

class ExecutorPool {
public:
    ExecutorPool(int lanes, int threads, std::vector<int> cpus = {}, uint32_t work_ns = 0)
        : lanes_(lanes), work_ns_(work_ns) {
        if (lanes < 1 || threads < 1) throw std::runtime_error("lanes/threads must be >= 1");
        lp_check(cudaHostAlloc(&mb_, sizeof(Mailbox) * lanes, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset((void*)mb_, 0, sizeof(Mailbox) * lanes);
        lp_check(cudaHostGetDevicePointer(&d_mb_, mb_, 0), "cudaHostGetDevicePointer");
        lp_check(cudaMalloc(&d_seq_, sizeof(uint32_t) * lanes), "cudaMalloc seq");
        lp_check(cudaMemset(d_seq_, 0, sizeof(uint32_t) * lanes), "cudaMemset seq");
        served_ = std::make_unique<std::atomic<uint64_t>[]>(threads);
        for (int t = 0; t < threads; t++) {
            served_[t] = 0;
            int cpu = cpus.empty() ? -1 : cpus[t % cpus.size()];
            th_.emplace_back([this, t, threads, cpu] { run(t, threads, cpu); });
        }
    }
    ~ExecutorPool() {
        stop_ = true;
        for (auto& t : th_) t.join();
        cudaFree(d_seq_);
        cudaFreeHost(mb_);
    }
    Mailbox* device_mailboxes() const { return d_mb_; }
    uint32_t* device_seq() const { return d_seq_; }
    int lanes() const { return lanes_; }
    int threads() const { return (int)th_.size(); }
    uint64_t served() const {
        uint64_t s = 0;
        for (size_t i = 0; i < th_.size(); i++) s += served_[i].load(std::memory_order_relaxed);
        return s;
    }
    std::vector<uint64_t> served_per_thread() const {
        std::vector<uint64_t> v;
        for (size_t i = 0; i < th_.size(); i++) v.push_back(served_[i].load());
        return v;
    }

private:
    void run(int tid, int nthreads, int cpu) {
        if (cpu >= 0) {
            cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        std::vector<int> mine;
        std::vector<uint32_t> last;
        for (int l = tid; l < lanes_; l += nthreads) {
            mine.push_back(l);
            last.push_back(__atomic_load_n(&mb_[l].resp_seq, __ATOMIC_ACQUIRE));
        }
        uint64_t n = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            bool any = false;
            for (size_t k = 0; k < mine.size(); k++) {
                Mailbox* m = &mb_[mine[k]];
                uint32_t s = __atomic_load_n(&m->req_seq, __ATOMIC_ACQUIRE);
                if (s == last[k]) continue;
                uint32_t op = __atomic_load_n(&m->op, __ATOMIC_RELAXED);
                uint32_t a  = __atomic_load_n(&m->args[0], __ATOMIC_RELAXED);
                uint32_t b  = __atomic_load_n(&m->args[1], __ATOMIC_RELAXED);
                uint32_t r;
                bool ok = exec_op(op, a, b, &r);
                burn_ns(work_ns_);
                m->result = r;
                m->status = ok ? ST_OK : ST_BADOP;
                __atomic_store_n(&m->resp_seq, s, __ATOMIC_RELEASE);
                last[k] = s;
                served_[tid].store(++n, std::memory_order_relaxed);
                any = true;
            }
            if (!any) _mm_pause();
        }
    }

    int lanes_;
    uint32_t work_ns_;
    Mailbox* mb_ = nullptr;
    Mailbox* d_mb_ = nullptr;
    uint32_t* d_seq_ = nullptr;
    std::atomic<bool> stop_{false};
    std::unique_ptr<std::atomic<uint64_t>[]> served_;
    std::vector<std::thread> th_;
};
#endif

// ===================================================================== batched
// One ring of 128-bit request packets + one ring of 128-bit responses, one
// doorbell per batch. Unrelated requests from any token/sequence share a batch.

struct alignas(16) Pkt { uint32_t seq, op, a, b; };
struct alignas(16) Rsp { uint32_t seq, status, result, pad; };

struct BatchBell {
    alignas(64) uint32_t bell_seq;   // GPU -> CPU
    uint32_t bell_n;
    alignas(64) uint32_t done_seq;   // CPU -> GPU
};

#ifndef __CUDACC_RTC__
class SpinBarrier {
public:
    explicit SpinBarrier(int n) : n_(n) {}
    void wait() {
        int g = gen_.load(std::memory_order_acquire);
        if (count_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
            count_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        } else {
            while (gen_.load(std::memory_order_acquire) == g) _mm_pause();
        }
    }
private:
    const int n_;
    std::atomic<int> count_{0};
    std::atomic<int> gen_{0};
};

class BatchPool {
public:
    BatchPool(int capacity, int threads, std::vector<int> cpus = {}, uint32_t work_ns = 0)
        : cap_(capacity), work_ns_(work_ns), bar_(threads) {
        if (capacity < 1 || threads < 1) throw std::runtime_error("capacity/threads must be >= 1");
        lp_check(cudaHostAlloc(&bell_, sizeof(BatchBell), cudaHostAllocMapped), "alloc bell");
        lp_check(cudaHostAlloc(&req_, sizeof(Pkt) * cap_, cudaHostAllocMapped), "alloc req");
        lp_check(cudaHostAlloc(&rsp_, sizeof(Rsp) * cap_, cudaHostAllocMapped), "alloc rsp");
        std::memset((void*)bell_, 0, sizeof(BatchBell));
        std::memset((void*)req_, 0, sizeof(Pkt) * cap_);
        std::memset((void*)rsp_, 0, sizeof(Rsp) * cap_);
        lp_check(cudaHostGetDevicePointer(&d_bell_, bell_, 0), "devptr bell");
        lp_check(cudaHostGetDevicePointer(&d_req_, req_, 0), "devptr req");
        lp_check(cudaHostGetDevicePointer(&d_rsp_, rsp_, 0), "devptr rsp");
        served_ = std::make_unique<std::atomic<uint64_t>[]>(threads);
        batches_ = 0;
        const uint32_t start = 0;  // all threads share the same starting epoch
        for (int t = 0; t < threads; t++) {
            served_[t] = 0;
            int cpu = cpus.empty() ? -1 : cpus[t % cpus.size()];
            th_.emplace_back([this, t, threads, cpu, start] { run(t, threads, cpu, start); });
        }
    }
    ~BatchPool() {
        stop_ = true;
        for (auto& t : th_) t.join();
        cudaFreeHost(rsp_); cudaFreeHost(req_); cudaFreeHost(bell_);
    }
    int capacity() const { return cap_; }
    BatchBell* d_bell() const { return d_bell_; }
    Pkt* d_req() const { return d_req_; }
    Rsp* d_rsp() const { return d_rsp_; }
    uint64_t batches() const { return batches_.load(); }
    std::vector<uint64_t> served_per_thread() const {
        std::vector<uint64_t> v;
        for (size_t i = 0; i < th_.size(); i++) v.push_back(served_[i].load());
        return v;
    }

private:
    void run(int tid, int K, int cpu, uint32_t last) {
        if (cpu >= 0) {
            cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
        uint64_t n_served = 0;
        while (true) {
            uint32_t s;
            while ((s = __atomic_load_n(&bell_->bell_seq, __ATOMIC_ACQUIRE)) == last) {
                if (stop_.load(std::memory_order_relaxed)) return;
                _mm_pause();
            }
            uint32_t n = __atomic_load_n(&bell_->bell_n, __ATOMIC_RELAXED);
            if (n > (uint32_t)cap_) n = cap_;
            // contiguous chunk per thread
            uint32_t lo = (uint64_t)n * tid / K, hi = (uint64_t)n * (tid + 1) / K;
            for (uint32_t j = lo; j < hi; j++) {
                Pkt p = req_[j];
                if (p.seq == s && is_chip_op(p.op & 0xFF)) continue;   // phase 2, in token order
                Rsp out{p.seq, ST_OK, 0, 0};
                if (p.seq != s) out.status = ST_BADOP;             // stale / torn packet
                else if (!exec_op(p.op, p.a, p.b, &out.result)) out.status = ST_BADOP;
                burn_ns(work_ns_);
                rsp_[j] = out;
            }
            n_served += hi - lo;
            served_[tid].store(n_served, std::memory_order_relaxed);
            bar_.wait();
            if (tid == 0) {
                // chip ops have side effects whose order matters (scroller text, register
                // writes): run them serially, sorted by the token row the GPU tagged them with
                chip_.clear();
                for (uint32_t j = 0; j < n; j++)
                    if (req_[j].seq == s && is_chip_op(req_[j].op & 0xFF))
                        chip_.push_back({req_[j].op >> 8, j});
                std::sort(chip_.begin(), chip_.end());
                for (auto& [row, j] : chip_) {
                    Pkt p = req_[j];
                    Rsp out{p.seq, ST_OK, 0, 0};
                    if (!exec_op(p.op, p.a, p.b, &out.result)) out.status = ST_BADOP;
                    rsp_[j] = out;
                }
                batches_.fetch_add(1, std::memory_order_relaxed);
                __atomic_store_n(&bell_->done_seq, s, __ATOMIC_RELEASE);
            }
            last = s;
        }
    }

    int cap_;
    uint32_t work_ns_;
    SpinBarrier bar_;
    std::vector<std::pair<uint32_t, uint32_t>> chip_;    // (row, slot), thread 0 only
    BatchBell *bell_ = nullptr, *d_bell_ = nullptr;
    Pkt *req_ = nullptr, *d_req_ = nullptr;
    Rsp *rsp_ = nullptr, *d_rsp_ = nullptr;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> batches_{0};
    std::unique_ptr<std::atomic<uint64_t>[]> served_;
    std::vector<std::thread> th_;
};
#endif

}  // namespace lp
