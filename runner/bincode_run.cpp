// bincode_run — the model drives the QEMU RISC-V chip with no Python in the loop.
//
// llama.cpp runs the model (LoRA merged, GGUF). A cb_eval callback receives the output of decoder
// layer L for the token being processed, the write head (LayerNorm + one matrix, on the CPU) turns
// it into a port packet, and the packet is written straight into the QEMU machine's guest RAM
// (/dev/shm/bincode_qemu). WAIT blocks inside the callback, i.e. inside the forward pass, until
// the chip's beat counter gets there. Nothing parses the generated text.
//
//   runner/build.sh
//   chipset/qemu/run.sh &            # the RISC-V machine
//   runner/bincode_run -m models/bincode-code-Q6_K.gguf --head models/bincode-code --temp 0.8
//
// Repair mode (--routine FILE, repair model): the broken routine in FILE is read by the model and
// poked into the chip by the write head, where it crashes inside the firmware sandbox. When the
// head then fires CHIP_READ(FAULT_INFO), the callback waits for the chip to have run a frame,
// reads the fault register out of guest RAM, runs it through the read-back MLP and ADDS the result
// to the layer-L activation of that token, in place, before layer L+1 runs. The model's next
// tokens (PATCH n / new instruction / RUN) therefore depend on what the chip reported.
//   runner/bincode_run -m models/bincode-repair-Q6_K.gguf --head models/bincode-repair --routine runner/broken/hang_1.txt
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

enum { OP_WRITE = 12, OP_READ = 13, OP_STR = 14 };
enum { REG_SCR_CHAR = 0x10, REG_NOTE0 = 0x20, REG_PAT_CELL = 0x31, REG_PLAY = 0x32,
       REG_CODE_BEGIN = 0x40, REG_CODE_WORD = 0x41, REG_CODE_RUN = 0x42, REG_CODE_PATCH = 0x43,
       REG_PAL = 0x02, REG_FLASH_AUTO = 0x05, REG_BEAT = 0x82, REG_FAULT_INFO = 0x87,
       REG_DATA_BEGIN = 0x44, REG_STATE = 0x88, STATE_KIND = 4 };
static const char * STATE[] = {"empty: CPU waiting in the stub", "running: its own frame loop is alive", "crashed: back in the stub after a trap"};
enum { N_KIND = 8, N_IDX = 64 };
static const char * KIND[] = {"no fault", "illegal instruction", "bad memory access", "hang (watchdog)"};
enum { N_OP = 16, N_REG = 256, NF = 4, FD = 3, NB = 32, DIG0 = 1 + N_OP + N_REG, BIT0 = DIG0 + NF * FD * 10 };

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ the chip (QEMU guest RAM)
struct Chip {
    volatile uint32_t * u = nullptr;
    bool open(const char * path, uint64_t off) {
        int fd = ::open(path, O_RDWR);
        if (fd < 0) return false;
        struct stat sb;
        fstat(fd, &sb);
        void * p = mmap(nullptr, sb.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return false;
        u = (volatile uint32_t *)((char *)p + off);
        return u[0] == 0xB1C0DE02u;
    }
    bool alive() const {
        uint32_t a = u[20];
        for (int i = 0; i < 40; i++) {
            if (u[20] != a) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return false;
    }
    void push(uint32_t reg, uint32_t val) {
        uint32_t slot = __atomic_fetch_add((uint32_t *)&u[2], 1u, __ATOMIC_ACQ_REL);
        volatile uint32_t * e = u + 32 + (size_t)(slot % u[1]) * 4;
        e[1] = reg; e[2] = val;
        __atomic_store_n((uint32_t *)&e[0], slot + 1, __ATOMIC_RELEASE);
    }
    uint32_t frame() const { return u[16]; }
    uint32_t beat() const { return u[18]; }
    uint32_t faults() const { return u[22]; }
    uint32_t fx() const { return u[19]; }
    uint32_t fault_info() const { return u[26]; }
};

// ------------------------------------------------------------------ the bare machine (--bare)
// No firmware to interpret anything (chipset/bare/stub.S is 28 instructions): packets become plain
// writes into guest RAM. Same semantics as chipset/bare/barelib.py.
struct Bare {
    enum : uint32_t { RAM = 0x80000000u, MB = 0x83000000u, CODE = 0x80100000u, DATA = 0x82F00000u, PAGE = 0x1000 };
    enum { GO = 0, TOUCH = 1, TRAPS = 2, MCAUSE = 3, MEPC = 4, IDLE = 6, EFFECT = 16, FRAME = 17, NEXT_PAGE = 18 };
    volatile uint32_t * ram = nullptr;
    uint32_t ptr = DATA, pages[1000] = {0}, traps0 = 0, frame0 = 0, fault_page = 0;
    int last_run = -1;
    bool touch = false;
    long base = -1;
    static void nap(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
    volatile uint32_t & mb(int i) { return ram[(MB - RAM) / 4 + i]; }
    bool open(const char * path) {
        int fd = ::open(path, O_RDWR);
        if (fd < 0) return false;
        struct stat sb;
        fstat(fd, &sb);
        void * p = mmap(nullptr, sb.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED || sb.st_size < 0x04000000) return false;
        ram = (volatile uint32_t *)p;
        return true;
    }
    bool alive() { uint32_t a = mb(IDLE) + mb(FRAME); nap(60); return mb(IDLE) + mb(FRAME) != a; }
    template <class F> bool until(F f, int ms) { for (int i = 0; i < ms / 2; i++) { if (f()) return true; nap(2); } return f(); }
    int state() {                                           // 0 empty, 1 running, 2 crashed
        uint32_t f = mb(FRAME), i = mb(IDLE);
        nap(60);
        if (mb(FRAME) != f) return 1;
        return mb(TRAPS) && mb(IDLE) != i && mb(EFFECT) ? 2 : 0;
    }
    void code(uint32_t k) {
        uint32_t n = mb(NEXT_PAGE);
        mb(NEXT_PAGE) = n + 1;
        pages[k % 1000] = CODE + n * PAGE;
        ptr = pages[k % 1000]; touch = false;
    }
    void data(uint32_t n) { ptr = DATA + n * 0x40; touch = false; }
    void word(uint32_t w) {
        if (ptr < RAM + 0x1000 || ptr >= RAM + 0x04000000u) return;
        ram[(ptr - RAM) / 4] = w;
        if (touch) {                                        // code that already ran: the stub refreshes it
            until([&] { return mb(TOUCH) == 0; }, 300);
            mb(TOUCH) = ptr;
            until([&] { return mb(TOUCH) == 0; }, 300);
        }
        ptr += 4;
    }
    bool run(uint32_t k) {
        if (!pages[k % 1000]) return false;
        until([&] { return mb(GO) == 0; }, 1000);
        traps0 = mb(TRAPS); frame0 = mb(FRAME); last_run = (int)(k % 1000);
        mb(GO) = pages[k % 1000];
        return true;
    }
    void patch(uint32_t i) { if (fault_page) { ptr = fault_page + 4 * i; touch = true; } }
    void check(uint32_t & kind, uint32_t & idx) {
        until([&] { return mb(GO) == 0; }, 500);
        bool moved = until([&] { return mb(TRAPS) != traps0 || (mb(FRAME) != frame0 && mb(FRAME) - frame0 >= 4); }, 1000);
        kind = idx = 0;
        if (mb(TRAPS) != traps0) {
            uint32_t cause = mb(MCAUSE), pc = mb(MEPC), page = 0;
            for (uint32_t p : pages) if (p && pc >= p && pc < p + PAGE) page = p;
            if (page) idx = (pc - page) / 4;
            else page = mb(EFFECT) ? (mb(EFFECT) & ~(uint32_t)(PAGE - 1)) : (last_run >= 0 ? pages[last_run] : 0);
            fault_page = page;
            kind = cause == 0x80000007u ? 3 : cause == 2 ? 1 : 2;
            if (idx > 255) idx = 255;
        } else if (!moved || state() != 1) {
            fault_page = last_run >= 0 ? pages[last_run] : 0;
            kind = 3;
        }
    }
    double wait(uint32_t n) {                               // until the model's own frame counter gets there
        double a = now_s();
        if (base < 0) base = (long)mb(FRAME) - (long)n * 32;
        uint32_t last = mb(FRAME);
        double seen = now_s();
        while ((long)mb(FRAME) - base < (long)n * 32) {
            if (mb(FRAME) != last) { last = mb(FRAME); seen = now_s(); }
            else if (now_s() - seen > 0.5) break;           // the frame loop is not running: do not block
            nap(2);
        }
        return now_s() - a;
    }
};

// ------------------------------------------------------------------ write head
struct Head {
    int D = 0, W = 0, layer = 16, F = 0, H = 0;       // F, H: read-back MLP sizes (repair models only)
    std::vector<float> ln_w, ln_b, w, b, x, out;
    bool load(const std::string & dir) {
        std::ifstream js(dir + "/head.json");
        std::stringstream ss; ss << js.rdbuf();
        std::string s = ss.str();
        auto num = [&](const char * key) { auto p = s.find(key); return p == std::string::npos ? -1 : atoi(s.c_str() + s.find(':', p) + 1); };
        D = num("\"D\""); W = num("\"W\""); layer = num("\"layer\""); F = num("\"F\""); H = num("\"H\"");
        if (D <= 0 || W != BIT0 + NB) return false;
        ln_w.resize(D); ln_b.resize(D); w.resize((size_t)W * D); b.resize(W); x.resize(D); out.resize(W);
        std::ifstream f(dir + "/head.bin", std::ios::binary);
        f.read((char *)ln_w.data(), D * 4); f.read((char *)ln_b.data(), D * 4);
        f.read((char *)w.data(), (size_t)W * D * 4); f.read((char *)b.data(), W * 4);
        return (bool)f;
    }
    void run(const float * h) {                       // LayerNorm (eps 1e-5) + Linear
        double m = 0, v = 0;
        for (int i = 0; i < D; i++) m += h[i];
        m /= D;
        for (int i = 0; i < D; i++) v += (h[i] - m) * (h[i] - m);
        float inv = 1.0f / std::sqrt((float)(v / D) + 1e-5f);
        for (int i = 0; i < D; i++) x[i] = (h[i] - (float)m) * inv * ln_w[i] + ln_b[i];
        for (int o = 0; o < W; o++) {
            const float * r = &w[(size_t)o * D];
            float acc = b[o];
            for (int i = 0; i < D; i++) acc += r[i] * x[i];
            out[o] = acc;
        }
    }
    static int argmax(const float * p, int n) { int k = 0; for (int i = 1; i < n; i++) if (p[i] > p[k]) k = i; return k; }
    bool fire() const { return out[0] > 0; }
    int op() const { return argmax(&out[1], N_OP); }
    int reg() const { return argmax(&out[1 + N_OP], N_REG); }
    uint32_t field(int f) const {
        uint32_t v = 0, p = 1;
        for (int d = 0; d < FD; d++, p *= 10) v += p * argmax(&out[DIG0 + (f * FD + d) * 10], 10);
        return v;
    }
    uint32_t word() const { uint32_t v = 0; for (int i = 0; i < NB; i++) if (out[BIT0 + i] > 0) v |= 1u << i; return v; }
    uint32_t value(int reg) const {
        auto c = [&](int f) { uint32_t v = field(f); return v > 255 ? 255u : v; };
        if (reg == REG_CODE_WORD) return word();
        if (reg == REG_PAT_CELL) return c(0) | c(1) << 8 | c(2) << 16 | c(3) << 24;
        if (reg >= REG_NOTE0 && reg < REG_NOTE0 + 4) return c(0) | c(1) << 8;
        return c(0);
    }
};

// ------------------------------------------------------------------ read-back MLP (repair models)
struct ReadBack {
    int F = 0, H = 0, D = 0;
    std::vector<float> w1, b1, w2, b2, hid;
    bool load(const std::string & dir, int F_, int H_, int D_) {
        F = F_; H = H_; D = D_;
        if (F != 1 + N_KIND + N_IDX || H <= 0) return false;
        w1.resize((size_t)H * F); b1.resize(H); w2.resize((size_t)D * H); b2.resize(D); hid.resize(H);
        std::ifstream f(dir + "/read.bin", std::ios::binary);
        f.read((char *)w1.data(), w1.size() * 4); f.read((char *)b1.data(), H * 4);
        f.read((char *)w2.data(), w2.size() * 4); f.read((char *)b2.data(), D * 4);
        return (bool)f;
    }
    // features are one-hot (fired, fault kind, instruction index): Linear -> GELU -> Linear, added to h
    void add(uint32_t kind, uint32_t idx, float * h) {
        int k = 1 + (int)(kind < N_KIND ? kind : N_KIND - 1), i = 1 + N_KIND + (int)(idx < N_IDX ? idx : N_IDX - 1);
        for (int j = 0; j < H; j++) {
            const float * r = &w1[(size_t)j * F];
            float x = b1[j] + r[0] + r[k] + r[i];
            hid[j] = 0.5f * x * (1.0f + std::erf(x * 0.70710678f));
        }
        for (int o = 0; o < D; o++) {
            const float * r = &w2[(size_t)o * H];
            float acc = b2[o];
            for (int j = 0; j < H; j++) acc += r[j] * hid[j];
            h[o] += acc;
        }
    }
};

// ------------------------------------------------------------------ the port, called mid-forward-pass
struct Port {
    Chip chip;
    Head head;
    ReadBack rb;
    Bare bare;
    bool use_bare = false;
    int n_words = 0;
    bool repair = false, read_on = true;
    int prefill_from = -1;                   // repair: first token of the given routine in the prompt batch
    uint32_t run_frame = 0;
    std::vector<std::pair<uint32_t, uint32_t>> checks;
    std::string tname, piece;                // layer tensor name; text of the token being processed
    std::vector<float> buf;
    FILE * log = nullptr;
    bool trace = true, ended = false;
    long base = -1;
    int n_write = 0, n_str = 0, n_read = 0;
    double t0 = 0, waited = 0;

    void say(const char * what, const std::string & detail) {
        if (trace) printf("\033[36m[%7.2fs L%d->chip]\033[0m %s %s\n", now_s() - t0, head.layer, what, detail.c_str()), fflush(stdout);
    }
    // the given routine, as the model reads it: every instruction the head decodes goes to the chip
    void prefill(const float * h, int n) {
        int words = 0;
        for (int j = prefill_from; j < n; j++) {
            head.run(h + (size_t)j * head.D);
            if (!head.fire() || head.op() != OP_WRITE) continue;
            int reg = head.reg();
            uint32_t v = head.value(reg);
            chip.push((uint32_t)reg, v);
            words += reg == REG_CODE_WORD;
            if (log) fprintf(log, "W %d %u\n", reg, v);
        }
        run_frame = chip.frame();
        say("poked the given routine:", std::to_string(words) + " instruction words + BEGIN/RUN");
    }
    bool verbose = false;
    bool on_bare(float * h, int op, int reg);
    // -> true when h was changed (read-back injected) and must be written back into the graph
    bool on_layer(float * h) {
        head.run(h);
        if (!head.fire()) return false;
        int op = head.op(), reg = head.reg();
        char d[160];
        if (use_bare) return on_bare(h, op, reg);
        if (repair && op == OP_READ && reg == REG_FAULT_INFO) {
            uint32_t fi = 0;                              // wait until the chip has really run the routine
            for (int i = 0; i < 400; i++) {
                fi = chip.fault_info();
                if (chip.frame() >= run_frame + 2 && fi >> 31) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            uint32_t k = fi >> 31 ? fi & 255 : 0, idx = fi >> 31 ? fi >> 8 & 255 : 0;
            checks.push_back({k, idx});
            n_read++;
            if (log) fprintf(log, "R %d 0\n", reg);
            snprintf(d, sizeof d, "reg=0x87 FAULT_INFO  \033[%dm<- %s", k ? 31 : 32, k < 4 ? KIND[k] : "fault");
            std::string msg = d;
            if (k) msg += " at instruction " + std::to_string(idx);
            msg += read_on ? "\033[0m   (injected into layer " + std::to_string(head.layer) + ")" : "\033[0m   (NOT injected: --no-read)";
            say("CHIP_READ ", msg);
            if (!read_on) return false;
            rb.add(k, idx, h);
            return true;
        }
        if (op == OP_STR) {
            std::string s;
            for (unsigned char ch : piece) if (ch >= 32 && ch < 127 && ch != '"' && s.size() < 8) s += (char)ch;
            for (char ch : s) chip.push(REG_SCR_CHAR, (uint32_t)ch);
            n_str++;
            if (log) fprintf(log, "S %s\n", s.c_str());
            snprintf(d, sizeof d, "'%s'", s.c_str());
            say("CHIP_STR  ", d);
        } else if (op == OP_READ) {
            uint32_t n = head.field(0);
            n_read++;
            if (log) fprintf(log, "R %d 0\n", reg);
            if (reg != REG_BEAT) return false;
            if (base < 0) base = (long)chip.beat() - (long)n;
            double a = now_s();
            long b0 = (long)chip.beat() - base;
            while ((long)chip.beat() - base < (long)n && chip.alive()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            waited += now_s() - a;
            snprintf(d, sizeof d, "reg=0x82 BEAT  WAIT %u  <- beat=%ld%s", n, b0,
                     b0 < (long)n ? "  (held the forward pass until the music got there)" : "");
            say("CHIP_READ ", d);
        } else if (op == OP_WRITE) {
            uint32_t v = head.value(reg);
            chip.push((uint32_t)reg, v);
            n_write++;
            if (reg == REG_PLAY) ended = true;
            if (reg == REG_CODE_RUN) run_frame = chip.frame();
            if (log) fprintf(log, "W %d %u\n", reg, v);
            snprintf(d, sizeof d, "reg=0x%02x val=0x%08x%s", reg, v,
                     reg == REG_CODE_WORD ? "  (instruction word)" : reg == REG_CODE_RUN ? "  (run it)" :
                     reg == REG_CODE_PATCH ? "  (patch this instruction)" : "");
            say("CHIP_WRITE", d);
        }
        return false;
    }
};

bool Port::on_bare(float * h, int op, int reg) {
    char d[200];
    uint32_t f0 = head.field(0);
    if (log) fprintf(log, "%c %d %u\n", op == OP_READ ? 'R' : 'W', reg, op == OP_WRITE ? head.value(reg) : 0);
    if (op == OP_READ) {
        n_read++;
        if (reg == REG_STATE) {
            int st = bare.state();
            say("PROBE     ", std::string("\033[33m<- ") + STATE[st] + "\033[0m   (injected into layer " + std::to_string(head.layer) + ")");
            if (!read_on) return false;
            rb.add(STATE_KIND + st, 0, h);
            return true;
        }
        if (reg == REG_FAULT_INFO) {
            uint32_t k, idx;
            bare.check(k, idx);
            checks.push_back({k, idx});
            snprintf(d, sizeof d, "\033[%dm<- %s", k ? 31 : 32, k ? KIND[k < 4 ? k : 2] : "running, no fault");
            std::string msg = d;
            if (k) msg += " at instruction " + std::to_string(idx);
            say("CHECK     ", msg + "\033[0m   (injected into layer " + std::to_string(head.layer) + ")");
            if (!read_on) return false;
            rb.add(k, idx, h);
            return true;
        }
        if (reg == REG_BEAT) {
            double w = bare.wait(f0);
            waited += w;
            snprintf(d, sizeof d, "%u  (held the forward pass %.1fs for the machine's own frame counter)", f0, w);
            say("WAIT      ", d);
        }
        return false;
    }
    if (op != OP_WRITE) return false;
    n_write++;
    if (reg == REG_CODE_BEGIN) {
        if (n_words) { say("          ", "... " + std::to_string(n_words) + " words written into guest RAM"); n_words = 0; }
        bare.code(f0);
        snprintf(d, sizeof d, "%u  -> fresh page at 0x%08x", f0, bare.ptr);
        say("CODE      ", d);
    } else if (reg == REG_DATA_BEGIN) {
        bare.data(f0);
        snprintf(d, sizeof d, "%u  -> 0x%08x", f0, bare.ptr);
        say("DATA      ", d);
    } else if (reg == REG_CODE_WORD) {
        uint32_t w = head.word();
        if (trace && verbose) { snprintf(d, sizeof d, "[0x%08x] = 0x%08x", bare.ptr, w); say("POKE      ", d); }
        bare.word(w);
        n_words++;
    } else if (reg == REG_CODE_PATCH) {
        bare.patch(f0);
        snprintf(d, sizeof d, "instruction %u", f0);
        say("PATCH     ", d);
    } else if (reg == REG_CODE_RUN) {
        if (n_words) { say("          ", "... " + std::to_string(n_words) + " words written into guest RAM"); n_words = 0; }
        bool ok = bare.run(f0);
        snprintf(d, sizeof d, "%u  -> %s", f0, ok ? "address put in the mailbox" : "no such routine");
        say("RUN       ", d);
    } else if (reg == REG_PLAY) ended = true;
    return false;
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    Port * p = (Port *)ud;
    if (ask) return p->tname == t->name;                   // only the layer-L output
    int64_t D = t->ne[0], n = t->ne[1];
    if (D != p->head.D || t->type != GGML_TYPE_F32) return true;
    if (p->prefill_from >= 0) {                             // repair: the prompt batch carries the routine
        p->buf.resize((size_t)n * D);
        ggml_backend_tensor_get(t, p->buf.data(), 0, (size_t)n * D * sizeof(float));
        p->prefill(p->buf.data(), (int)n);
        p->prefill_from = -1;
        return true;
    }
    p->buf.resize(D);
    size_t off = (size_t)(n - 1) * D * sizeof(float);
    ggml_backend_tensor_get(t, p->buf.data(), off, D * sizeof(float));
    if (p->on_layer(p->buf.data()))                         // the newest token only
        ggml_backend_tensor_set(t, p->buf.data(), off, D * sizeof(float));   // layer L+1 sees the chip's answer
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, head_dir, prompt_path, out_prefix, shm = "/dev/shm/bincode_qemu";
    float temp = 0.8f, top_p = 0.95f;
    int seed = -1, max_new = 1500, ngl = 99, n_ctx = 8192, hold_ms = 3000;
    bool no_chip = false, temp_set = false, max_set = false;
    std::vector<std::string> routines;
    Port port;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto nx = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "-m") model_path = nx(); else if (a == "--head") head_dir = nx();
        else if (a == "--prompt") prompt_path = nx(); else if (a == "--temp") temp = std::stof(nx()), temp_set = true;
        else if (a == "--routine") routines.push_back(nx()); else if (a == "--no-read") port.read_on = false;
        else if (a == "--seed") seed = std::stoi(nx()); else if (a == "--max-new") max_new = std::stoi(nx()), max_set = true;
        else if (a == "-ngl") ngl = std::stoi(nx()); else if (a == "--ctx") n_ctx = std::stoi(nx());
        else if (a == "--out") out_prefix = nx(); else if (a == "--quiet") port.trace = false;
        else if (a == "--no-chip") no_chip = true; else if (a == "--bare") port.use_bare = true;
        else if (a == "--verbose") port.verbose = true; else if (a == "--hold") hold_ms = (int)(std::stof(nx()) * 1000);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || head_dir.empty()) {
        fprintf(stderr, "usage: bincode_run -m model.gguf --head DIR [--prompt FILE] [--temp T] [--seed N] [--max-new N] [-ngl N] [--out PREFIX] [--no-chip]\n"
                        "       repair: --routine FILE [--routine FILE ...] [--hold SECONDS] [--no-read]\n");
        return 1;
    }
    if (seed < 0) seed = (int)(std::chrono::system_clock::now().time_since_epoch().count() % 1000000);   // a new demo every run
    if (prompt_path.empty()) prompt_path = head_dir + "/prompt.txt";
    if (!port.head.load(head_dir)) { fprintf(stderr, "cannot load write head from %s\n", head_dir.c_str()); return 1; }
    port.tname = "l_out-" + std::to_string(port.head.layer);
    port.repair = !routines.empty();
    if (port.repair) {
        if (no_chip) { fprintf(stderr, "repair needs the live chip\n"); return 1; }
        if (!port.rb.load(head_dir, port.head.F, port.head.H, port.head.D)) {
            fprintf(stderr, "%s has no read-back MLP (read.bin): not a repair model\n", head_dir.c_str());
            return 1;
        }
        if (!temp_set) temp = 0;
        if (!max_set) max_new = 120;
    }
    if (port.use_bare) {
        if (!port.rb.load(head_dir, port.head.F, port.head.H, port.head.D)) {
            fprintf(stderr, "%s has no read-back MLP (read.bin): not a bare-machine model\n", head_dir.c_str());
            return 1;
        }
        bool up = false;
        for (int i = 0; i < 100 && !up; i++) {
            up = port.bare.open(getenv("BINCODE_BARE_SHM") ? getenv("BINCODE_BARE_SHM") : "/dev/shm/bincode_bare") && port.bare.alive();
            if (!up) { if (i == 5) fprintf(stderr, "waiting for the bare machine...\n"); std::this_thread::sleep_for(std::chrono::milliseconds(200)); }
        }
        if (!up) { fprintf(stderr, "no bare machine: start chipset/bare/run.sh first\n"); return 1; }
        no_chip = true;                                    // the old chip ring is not used
    }
    static uint32_t dummy[32 + 4 * 16] = {0xB1C0DE02u, 16};
    if (no_chip) port.chip.u = dummy;                      // fire into a scratch ring (for checking only)
    else if (![&] {                                        // the chip may still be booting: wait up to 20 s
                 for (int i = 0; i < 100; i++) {
                     if (port.chip.open(shm.c_str(), 0x03000000) && port.chip.alive()) return true;
                     if (i == 5) fprintf(stderr, "waiting for the QEMU chip...\n");
                     std::this_thread::sleep_for(std::chrono::milliseconds(200));
                 }
                 return false;
             }()) {
        fprintf(stderr, "no QEMU chip: start chipset/qemu/run.sh first (or pass --no-chip)\n");
        return 1;
    }
    if (!out_prefix.empty()) port.log = fopen((out_prefix + ".fired").c_str(), "w");
    std::ifstream pf(prompt_path);
    std::stringstream pss; pss << pf.rdbuf();
    std::string prompt = pss.str();

    llama_backend_init();
    llama_log_set([](enum ggml_log_level lvl, const char * txt, void *) { if (lvl >= GGML_LOG_LEVEL_ERROR) fputs(txt, stderr); }, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "cannot load %s\n", model_path.c_str()); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 2048;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &port;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "cannot create context\n"); return 1; }

    std::vector<llama_token> toks(prompt.size() + 16);
    int n = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), toks.data(), (int)toks.size(), false, true);
    toks.resize(n);
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0) {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist((uint32_t)seed));
    } else llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    printf("model + head ready (layer %d, %d outputs); %d prompt tokens; %s", port.head.layer, port.head.W, n,
           port.use_bare ? "bare machine attached (writing guest RAM directly)" : no_chip ? "chip not attached" : "chip attached (QEMU guest RAM)");
    if (temp > 0) printf("; seed %d (repeat this demo with --seed %d)", seed, seed);
    printf("\n\n");
    std::string text;
    auto generate = [&](std::vector<llama_token> & in, int & n_gen) -> double {
        if (llama_decode(ctx, llama_batch_get_one(in.data(), (int)in.size()))) { fprintf(stderr, "decode failed\n"); exit(1); }
        double t_gen = now_s();
        for (n_gen = 0; n_gen < max_new; n_gen++) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            char pc[256];
            int len = llama_token_to_piece(vocab, id, pc, sizeof pc, 0, false);
            port.piece.assign(pc, len > 0 ? len : 0);
            text += port.piece;
            if (llama_decode(ctx, llama_batch_get_one(&id, 1))) { fprintf(stderr, "decode failed\n"); break; }   // fires the port for this token
        }
        return now_s() - t_gen;
    };
    if (port.repair) {
        port.chip.push(REG_PAL, 2); port.chip.push(REG_FLASH_AUTO, 0);          // runner setup, not the model
        int fixed_n = 0;
        for (size_t r = 0; r < routines.size(); r++) {
            std::ifstream rf(routines[r]);
            std::stringstream rss; rss << rf.rdbuf();
            std::string body = rss.str(), listing;
            std::stringstream ls(body);
            for (std::string line; std::getline(ls, line);)                      // '#' lines are notes for people
                if (!line.empty() && line[0] != '#') listing += line + "\n";
            if (listing.empty()) { fprintf(stderr, "cannot read routine %s\n", routines[r].c_str()); return 1; }
            std::vector<llama_token> rt(listing.size() + 16);
            int rn = llama_tokenize(vocab, listing.c_str(), (int)listing.size(), rt.data(), (int)rt.size(), false, false);
            std::vector<llama_token> in = toks;
            in.insert(in.end(), rt.begin(), rt.begin() + rn);
            printf("=== routine %zu: %s ===\n", r + 1, routines[r].c_str());
            { std::stringstream n2(body); for (std::string line; std::getline(n2, line);) if (!line.empty() && line[0] == '#') printf("    %s\n", line.c_str() + 1); }
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_sampler_reset(smpl);
            text.clear(); port.checks.clear();
            port.prefill_from = n; port.t0 = now_s();
            uint32_t f0 = port.chip.faults();
            int n_gen = 0;
            double dt = generate(in, n_gen);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            uint32_t fi = port.chip.fault_info(), fx = port.chip.fx();
            std::string flat;
            for (char ch : text) flat += ch == '\n' ? std::string(" / ") : std::string(1, ch);
            while (flat.size() >= 3 && flat.compare(flat.size() - 3, 3, " / ") == 0) flat.erase(flat.size() - 3);
            bool said_ok = flat.size() >= 2 && flat.compare(flat.size() - 2, 2, "OK") == 0;
            bool fixed = fx == 5 && fi == 0x80000000u && said_ok;
            fixed_n += fixed;
            printf("    model wrote: %s\n", flat.c_str());
            printf("    %d tokens in %.1fs (%.1f tokens/s incl. waiting for the chip); %u crash(es) caught by the sandbox; chip now %s, "
                   "fault register = %s  ->  %s\033[0m\n\n", n_gen, dt, n_gen / (dt > 0.01 ? dt : 1), port.chip.faults() - f0,
                   fx == 5 ? "running the routine" : "NOT running the routine", (fi & 255) < 4 ? KIND[fi & 255] : "fault",
                   fixed ? "\033[32mREPAIRED" : "\033[31mNOT REPAIRED");
            if (!out_prefix.empty()) std::ofstream(out_prefix + "." + std::to_string(r + 1) + ".txt") << text;
            if (r + 1 < routines.size()) std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms));
        }
        printf("%d/%zu routines repaired on the live RISC-V machine (no Python in the loop)\n", fixed_n, routines.size());
    } else {
        uint32_t faults0 = port.chip.faults();
        port.t0 = now_s();
        int n_gen = 0;
        double dt = generate(toks, n_gen);
        printf("\n%d tokens in %.1fs = %.1f tokens/s (%.1f/s not counting %.1fs held for the music)\n", n_gen, dt, n_gen / dt,
               n_gen / (dt - port.waited > 0.01 ? dt - port.waited : dt), port.waited);
        printf("port: %d register writes, %d text chunks, %d reads; END fired: %s", port.n_write, port.n_str, port.n_read,
               port.ended ? "yes" : "no");
        if (port.use_bare) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            printf("; machine now: %s; traps so far %u; pages used %u", STATE[port.bare.state()],
                   (uint32_t)port.bare.mb(Bare::TRAPS), (uint32_t)port.bare.mb(Bare::NEXT_PAGE));
        } else if (!no_chip) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            printf("; chip caught %u crash(es)", port.chip.faults() - faults0);
        }
        printf("\n");
    }
    if (!out_prefix.empty()) {
        if (!port.repair) std::ofstream(out_prefix + ".txt") << text;
        fclose(port.log);
    }
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
