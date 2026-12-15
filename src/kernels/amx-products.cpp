// AMX matrix products (tdpbssd for int8, tdpbf16ps for BF16) over weights packed by amx-pack.cpp.
// F32 and F16 weights (used by the text, caption and speaker encoders and the duration predictor) delegate to AVX-512.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include "amx.h"
#include "parallel.h"

namespace irodori {

const Kernels & avx512_kernels();

namespace amx {

namespace {

constexpr int64_t kRows = 32;
constexpr int64_t kChunk = 96;  // exact multiple of 32 (three 32x32 AMX blocks per chunk)

struct Term {
    const void * x;
    int64_t offset, lo, hi;
    int64_t tap;
};

struct Product {
    float * y;
    int64_t y_stride, rows;
    const Packed * w;
    const float * bias;
    const float * x_scales;
    Term terms[8];
    int n_terms;
    int64_t y_from = 0;
};

template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_.reset(new (std::align_val_t{64}) T[(size_t) n]);
            size_ = n;
        }
        return data_.get();
    }

private:
    struct Deleter {
        void operator()(T * p) const { ::operator delete[](p, std::align_val_t{64}); }
    };
    std::unique_ptr<T[], Deleter> data_;
    int64_t size_ = 0;
};

thread_local Scratch<uint16_t> t_bf16[2];
thread_local Scratch<int8_t> t_s8[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<uint8_t> t_stage;
thread_local Scratch<float> t_pre_row;

bool is_amx(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }

struct alignas(64) TileCfg {
    uint8_t palette_id = 1;
    uint8_t start_row = 0;
    uint8_t reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

struct TileGuard {
    TileGuard() {
        TileCfg cfg;
        for (int i = 0; i < 8; i++) {
            cfg.rows[i] = 16;
            cfg.colsb[i] = 64;
        }
        _tile_loadconfig(&cfg);
    }
    ~TileGuard() { _tile_release(); }
};

struct Input {
    uint16_t * bf16 = nullptr;
    int8_t * s8 = nullptr;
    float * scales = nullptr;
    const void * x = nullptr;
    int64_t row = 0;

    Input(const Packed & w, int64_t t, int set) {
        if (w.format == Format::BF16) {
            row = kblocks_bf16(w.in) * kKBf16;
            bf16 = t_bf16[set].get(t * row);
            x = bf16;
        } else {
            row = kblocks_int8(w.in) * kKInt8;
            s8 = t_s8[set].get(t * row);
            scales = t_scales[set].get(t);
            x = s8;
        }
    }

    Input(const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr, const RmsModulate * mod = nullptr)
        : Input(w, t, 0) {
        const int64_t in = w.in;
        const int64_t jobs = 4 * (int64_t) threads();
        const int64_t chunk = std::clamp<int64_t>((t + jobs - 1) / jobs, 1, kChunk);
        parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
            float * tmp = (pre || (mod && s8)) ? t_pre_row.get(in) : nullptr;
            for (int64_t r = c * chunk; r < std::min(t, (c + 1) * chunk); r++) {
                const float * xr = x_in + r * in;
                if (mod) {
                    avx512::round_modulated_row(w, xr, *mod, tmp, row, bf16 ? bf16 + r * row : nullptr,
                                                s8 ? s8 + r * row : nullptr, scales ? scales + r : nullptr);
                } else {
                    if (pre) avx512::snake_row(xr, tmp, in, *pre);
                    round(w, r, pre ? tmp : xr);
                }
            }
        });
    }

    void round(const Packed & w, int64_t r, const float * xr) const {
        round_row(w, xr, bf16 ? bf16 + r * row : nullptr, s8 ? s8 + r * row : nullptr, scales ? scales + r : nullptr);
    }
};

/**
 * Prepare contiguous 16- or 32-row input pointers for _tile_loadd. When all rows of the AMX block are valid in the
 * input buffer, read directly without copying; otherwise stage valid rows and zero the rest so _tile_loadd never reads
 * past the buffer.
 */
void prepare_term(const Term & term, int64_t r0, int64_t nr, bool two_rows, int64_t rb, const float * x_scales,
                  const uint8_t *& xa0, const uint8_t *& xa1, const float *& xs, float xs_buf[kRows]) {
    const int64_t need = two_rows ? 32 : 16;
    if (nr == need && r0 >= term.lo && r0 + need <= term.hi) {
        const int64_t first = r0 + term.offset;
        xa0 = static_cast<const uint8_t *>(term.x) + first * rb;
        xa1 = xa0 + 16 * rb;
        xs = x_scales ? x_scales + first : nullptr;
        return;
    }
    uint8_t * st = t_stage.get(need * rb);
    const auto * base = static_cast<const uint8_t *>(term.x);
    for (int64_t rr = 0; rr < need; rr++) {
        const int64_t r = r0 + rr;
        if (rr < nr && r >= term.lo && r < term.hi) {
            std::memcpy(st + rr * rb, base + (r + term.offset) * rb, (size_t) rb);
            if (x_scales) xs_buf[rr] = x_scales[r + term.offset];
        } else {
            std::memset(st + rr * rb, 0, (size_t) rb);
            if (x_scales) xs_buf[rr] = 0.0f;
        }
    }
    xa0 = st;
    xa1 = st + 16 * rb;
    xs = x_scales ? xs_buf : nullptr;
}

void run_amx_k_int8(const uint8_t * xa0, const uint8_t * xa1, const uint8_t * wp, int64_t kb, int rb, bool two_rows, bool two_cols) {
    if (two_rows && two_cols) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_loadd(5, xa1 + k * 64, rb);
            _tile_dpbssd(2, 5, 6);
            _tile_loadd(7, wp + 1024, 64);
            _tile_dpbssd(1, 4, 7);
            _tile_dpbssd(3, 5, 7);
            wp += 2048;
        }
    } else if (two_rows) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_loadd(5, xa1 + k * 64, rb);
            _tile_dpbssd(2, 5, 6);
            wp += 2048;
        }
    } else if (two_cols) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_loadd(7, wp + 1024, 64);
            _tile_dpbssd(1, 4, 7);
            wp += 2048;
        }
    } else {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbssd(0, 4, 6);
            wp += 2048;
        }
    }
}

void run_amx_k_bf16(const uint8_t * xa0, const uint8_t * xa1, const uint8_t * wp, int64_t kb, int rb, bool two_rows, bool two_cols) {
    if (two_rows && two_cols) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(5, xa1 + k * 64, rb);
            _tile_dpbf16ps(2, 5, 6);
            _tile_loadd(7, wp + 1024, 64);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(3, 5, 7);
            wp += 2048;
        }
    } else if (two_rows) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(5, xa1 + k * 64, rb);
            _tile_dpbf16ps(2, 5, 6);
            wp += 2048;
        }
    } else if (two_cols) {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(7, wp + 1024, 64);
            _tile_dpbf16ps(1, 4, 7);
            wp += 2048;
        }
    } else {
        for (int64_t k = 0; k < kb; k++) {
            _tile_loadd(4, xa0 + k * 64, rb);
            _tile_loadd(6, wp, 64);
            _tile_dpbf16ps(0, 4, 6);
            wp += 2048;
        }
    }
}

void tile_int8(const Product & p, int64_t r0, int64_t nr, int64_t t) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out), kb = kblocks_int8(w.in);
    const int64_t rb = kb * 64;
    const bool two_rows = nr > 16, two_cols = cols > 16;
    const __mmask16 m0 = avx512::lanes(cols), m1 = avx512::lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols);
    const __m512 b1 = two_cols ? _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16) : _mm512_setzero_ps();

    alignas(64) int32_t buf0[256], buf1[256], buf2[256], buf3[256];
    float xs_buf[kRows];

    if (p.n_terms == 1) {
        const Term & term = p.terms[0];
        if (r0 + nr <= term.lo || r0 >= term.hi) {
            for (int64_t rr = 0; rr < nr; rr++) {
                float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
                _mm512_mask_storeu_ps(yr, m0, b0);
                if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, b1);
            }
            return;
        }
        const uint8_t * xa0 = nullptr, * xa1 = nullptr;
        const float * xs = nullptr;
        prepare_term(term, r0, nr, two_rows, rb, p.x_scales, xa0, xa1, xs, xs_buf);
        const size_t at = (size_t) (term.tap * ot + t);
        const uint8_t * wp = static_cast<const uint8_t *>(w.values) + at * (size_t) kb * 2048;
        _tile_zero(0);
        if (two_cols) _tile_zero(1);
        if (two_rows) {
            _tile_zero(2);
            if (two_cols) _tile_zero(3);
        }
        run_amx_k_int8(xa0, xa1, wp, kb, (int) rb, two_rows, two_cols);
        _tile_stored(0, buf0, 64);
        if (two_cols) _tile_stored(1, buf1, 64);
        if (two_rows) {
            _tile_stored(2, buf2, 64);
            if (two_cols) _tile_stored(3, buf3, 64);
        }
        const __m512 c0 = _mm512_loadu_ps(w.scales.data() + at * kCols);
        const __m512 c1 = two_cols ? _mm512_loadu_ps(w.scales.data() + at * kCols + 16) : _mm512_setzero_ps();
        const int64_t n0 = std::min<int64_t>(16, nr);
        for (int64_t rr = 0; rr < n0; rr++) {
            const __m512 sc = _mm512_set1_ps(xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            _mm512_mask_storeu_ps(yr, m0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf0 + rr * 16)), _mm512_mul_ps(c0, sc), b0));
            if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf1 + rr * 16)), _mm512_mul_ps(c1, sc), b1));
        }
        for (int64_t rr = 16; rr < nr; rr++) {
            const __m512 sc = _mm512_set1_ps(xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            _mm512_mask_storeu_ps(yr, m0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf2 + (rr - 16) * 16)), _mm512_mul_ps(c0, sc), b0));
            if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf3 + (rr - 16) * 16)), _mm512_mul_ps(c1, sc), b1));
        }
        return;
    }

    alignas(64) float acc0[kRows][16], acc1[kRows][16];
    for (int64_t rr = 0; rr < nr; rr++) {
        _mm512_store_ps(acc0[rr], b0);
        if (two_cols) _mm512_store_ps(acc1[rr], b1);
    }
    const int64_t n0 = std::min<int64_t>(16, nr);
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        if (r0 + nr <= term.lo || r0 >= term.hi) continue;
        const uint8_t * xa0 = nullptr, * xa1 = nullptr;
        const float * xs = nullptr;
        prepare_term(term, r0, nr, two_rows, rb, p.x_scales, xa0, xa1, xs, xs_buf);
        const size_t at = (size_t) (term.tap * ot + t);
        const uint8_t * wp = static_cast<const uint8_t *>(w.values) + at * (size_t) kb * 2048;
        _tile_zero(0);
        if (two_cols) _tile_zero(1);
        if (two_rows) {
            _tile_zero(2);
            if (two_cols) _tile_zero(3);
        }
        run_amx_k_int8(xa0, xa1, wp, kb, (int) rb, two_rows, two_cols);
        _tile_stored(0, buf0, 64);
        if (two_cols) _tile_stored(1, buf1, 64);
        if (two_rows) {
            _tile_stored(2, buf2, 64);
            if (two_cols) _tile_stored(3, buf3, 64);
        }
        const __m512 c0 = _mm512_loadu_ps(w.scales.data() + at * kCols);
        const __m512 c1 = two_cols ? _mm512_loadu_ps(w.scales.data() + at * kCols + 16) : _mm512_setzero_ps();
        for (int64_t rr = 0; rr < n0; rr++) {
            const __m512 sc = _mm512_set1_ps(xs[rr]);
            _mm512_store_ps(acc0[rr], _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf0 + rr * 16)), _mm512_mul_ps(c0, sc), _mm512_load_ps(acc0[rr])));
            if (two_cols) _mm512_store_ps(acc1[rr], _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf1 + rr * 16)), _mm512_mul_ps(c1, sc), _mm512_load_ps(acc1[rr])));
        }
        for (int64_t rr = 16; rr < nr; rr++) {
            const __m512 sc = _mm512_set1_ps(xs[rr]);
            _mm512_store_ps(acc0[rr], _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf2 + (rr - 16) * 16)), _mm512_mul_ps(c0, sc), _mm512_load_ps(acc0[rr])));
            if (two_cols) _mm512_store_ps(acc1[rr], _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(buf3 + (rr - 16) * 16)), _mm512_mul_ps(c1, sc), _mm512_load_ps(acc1[rr])));
        }
    }
    for (int64_t rr = 0; rr < nr; rr++) {
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, _mm512_load_ps(acc0[rr]));
        if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, _mm512_load_ps(acc1[rr]));
    }
}

void tile_bf16(const Product & p, int64_t r0, int64_t nr, int64_t t) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out), kb = kblocks_bf16(w.in);
    const int64_t rb = kb * 64;
    const bool two_rows = nr > 16, two_cols = cols > 16;
    const __mmask16 m0 = avx512::lanes(cols), m1 = avx512::lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols);
    const __m512 b1 = two_cols ? _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16) : _mm512_setzero_ps();

    _tile_zero(0);
    if (two_cols) _tile_zero(1);
    if (two_rows) {
        _tile_zero(2);
        if (two_cols) _tile_zero(3);
    }
    float xs_buf[kRows];
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        if (r0 + nr <= term.lo || r0 >= term.hi) continue;
        const uint8_t * xa0 = nullptr, * xa1 = nullptr;
        const float * xs = nullptr;
        prepare_term(term, r0, nr, two_rows, rb, nullptr, xa0, xa1, xs, xs_buf);
        const size_t at = (size_t) (term.tap * ot + t);
        const uint8_t * wp = static_cast<const uint8_t *>(w.values) + at * (size_t) kb * 2048;
        run_amx_k_bf16(xa0, xa1, wp, kb, (int) rb, two_rows, two_cols);
    }
    alignas(64) float buf0[256], buf1[256], buf2[256], buf3[256];
    _tile_stored(0, buf0, 64);
    if (two_cols) _tile_stored(1, buf1, 64);
    if (two_rows) {
        _tile_stored(2, buf2, 64);
        if (two_cols) _tile_stored(3, buf3, 64);
    }
    const int64_t n0 = std::min<int64_t>(16, nr);
    for (int64_t rr = 0; rr < n0; rr++) {
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, _mm512_add_ps(_mm512_load_ps(buf0 + rr * 16), b0));
        if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, _mm512_add_ps(_mm512_load_ps(buf1 + rr * 16), b1));
    }
    for (int64_t rr = 16; rr < nr; rr++) {
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, _mm512_add_ps(_mm512_load_ps(buf2 + (rr - 16) * 16), b0));
        if (two_cols) _mm512_mask_storeu_ps(yr + 16, m1, _mm512_add_ps(_mm512_load_ps(buf3 + (rr - 16) * 16), b1));
    }
}

void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end) {
    const Format f = p.w->format;
    for (int64_t t = t_begin; t < t_end; t++) {
        for (int64_t r = r_begin; r < r_end; r += kRows) {
            const int64_t nr = std::min(kRows, r_end - r);
            if (f == Format::Int8) {
                tile_int8(p, r, nr, t);
            } else {
                tile_bf16(p, r, nr, t);
            }
        }
    }
}

void run(const std::vector<Product> & ps) {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    int64_t total_ot = 0;
    bool short_linear = true;
    for (const Product & p : ps) {
        total_ot += tiles(p.w->out);
        if (p.n_terms != 1 || p.rows > 512) short_linear = false;
    }
    // Split across all outputs so each panel is streamed once across the rows of a short linear group.
    if (short_linear && total_ot >= 2 * (int64_t) threads()) {
        for (const Product & p : ps) {
            const int64_t ot = tiles(p.w->out);
            const int64_t groups = std::min(ot, (want / 2 * ot + total_ot - 1) / total_ot);
            for (int64_t g = 0; g < groups; g++) {
                jobs.push_back({&p, 0, p.rows, g * ot / groups, (g + 1) * ot / groups});
            }
        }
    } else {
        int64_t chunks = 0;
        for (const Product & p : ps) chunks += (p.rows + kChunk - 1) / kChunk;
        for (const Product & p : ps) {
            const int64_t ot = tiles(p.w->out);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want + chunks - 1) / std::max<int64_t>(chunks, 1)));
            const int64_t per = (ot + groups - 1) / groups;
            for (int64_t r = 0; r < p.rows; r += kChunk) {
                for (int64_t t = 0; t < ot; t += per) jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
            }
        }
    }
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        TileGuard guard;
        const Job & job = jobs[(size_t) j];
        run_rows(*job.p, job.r_begin, job.r_end, job.t_begin, job.t_end);
    });
}

Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (w.k < 1) throw std::logic_error("a convolution needs at least one tap");
    if (w.k > 8) throw std::logic_error("convolutions wider than 8 taps are not written");
    Product p{y, w.out, t, &w, bias, in.scales, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {in.x, offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    return p;
}

void convolve(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    const Input in(w, x, t, pre);
    run({convolution(in, t, w, bias, dilation, y)});
}

thread_local Scratch<float> t_unit_h, t_unit_x, t_unit_a, t_unit_scales;
thread_local Scratch<uint16_t> t_unit_bf16;
thread_local Scratch<int8_t> t_unit_s8;

void unit(const float * x, float * out, int64_t t, const ResidualUnit & u, const Input & in, const ResidualUnit * next, const Input & after) {
    const Packed & w1 = *u.conv1, & w2 = *u.conv2;
    if (w2.k != 1 || w2.in != w1.out || w2.out != w1.in) {
        throw std::logic_error("a residual unit's conv2 is not a linear layer back to its input");
    }
    const Product p1 = convolution(in, t, w1, u.bias1, u.dilation, nullptr);
    const int64_t c = w1.in, mid = w1.out;
    const int64_t row2_bf16 = kblocks_bf16(mid) * kKBf16;
    const int64_t row2_s8 = kblocks_int8(mid) * kKInt8;
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        TileGuard guard;
        const int64_t r0 = chunk * kChunk, n = std::min(kChunk, t - r0);
        Product q1 = p1;
        q1.y = t_unit_h.get(kChunk * mid);
        q1.y_from = r0;
        run_rows(q1, r0, r0 + n, 0, tiles(mid));

        uint16_t * bf16 = w2.format == Format::BF16 ? t_unit_bf16.get(kChunk * row2_bf16) : nullptr;
        int8_t * s8 = w2.format == Format::Int8 ? t_unit_s8.get(kChunk * row2_s8) : nullptr;
        float * scales = w2.format == Format::Int8 ? t_unit_scales.get(kChunk) : nullptr;
        float * snaked = t_unit_x.get(std::max(mid, c));
        for (int64_t i = 0; i < n; i++) {
            avx512::snake_row(q1.y + i * mid, snaked, mid, u.snake2);
            round_row(w2, snaked, bf16 ? bf16 + i * row2_bf16 : nullptr, s8 ? s8 + i * row2_s8 : nullptr,
                      scales ? scales + i : nullptr);
        }
        const void * x2 = bf16 ? (const void *) bf16 : (const void *) s8;
        float * a = t_unit_a.get(kChunk * c);
        Product q2{a, c, n, &w2, u.bias2, scales, {{x2, 0, 0, n, 0}}, 1};
        run_rows(q2, 0, n, 0, tiles(c));
        const float * xr = x + r0 * c;
        float * yr = out + r0 * c;
        for (int64_t i = 0; i < n * c; i += 16) {
            const __mmask16 m = avx512::lanes(n * c - i);
            _mm512_mask_storeu_ps(yr + i, m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, xr + i), _mm512_maskz_loadu_ps(m, a + i)));
        }
        if (!next) return;
        for (int64_t i = 0; i < n; i++) {
            avx512::snake_row(yr + i * c, snaked, c, next->snake1);
            after.round(*next->conv1, r0 + i, snaked);
        }
    });
}

void convolve_transposed(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y,
                         const Snake * pre) {
    const Input in(w, x, t, pre);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, &w, bias, in.scales, {}, 2};
        p.terms[0] = {in.x, 0, 0, t, j + half};
        p.terms[1] = j < half ? Term{in.x, -1, 1, t, j + half + stride} : Term{in.x, 1, 0, t - 1, j - half};
        ps.push_back(p);
    }
    run(ps);
}

}  // namespace

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (!is_amx(w)) return avx512::conv1d(x, t, w, bias, dilation, y);
    convolve(x, t, w, bias, dilation, y, nullptr);
}

void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
    if (n <= 0) return;
    const Packed & first = *outs[0].w;
    if (!is_amx(first)) return avx512::linear_group(x, t, outs, n, mod, work);
    const Input in(first, x, t, nullptr, mod);
    std::vector<Product> ps;
    ps.reserve((size_t) n);
    for (int i = 0; i < n; i++) {
        const Packed & w = *outs[i].w;
        if (w.k != 1 || w.in != first.in || w.format != first.format) {
            throw std::logic_error("linear_group outputs must be linear layers of the same input width and format");
        }
        ps.push_back(convolution(in, t, w, outs[i].bias, 1, outs[i].y));
    }
    run(ps);
}

void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
    if (!is_amx(w)) return avx512::conv_transpose(x, t, w, bias, stride, y);
    convolve_transposed(x, t, w, bias, stride, y, nullptr);
}

void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y) {
    if (!is_amx(w)) return avx512::snake_conv1d(x, t, s, work, w, bias, dilation, y);
    convolve(x, t, w, bias, dilation, y, &s);
}

void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y) {
    if (!is_amx(w)) return avx512::snake_conv_transpose(x, t, s, work, w, bias, stride, y);
    convolve_transposed(x, t, w, bias, stride, y, &s);
}

float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) {
    if (n == 0) return x;
    if (!is_amx(*us[0].conv1)) return avx512::residual_units(x, t, us, n, work);
    Input in(*us[0].conv1, x, t, &us[0].snake1);
    for (int j = 0; j < n; j++) {
        const ResidualUnit * next = j + 1 < n ? &us[j + 1] : nullptr;
        const Input after = next ? Input(*next->conv1, t, (j + 1) % 2) : in;
        unit(x, x, t, us[j], in, next, after);
        in = after;
    }
    return x;
}

}  // namespace amx

const Kernels & amx_kernels() {
    static const Kernels k = [] {
        Kernels a = avx512_kernels();
        a.name = "amx";
        a.pack = amx::pack;
        a.conv1d = amx::conv1d;
        a.linear_group = amx::linear_group;
        a.conv_transpose = amx::conv_transpose;
        a.snake_conv1d = amx::snake_conv1d;
        a.snake_conv_transpose = amx::snake_conv_transpose;
        a.residual_units = amx::residual_units;
        return a;
    }();
    return k;
}

}  // namespace irodori
