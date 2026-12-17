/*
 * Helios-G2-50M Native CPU Inference Engine (AVX2 + FMA + F16C + Lock-Free Spin Pool)
 * 100% Offline Non-Attention Neural Text-to-SVG Sequence Generator
 *
 * Compile:
 *   gcc -O3 -mavx2 -mfma -mf16c -fopenmp -Wall -Wextra native/helios_infer.c -o native/helios_infer.exe -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#include <malloc.h>
static void *aligned_alloc_32(size_t n) { return _aligned_malloc(n, 32); }
static void aligned_free_32(void *p) { _aligned_free(p); }
#else
#include <unistd.h>
static void *aligned_alloc_32(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 32, n) != 0) return NULL;
    return p;
}
static void aligned_free_32(void *p) { free(p); }
#endif

#define MAX_PROMPT_LEN 128
#define MAX_ENC_LAYERS 8
#define MAX_DEC_LAYERS 16
#define MAX_SLOTS 16
#define MAX_EXPERTS 16
#define MAX_D 512
#define MAX_DFF 1536
#define MAX_SVG_VOCAB 640
#define CONV_LONG_K 7
#define MAX_THREADS 8

/* Structured SVG AST Token IDs (exact match with train_svg.py & infer.mjs) */
#define SVG_PAD 0
#define SVG_BOS 1
#define SVG_EOS 2
#define CANVAS_1_1 3
#define CANVAS_5_3 4
#define CANVAS_4_3 5
#define CANVAS_3_4 6

#define TOK_RECT 7
#define TOK_RRECT 8
#define TOK_CIRCLE 9
#define TOK_ELLIPSE 10
#define TOK_LINE 11
#define TOK_POLY 12
#define TOK_PLINE 13
#define TOK_PATH 14
#define TOK_GRAD_LIN 15
#define TOK_GRAD_RAD 16

#define TOK_P_M 17
#define TOK_P_L 18
#define TOK_P_Q 19
#define TOK_P_C 20
#define TOK_P_Z 21

#define SW_BASE 22
#define SW_COUNT 8
#define OP_BASE 30
#define OP_COUNT 9
#define GSLOT_BASE 39
#define GSLOT_COUNT 4
#define TOK_CAP_ROUND 43

#define X_BASE 48
#define Y_BASE 177
#define COORD_COUNT 129

#define COL_NONE 306
#define COL_GRAD_BASE 307
#define COL_RGB_BASE 311
#define COL_END 551

typedef struct {
    const float *norm1_w;
    const float *conv3_w;
    const float *conv3_b;
    const float *conv5_w;
    const float *conv5_b;
    const uint16_t *conv_proj_w;
    const uint16_t *gru_w_ih_f;
    const uint16_t *gru_w_hh_f;
    const float *gru_b_ih_f;
    const float *gru_b_hh_f;
    const uint16_t *gru_w_ih_b;
    const uint16_t *gru_w_hh_b;
    const float *gru_b_ih_b;
    const float *gru_b_hh_b;
    const float *gru_norm_w;
    const uint16_t *out_proj_w;
    const float *norm2_w;
    const uint16_t *ffn_w13_w;
    const uint16_t *ffn_w2_w;
} EncLayerW;

typedef struct {
    const uint16_t *w13_w;
    const uint16_t *w2_w;
} ExpertW;

typedef struct {
    const uint16_t *film_proj_w;
    const float *film_proj_b;
    const float *init_slot_w;
    const uint16_t *init_h_proj_w;
    const float *init_h_proj_b;
    const uint16_t *slot_sel1_w;
    const float *slot_sel1_b;
    const uint16_t *slot_sel2_w;
    const float *slot_sel2_b;
    const float *norm1_w;
    const float *conv3_w;
    const float *conv3_b;
    const float *conv7_w;
    const float *conv7_b;
    const uint16_t *gru_w_ih;
    const uint16_t *gru_w_hh;
    const float *gru_b_ih;
    const float *gru_b_hh;
    const float *gru_norm_w;
    const uint16_t *out_proj_w;
    const float *norm2_w;
    ExpertW shared_exp;
    const uint16_t *router_w;
    ExpertW experts[MAX_EXPERTS];
} DecLayerW;

typedef struct {
    int text_vocab_size;
    int svg_vocab_size;
    int d_enc;
    int n_enc_layers;
    int d_enc_ff;
    int n_slots;
    int d_slot;
    int d_model;
    int n_dec_layers;
    int n_experts;
    int top_k;
    int d_ff_shared;
    int d_ff_exp;
    float eps;

    uint8_t *blob;
    size_t blob_size;

    const uint16_t *text_emb_w;
    EncLayerW enc[MAX_ENC_LAYERS];
    const float *enc_final_norm_w;
    const uint16_t *slot_gate_w;
    const float *slot_gate_b;
    const uint16_t *slot_val_w;
    const uint16_t *slot_proj_w;
    const float *slot_proj_b;
    const float *slot_norm_w;

    const uint16_t *svg_emb_w;
    DecLayerW dec[MAX_DEC_LAYERS];
    const float *final_norm_w;
    const uint16_t *final_film_w;
    const float *final_film_b;
    const uint16_t *final_slot_sel_w;
    const float *final_slot_sel_b;
    const float *lm_head_bias;
} Model;

static inline float f16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline float hsum256_ps(__m256 v) {
    __m128 vlow = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float dot_f16_f32(const uint16_t *w, const float *x, int cols) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int c = 0;
    for (; c <= cols - 16; c += 16) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c))), _mm256_loadu_ps(x + c), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + c + 8))), _mm256_loadu_ps(x + c + 8), a1);
    }
    float s = hsum256_ps(_mm256_add_ps(a0, a1));
    for (; c < cols; c++) s += f16_to_f32(w[c]) * x[c];
    return s;
}

/* 4-row unrolled AVX2 + F16C + FMA inner kernel for rows [r0, r1) */
static inline void matvec_f16_range(float *out, const uint16_t *W, const float *x,
                                    const float *bias, int r0, int r1, int cols) {
    int r = r0;
    for (; r <= r1 - 4; r += 4) {
        const uint16_t *w0 = W + (size_t)r * cols;
        const uint16_t *w1 = w0 + cols;
        const uint16_t *w2 = w1 + cols;
        const uint16_t *w3 = w2 + cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c <= cols - 16; c += 16) {
            __m256 x0 = _mm256_loadu_ps(x + c);
            __m256 x1 = _mm256_loadu_ps(x + c + 8);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c))), x0, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c))), x0, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c))), x0, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c))), x0, a3);
            a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w0 + c + 8))), x1, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w1 + c + 8))), x1, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w2 + c + 8))), x1, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w3 + c + 8))), x1, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; c < cols; c++) {
            float xc = x[c];
            s0 += f16_to_f32(w0[c]) * xc;
            s1 += f16_to_f32(w1[c]) * xc;
            s2 += f16_to_f32(w2[c]) * xc;
            s3 += f16_to_f32(w3[c]) * xc;
        }
        if (bias) {
            out[r]     = s0 + bias[r];
            out[r + 1] = s1 + bias[r + 1];
            out[r + 2] = s2 + bias[r + 2];
            out[r + 3] = s3 + bias[r + 3];
        } else {
            out[r]     = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
    }
    for (; r < r1; r++) {
        float s = dot_f16_f32(W + (size_t)r * cols, x, cols);
        out[r] = bias ? (s + bias[r]) : s;
    }
}

static void matvec_f16_seq(float *out, const uint16_t *W, const float *x, const float *bias, int rows, int cols) {
    matvec_f16_range(out, W, x, bias, 0, rows, cols);
}

static void rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    __m256 vss = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float ss = hsum256_ps(vss);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i <= n - 8; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i)));
    }
    for (; i < n; i++) out[i] = x[i] * inv * w[i];
}

static void ada_rms_norm(float *out, const float *x, const float *w, const float *g, const float *b, int n, float eps) {
    __m256 vss = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float ss = hsum256_ps(vss);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    __m256 vone = _mm256_set1_ps(1.0f);
    i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vn = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i));
        __m256 vg = _mm256_add_ps(vone, _mm256_loadu_ps(g + i));
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(vn, vg, _mm256_loadu_ps(b + i)));
    }
    for (; i < n; i++) out[i] = (x[i] * inv * w[i]) * (1.0f + g[i]) + b[i];
}

static void load_emb_row(float *out, const uint16_t *emb, int tok_id, int d) {
    const uint16_t *row = emb + (size_t)tok_id * d;
    int i = 0;
    for (; i <= d - 8; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(row + i))));
    }
    for (; i < d; i++) out[i] = f16_to_f32(row[i]);
}

/* ============================================================================
 * Lightweight JSON config & tensor manifest loader
 * ============================================================================ */
static char *read_entire_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = '\0';
    fclose(f);
    return buf;
}

static int parse_json_int(const char *json, const char *key, int def_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_val;
    return (int)strtol(p + 1, NULL, 10);
}

static float parse_json_float(const char *json, const char *key, float def_val) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return def_val;
    p = strchr(p + strlen(pat), ':');
    if (!p) return def_val;
    return strtof(p + 1, NULL);
}

static const void *find_tensor_ptr(const char *json, const uint8_t *blob, const char *name) {
    char pat[256];
    snprintf(pat, sizeof(pat), "\"name\": \"%s\"", name);
    const char *p = strstr(json, pat);
    if (!p) {
        snprintf(pat, sizeof(pat), "\"name\":\"%s\"", name);
        p = strstr(json, pat);
    }
    if (!p) {
        fprintf(stderr, "ERROR: Missing tensor in config.json: %s\n", name);
        exit(1);
    }
    const char *off_p = strstr(p, "\"offset\"");
    if (!off_p) {
        fprintf(stderr, "ERROR: Missing offset for tensor: %s\n", name);
        exit(1);
    }
    off_p = strchr(off_p, ':');
    size_t offset = (size_t)strtoull(off_p + 1, NULL, 10);
    return (const void *)(blob + offset);
}

static int load_model(Model *m, const char *cfg_path, const char *bin_path) {
    memset(m, 0, sizeof(*m));
    char *json = read_entire_file(cfg_path);
    if (!json) { fprintf(stderr, "Failed to read %s\n", cfg_path); return -1; }

    m->text_vocab_size = parse_json_int(json, "text_vocab_size", 8192);
    m->svg_vocab_size  = parse_json_int(json, "svg_vocab_size", 576);
    m->d_enc           = parse_json_int(json, "d_enc", 384);
    m->n_enc_layers    = parse_json_int(json, "n_enc_layers", 4);
    m->d_enc_ff        = parse_json_int(json, "d_enc_ff", 1024);
    m->n_slots         = parse_json_int(json, "n_slots", 8);
    m->d_slot          = parse_json_int(json, "d_slot", 384);
    m->d_model         = parse_json_int(json, "d_model", 384);
    m->n_dec_layers    = parse_json_int(json, "n_dec_layers", 8);
    m->n_experts       = parse_json_int(json, "n_experts", 8);
    m->top_k           = parse_json_int(json, "top_k", 2);
    m->d_ff_shared     = parse_json_int(json, "d_ff_shared", 256);
    m->d_ff_exp        = parse_json_int(json, "d_ff_exp", 256);
    m->eps             = parse_json_float(json, "eps", 1e-5f);

    FILE *bf = fopen(bin_path, "rb");
    if (!bf) { fprintf(stderr, "Failed to open %s\n", bin_path); free(json); return -1; }
    fseek(bf, 0, SEEK_END);
    m->blob_size = (size_t)ftell(bf);
    fseek(bf, 0, SEEK_SET);
    m->blob = (uint8_t *)aligned_alloc_32(m->blob_size + 64);
    if (!m->blob) { fclose(bf); free(json); return -1; }
    if (fread(m->blob, 1, m->blob_size, bf) != m->blob_size) {
        fprintf(stderr, "Short read on %s\n", bin_path);
        fclose(bf); free(json); return -1;
    }
    fclose(bf);

    m->text_emb_w = (const uint16_t *)find_tensor_ptr(json, m->blob, "prompt_encoder.text_emb.weight");

    char nm[192];
    for (int e = 0; e < m->n_enc_layers; e++) {
        EncLayerW *L = &m->enc[e];
        #define GET_ENC(field, suffix, type) \
            snprintf(nm, sizeof(nm), "prompt_encoder.layers.%d.%s", e, suffix); \
            L->field = (const type *)find_tensor_ptr(json, m->blob, nm)
        GET_ENC(norm1_w,      "norm1.weight",             float);
        GET_ENC(conv3_w,      "conv3.weight",             float);
        GET_ENC(conv3_b,      "conv3.bias",               float);
        GET_ENC(conv5_w,      "conv5.weight",             float);
        GET_ENC(conv5_b,      "conv5.bias",               float);
        GET_ENC(conv_proj_w,  "conv_proj.weight",         uint16_t);
        GET_ENC(gru_w_ih_f,   "gru.weight_ih_l0",         uint16_t);
        GET_ENC(gru_w_hh_f,   "gru.weight_hh_l0",         uint16_t);
        GET_ENC(gru_b_ih_f,   "gru.bias_ih_l0",           float);
        GET_ENC(gru_b_hh_f,   "gru.bias_hh_l0",           float);
        GET_ENC(gru_w_ih_b,   "gru.weight_ih_l0_reverse", uint16_t);
        GET_ENC(gru_w_hh_b,   "gru.weight_hh_l0_reverse", uint16_t);
        GET_ENC(gru_b_ih_b,   "gru.bias_ih_l0_reverse",   float);
        GET_ENC(gru_b_hh_b,   "gru.bias_hh_l0_reverse",   float);
        GET_ENC(gru_norm_w,   "gru_norm.weight",          float);
        GET_ENC(out_proj_w,   "out_proj.weight",          uint16_t);
        GET_ENC(norm2_w,      "norm2.weight",             float);
        GET_ENC(ffn_w13_w,    "ffn_w13.weight",           uint16_t);
        GET_ENC(ffn_w2_w,     "ffn_w2.weight",            uint16_t);
        #undef GET_ENC
    }

    m->enc_final_norm_w = (const float *)find_tensor_ptr(json, m->blob, "prompt_encoder.enc_final_norm.weight");
    m->slot_gate_w      = (const uint16_t *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_gate.weight");
    m->slot_gate_b      = (const float *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_gate.bias");
    m->slot_val_w       = (const uint16_t *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_val.weight");
    m->slot_proj_w      = (const uint16_t *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_proj_w");
    m->slot_proj_b      = (const float *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_proj_b");
    m->slot_norm_w      = (const float *)find_tensor_ptr(json, m->blob, "prompt_encoder.slot_norm.weight");

    m->svg_emb_w = (const uint16_t *)find_tensor_ptr(json, m->blob, "svg_emb.weight");

    for (int l = 0; l < m->n_dec_layers; l++) {
        DecLayerW *L = &m->dec[l];
        #define GET_DEC(field, suffix, type) \
            snprintf(nm, sizeof(nm), "layers.%d.%s", l, suffix); \
            L->field = (const type *)find_tensor_ptr(json, m->blob, nm)
        GET_DEC(film_proj_w,   "film_proj.weight",      uint16_t);
        GET_DEC(film_proj_b,   "film_proj.bias",        float);
        GET_DEC(init_slot_w,   "init_slot_w",           float);
        GET_DEC(init_h_proj_w, "init_h_proj.weight",    uint16_t);
        GET_DEC(init_h_proj_b, "init_h_proj.bias",      float);
        GET_DEC(slot_sel1_w,   "slot_sel1.weight",      uint16_t);
        GET_DEC(slot_sel1_b,   "slot_sel1.bias",        float);
        GET_DEC(slot_sel2_w,   "slot_sel2.weight",      uint16_t);
        GET_DEC(slot_sel2_b,   "slot_sel2.bias",        float);
        GET_DEC(norm1_w,       "norm1.weight",          float);
        GET_DEC(conv3_w,       "conv3.weight",          float);
        GET_DEC(conv3_b,       "conv3.bias",            float);
        GET_DEC(conv7_w,       "conv7.weight",          float);
        GET_DEC(conv7_b,       "conv7.bias",            float);
        GET_DEC(gru_w_ih,      "gru.weight_ih_l0",      uint16_t);
        GET_DEC(gru_w_hh,      "gru.weight_hh_l0",      uint16_t);
        GET_DEC(gru_b_ih,      "gru.bias_ih_l0",        float);
        GET_DEC(gru_b_hh,      "gru.bias_hh_l0",        float);
        GET_DEC(gru_norm_w,    "gru_norm.weight",       float);
        GET_DEC(out_proj_w,    "out_proj.weight",       uint16_t);
        GET_DEC(norm2_w,       "norm2.weight",          float);
        GET_DEC(shared_exp.w13_w, "shared_exp.w13.weight", uint16_t);
        GET_DEC(shared_exp.w2_w,  "shared_exp.w2.weight",  uint16_t);
        GET_DEC(router_w,      "router.weight",         uint16_t);
        #undef GET_DEC
        for (int e = 0; e < m->n_experts; e++) {
            snprintf(nm, sizeof(nm), "layers.%d.experts.%d.w13.weight", l, e);
            L->experts[e].w13_w = (const uint16_t *)find_tensor_ptr(json, m->blob, nm);
            snprintf(nm, sizeof(nm), "layers.%d.experts.%d.w2.weight", l, e);
            L->experts[e].w2_w  = (const uint16_t *)find_tensor_ptr(json, m->blob, nm);
        }
    }

    m->final_norm_w     = (const float *)find_tensor_ptr(json, m->blob, "final_norm.weight");
    m->final_film_w     = (const uint16_t *)find_tensor_ptr(json, m->blob, "final_film.weight");
    m->final_film_b     = (const float *)find_tensor_ptr(json, m->blob, "final_film.bias");
    m->final_slot_sel_w = (const uint16_t *)find_tensor_ptr(json, m->blob, "final_slot_sel.weight");
    m->final_slot_sel_b = (const float *)find_tensor_ptr(json, m->blob, "final_slot_sel.bias");
    m->lm_head_bias     = (const float *)find_tensor_ptr(json, m->blob, "lm_head_bias");

    free(json);
    return 0;
}

/* ============================================================================
 * Bidirectional Non-Attention Prompt Encoder -> K=8 Semantic Slots
 * ============================================================================ */
static void encode_prompt(const Model *m, const int *p_ids, int p_len,
                          float slots_out[MAX_SLOTS][MAX_D]) {
    if (p_len <= 0) p_len = 1;
    if (p_len > MAX_PROMPT_LEN) p_len = MAX_PROMPT_LEN;
    int D = m->d_enc;
    int DH = D / 2;
    int DFF = m->d_enc_ff;
    int K = m->n_slots;
    int DS = m->d_slot;

    static float H[MAX_PROMPT_LEN][MAX_D];
    static float U[MAX_PROMPT_LEN][MAX_D];
    static float U_in[MAX_PROMPT_LEN][MAX_D];
    static float G_out[MAX_PROMPT_LEN][MAX_D];

    for (int t = 0; t < p_len; t++) {
        int tid = p_ids[t];
        if (tid < 0 || tid >= m->text_vocab_size) tid = 0;
        load_emb_row(H[t], m->text_emb_w, tid, D);
    }

    for (int e = 0; e < m->n_enc_layers; e++) {
        const EncLayerW *L = &m->enc[e];
        for (int t = 0; t < p_len; t++) rms_norm(U[t], H[t], L->norm1_w, D, m->eps);

        #pragma omp parallel for schedule(static) if(p_len >= 8)
        for (int t = 0; t < p_len; t++) {
            float c_buf[MAX_D], cp_buf[MAX_D];
            for (int d = 0; d < D; d++) {
                const float *w3 = L->conv3_w + d * 3;
                const float *w5 = L->conv5_w + d * 5;
                float s3 = L->conv3_b[d];
                for (int k = 0; k < 3; k++) {
                    int idx = t + k - 1;
                    if (idx >= 0 && idx < p_len) s3 += U[idx][d] * w3[k];
                }
                float s5 = L->conv5_b[d];
                for (int k = 0; k < 5; k++) {
                    int idx = t + k - 2;
                    if (idx >= 0 && idx < p_len) s5 += U[idx][d] * w5[k];
                }
                c_buf[d] = silu_f(s3 + s5);
            }
            matvec_f16_seq(cp_buf, L->conv_proj_w, c_buf, NULL, D, D);
            for (int d = 0; d < D; d++) U_in[t][d] = U[t][d] + cp_buf[d];
        }

        /* Forward + Backward GRU */
        {
            float hf[MAX_D / 2], gi[3 * (MAX_D / 2)], gh[3 * (MAX_D / 2)];
            memset(hf, 0, (size_t)DH * sizeof(float));
            for (int t = 0; t < p_len; t++) {
                matvec_f16_seq(gi, L->gru_w_ih_f, U_in[t], L->gru_b_ih_f, 3 * DH, D);
                matvec_f16_seq(gh, L->gru_w_hh_f, hf, L->gru_b_hh_f, 3 * DH, DH);
                for (int i = 0; i < DH; i++) {
                    float r = sigmoid_f(gi[i] + gh[i]);
                    float z = sigmoid_f(gi[DH + i] + gh[DH + i]);
                    float n = tanhf(gi[2 * DH + i] + r * gh[2 * DH + i]);
                    hf[i] = (1.0f - z) * n + z * hf[i];
                    G_out[t][i] = hf[i];
                }
            }
            float hb[MAX_D / 2];
            memset(hb, 0, (size_t)DH * sizeof(float));
            for (int t = p_len - 1; t >= 0; t--) {
                matvec_f16_seq(gi, L->gru_w_ih_b, U_in[t], L->gru_b_ih_b, 3 * DH, D);
                matvec_f16_seq(gh, L->gru_w_hh_b, hb, L->gru_b_hh_b, 3 * DH, DH);
                for (int i = 0; i < DH; i++) {
                    float r = sigmoid_f(gi[i] + gh[i]);
                    float z = sigmoid_f(gi[DH + i] + gh[DH + i]);
                    float n = tanhf(gi[2 * DH + i] + r * gh[2 * DH + i]);
                    hb[i] = (1.0f - z) * n + z * hb[i];
                    G_out[t][DH + i] = hb[i];
                }
            }
        }

        #pragma omp parallel for schedule(static) if(p_len >= 8)
        for (int t = 0; t < p_len; t++) {
            float gn[MAX_D], op[MAX_D], u2[MAX_D];
            float f13[2 * MAX_DFF], fa[MAX_DFF], f2[MAX_D];
            rms_norm(gn, G_out[t], L->gru_norm_w, D, m->eps);
            matvec_f16_seq(op, L->out_proj_w, gn, NULL, D, D);
            for (int d = 0; d < D; d++) H[t][d] += op[d];

            rms_norm(u2, H[t], L->norm2_w, D, m->eps);
            matvec_f16_seq(f13, L->ffn_w13_w, u2, NULL, 2 * DFF, D);
            for (int i = 0; i < DFF; i++) fa[i] = silu_f(f13[i]) * f13[DFF + i];
            matvec_f16_seq(f2, L->ffn_w2_w, fa, NULL, D, DFF);
            for (int d = 0; d < D; d++) H[t][d] += f2[d];
        }
    }

    float slot_num[MAX_SLOTS][MAX_D];
    float slot_den[MAX_SLOTS];
    float g_max[MAX_D];
    memset(slot_num, 0, sizeof(slot_num));
    memset(slot_den, 0, sizeof(slot_den));
    for (int d = 0; d < D; d++) g_max[d] = -1e30f;

    for (int t = 0; t < p_len; t++) {
        float ht[MAX_D], gl[MAX_SLOTS], vt[MAX_D];
        rms_norm(ht, H[t], m->enc_final_norm_w, D, m->eps);
        for (int d = 0; d < D; d++) {
            if (ht[d] > g_max[d]) g_max[d] = ht[d];
        }
        matvec_f16_seq(gl, m->slot_gate_w, ht, m->slot_gate_b, K, D);
        matvec_f16_seq(vt, m->slot_val_w, ht, NULL, DS, D);
        for (int d = 0; d < DS; d++) vt[d] = silu_f(vt[d]);
        for (int k = 0; k < K; k++) {
            float gk = sigmoid_f(gl[k]);
            slot_den[k] += gk;
            for (int d = 0; d < DS; d++) slot_num[k][d] += gk * vt[d];
        }
    }

    int in_dim = DS + D;
    for (int k = 0; k < K; k++) {
        float cat_k[2 * MAX_D], raw_s[MAX_D];
        float inv_den = 1.0f / (slot_den[k] > 1e-5f ? slot_den[k] : 1e-5f);
        for (int d = 0; d < DS; d++) cat_k[d] = slot_num[k][d] * inv_den;
        for (int d = 0; d < D; d++)  cat_k[DS + d] = g_max[d];
        const uint16_t *wk = m->slot_proj_w + (size_t)k * (size_t)DS * (size_t)in_dim;
        const float *bk = m->slot_proj_b + (size_t)k * (size_t)DS;
        matvec_f16_seq(raw_s, wk, cat_k, bk, DS, in_dim);
        rms_norm(slots_out[k], raw_s, m->slot_norm_w, DS, m->eps);
    }
}

/* ============================================================================
 * Lightweight Syntactic AST Grammar FSM (guarantees 100% valid XML in GEN)
 * ============================================================================ */
typedef enum {
    ST_CANVAS = 0,
    ST_ELEM_START,
    ST_FILL_COL,
    ST_OPT_SW_OP_GEOM,
    ST_STROKE_COL,
    ST_OPT_CAP_OP_GEOM,
    ST_OPT_OP_GEOM,
    ST_GEOM_FIXED,
    ST_POLY_PT,
    ST_PATH_CMD,
    ST_PATH_ARG,
    ST_GRAD_SLOT,
    ST_GRAD_COORD,
    ST_GRAD_COL,
} AstPhase;

typedef struct {
    AstPhase phase;
    int elem;
    int need_coords;
    int next_is_y;
    int pts_done;
    int path_has_m;
    int path_cmds_done;
    int grad_cols_done;
    int shapes_done;
    int max_qx;
    int max_qy;
} AstFsm;

static void fsm_init(AstFsm *f) {
    memset(f, 0, sizeof(*f));
    f->phase = ST_CANVAS;
    f->max_qx = 128;
    f->max_qy = 128;
}

static void allow_range(uint8_t *mask, int lo, int hi_excl) {
    for (int i = lo; i < hi_excl; i++) mask[i] = 1;
}

static void fsm_allow_geom_first(const AstFsm *f, uint8_t *mask) {
    if (f->elem == TOK_PATH) mask[TOK_P_M] = 1;
    else allow_range(mask, X_BASE, X_BASE + f->max_qx + 1);
}

static void fsm_build_mask(const AstFsm *f, uint8_t *mask, int vocab_size) {
    memset(mask, 0, (size_t)vocab_size);
    switch (f->phase) {
        case ST_CANVAS: allow_range(mask, CANVAS_1_1, CANVAS_3_4 + 1); break;
        case ST_ELEM_START:
            allow_range(mask, TOK_RECT, TOK_GRAD_RAD + 1);
            if (f->shapes_done >= 1) mask[SVG_EOS] = 1;
            break;
        case ST_FILL_COL: allow_range(mask, COL_NONE, COL_END); break;
        case ST_OPT_SW_OP_GEOM:
            allow_range(mask, SW_BASE, SW_BASE + SW_COUNT);
            if (f->elem != TOK_LINE) {
                allow_range(mask, OP_BASE, OP_BASE + OP_COUNT);
                fsm_allow_geom_first(f, mask);
            }
            break;
        case ST_STROKE_COL: allow_range(mask, COL_NONE + 1, COL_END); break;
        case ST_OPT_CAP_OP_GEOM:
            mask[TOK_CAP_ROUND] = 1;
            allow_range(mask, OP_BASE, OP_BASE + OP_COUNT);
            fsm_allow_geom_first(f, mask);
            break;
        case ST_OPT_OP_GEOM:
            allow_range(mask, OP_BASE, OP_BASE + OP_COUNT);
            fsm_allow_geom_first(f, mask);
            break;
        case ST_GEOM_FIXED:
            if (f->next_is_y) allow_range(mask, Y_BASE, Y_BASE + f->max_qy + 1);
            else              allow_range(mask, X_BASE, X_BASE + f->max_qx + 1);
            break;
        case ST_POLY_PT:
            if (f->next_is_y) allow_range(mask, Y_BASE, Y_BASE + f->max_qy + 1);
            else {
                allow_range(mask, X_BASE, X_BASE + f->max_qx + 1);
                if (f->pts_done >= ((f->elem == TOK_POLY) ? 3 : 2)) {
                    allow_range(mask, TOK_RECT, TOK_PATH + 1);
                    mask[SVG_EOS] = 1;
                }
            }
            break;
        case ST_PATH_CMD:
            if (!f->path_has_m) mask[TOK_P_M] = 1;
            else {
                allow_range(mask, TOK_P_M, TOK_P_Z + 1);
                if (f->path_cmds_done >= 2) {
                    allow_range(mask, TOK_RECT, TOK_PATH + 1);
                    mask[SVG_EOS] = 1;
                }
            }
            break;
        case ST_PATH_ARG:
            if (f->next_is_y) allow_range(mask, Y_BASE, Y_BASE + f->max_qy + 1);
            else              allow_range(mask, X_BASE, X_BASE + f->max_qx + 1);
            break;
        case ST_GRAD_SLOT: allow_range(mask, GSLOT_BASE, GSLOT_BASE + GSLOT_COUNT); break;
        case ST_GRAD_COORD:
            if (f->next_is_y) allow_range(mask, Y_BASE, Y_BASE + f->max_qy + 1);
            else              allow_range(mask, X_BASE, X_BASE + f->max_qx + 1);
            break;
        case ST_GRAD_COL:
            allow_range(mask, COL_RGB_BASE, COL_END);
            if (f->grad_cols_done >= 2) {
                allow_range(mask, TOK_RECT, TOK_GRAD_RAD + 1);
                if (f->shapes_done >= 1) mask[SVG_EOS] = 1;
            }
            break;
    }
}

static void fsm_enter_elem(AstFsm *f, int tok) {
    f->elem = tok;
    f->pts_done = 0; f->path_has_m = 0; f->path_cmds_done = 0; f->grad_cols_done = 0;
    if (tok == TOK_GRAD_LIN || tok == TOK_GRAD_RAD) f->phase = ST_GRAD_SLOT;
    else if (tok == TOK_LINE) f->phase = ST_OPT_SW_OP_GEOM;
    else f->phase = ST_FILL_COL;
}

static void fsm_enter_geom_first(AstFsm *f) {
    if (f->elem == TOK_PATH) {
        f->path_has_m = 1; f->need_coords = 2; f->next_is_y = 0; f->phase = ST_PATH_ARG;
        return;
    }
    if (f->elem == TOK_RECT || f->elem == TOK_ELLIPSE || f->elem == TOK_LINE) {
        f->need_coords = 3; f->next_is_y = 1; f->phase = ST_GEOM_FIXED;
    } else if (f->elem == TOK_RRECT) {
        f->need_coords = 4; f->next_is_y = 1; f->phase = ST_GEOM_FIXED;
    } else if (f->elem == TOK_CIRCLE) {
        f->need_coords = 2; f->next_is_y = 1; f->phase = ST_GEOM_FIXED;
    } else if (f->elem == TOK_POLY || f->elem == TOK_PLINE) {
        f->next_is_y = 1; f->phase = ST_POLY_PT;
    }
}

static void fsm_advance(AstFsm *f, int tok) {
    switch (f->phase) {
        case ST_CANVAS:
            if (tok == CANVAS_5_3)      { f->max_qx = 128; f->max_qy = 77; }
            else if (tok == CANVAS_4_3) { f->max_qx = 128; f->max_qy = 96; }
            else if (tok == CANVAS_3_4) { f->max_qx = 96;  f->max_qy = 128; }
            else                        { f->max_qx = 128; f->max_qy = 128; }
            f->phase = ST_ELEM_START;
            break;
        case ST_ELEM_START: fsm_enter_elem(f, tok); break;
        case ST_FILL_COL: f->phase = ST_OPT_SW_OP_GEOM; break;
        case ST_OPT_SW_OP_GEOM:
            if (tok >= SW_BASE && tok < SW_BASE + SW_COUNT) f->phase = ST_STROKE_COL;
            else if (tok >= OP_BASE && tok < OP_BASE + OP_COUNT) {
                if (f->elem == TOK_PATH) f->phase = ST_PATH_CMD;
                else if (f->elem == TOK_POLY || f->elem == TOK_PLINE) { f->next_is_y = 0; f->phase = ST_POLY_PT; }
                else {
                    f->next_is_y = 0;
                    f->need_coords = (f->elem == TOK_RRECT) ? 5 : (f->elem == TOK_CIRCLE ? 3 : 4);
                    f->phase = ST_GEOM_FIXED;
                }
            } else fsm_enter_geom_first(f);
            break;
        case ST_STROKE_COL: f->phase = ST_OPT_CAP_OP_GEOM; break;
        case ST_OPT_CAP_OP_GEOM:
            if (tok == TOK_CAP_ROUND) f->phase = ST_OPT_OP_GEOM;
            else if (tok >= OP_BASE && tok < OP_BASE + OP_COUNT) {
                if (f->elem == TOK_PATH) f->phase = ST_PATH_CMD;
                else if (f->elem == TOK_POLY || f->elem == TOK_PLINE) { f->next_is_y = 0; f->phase = ST_POLY_PT; }
                else {
                    f->next_is_y = 0;
                    f->need_coords = (f->elem == TOK_RRECT) ? 5 : (f->elem == TOK_CIRCLE ? 3 : 4);
                    f->phase = ST_GEOM_FIXED;
                }
            } else fsm_enter_geom_first(f);
            break;
        case ST_OPT_OP_GEOM:
            if (tok >= OP_BASE && tok < OP_BASE + OP_COUNT) {
                if (f->elem == TOK_PATH) f->phase = ST_PATH_CMD;
                else if (f->elem == TOK_POLY || f->elem == TOK_PLINE) { f->next_is_y = 0; f->phase = ST_POLY_PT; }
                else {
                    f->next_is_y = 0;
                    f->need_coords = (f->elem == TOK_RRECT) ? 5 : (f->elem == TOK_CIRCLE ? 3 : 4);
                    f->phase = ST_GEOM_FIXED;
                }
            } else fsm_enter_geom_first(f);
            break;
        case ST_GEOM_FIXED:
            f->need_coords--;
            if (f->need_coords <= 0) { f->shapes_done++; f->phase = ST_ELEM_START; }
            else if ((f->elem == TOK_RRECT && f->need_coords == 1) ||
                     (f->elem == TOK_CIRCLE && f->need_coords == 1)) f->next_is_y = 0;
            else f->next_is_y = !f->next_is_y;
            break;
        case ST_POLY_PT:
            if (tok >= TOK_RECT && tok <= TOK_GRAD_RAD) { f->shapes_done++; fsm_enter_elem(f, tok); }
            else if (f->next_is_y) {
                f->pts_done++; f->next_is_y = 0;
                if (f->pts_done >= 32) { f->shapes_done++; f->phase = ST_ELEM_START; }
            } else f->next_is_y = 1;
            break;
        case ST_PATH_CMD:
            if (tok >= TOK_RECT && tok <= TOK_GRAD_RAD) { f->shapes_done++; fsm_enter_elem(f, tok); }
            else if (tok == TOK_P_Z) { f->path_cmds_done++; f->phase = ST_PATH_CMD; }
            else {
                if (tok == TOK_P_M) f->path_has_m = 1;
                f->need_coords = (tok == TOK_P_C) ? 6 : (tok == TOK_P_Q ? 4 : 2);
                f->next_is_y = 0; f->phase = ST_PATH_ARG;
            }
            break;
        case ST_PATH_ARG:
            f->need_coords--;
            if (f->need_coords <= 0) { f->path_cmds_done++; f->phase = ST_PATH_CMD; }
            else f->next_is_y = !f->next_is_y;
            break;
        case ST_GRAD_SLOT:
            f->need_coords = (f->elem == TOK_GRAD_LIN) ? 4 : 3;
            f->next_is_y = 0; f->phase = ST_GRAD_COORD;
            break;
        case ST_GRAD_COORD:
            f->need_coords--;
            if (f->need_coords <= 0) { f->grad_cols_done = 0; f->phase = ST_GRAD_COL; }
            else if (f->elem == TOK_GRAD_RAD && f->need_coords == 1) f->next_is_y = 0;
            else f->next_is_y = !f->next_is_y;
            break;
        case ST_GRAD_COL:
            if (tok >= TOK_RECT && tok <= TOK_GRAD_RAD) fsm_enter_elem(f, tok);
            else { f->grad_cols_done++; if (f->grad_cols_done >= 3) f->phase = ST_ELEM_START; }
            break;
    }
}

/* ============================================================================
 * Sampling
 * ============================================================================ */
static inline uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0) x = 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return x;
}

static inline float rand_u01(uint32_t *state) {
    return (float)(xorshift32(state) >> 8) * (1.0f / 16777216.0f);
}

typedef struct { float p; int id; } ProbIdx;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->p;
    float pb = ((const ProbIdx *)b)->p;
    return (pb > pa) - (pb < pa);
}

static int sample_token(const float *logits, const uint8_t *allow_mask, int V,
                        float temp, float top_p, uint32_t *rng_state) {
    if (temp <= 0.05f) {
        int best_id = SVG_EOS;
        float best_v = -1e30f;
        for (int i = 0; i < V; i++) {
            if (allow_mask && !allow_mask[i]) continue;
            if (logits[i] > best_v) { best_v = logits[i]; best_id = i; }
        }
        return best_id;
    }
    float max_l = -1e30f;
    for (int i = 0; i < V; i++) {
        if (allow_mask && !allow_mask[i]) continue;
        if (logits[i] > max_l) max_l = logits[i];
    }
    ProbIdx items[MAX_SVG_VOCAB];
    int cnt = 0;
    float sum = 0.0f;
    float inv_t = 1.0f / temp;
    for (int i = 0; i < V; i++) {
        if (allow_mask && !allow_mask[i]) continue;
        float p = expf((logits[i] - max_l) * inv_t);
        items[cnt].p = p; items[cnt].id = i;
        sum += p; cnt++;
    }
    if (cnt == 0 || sum <= 0.0f) return SVG_EOS;
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < cnt; i++) items[i].p *= inv_sum;
    qsort(items, (size_t)cnt, sizeof(ProbIdx), cmp_prob_desc);

    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < cnt; i++) {
        cum += items[i].p; keep = i + 1;
        if (cum >= top_p) break;
    }
    float r = rand_u01(rng_state) * cum;
    float acc = 0.0f;
    for (int i = 0; i < keep; i++) {
        acc += items[i].p;
        if (r <= acc) return items[i].id;
    }
    return items[0].id;
}

/* ============================================================================
 * RunState + Lock-Free Atomic Spin-Barrier Pool (Zero OS Barrier Overhead!)
 * ============================================================================ */
typedef struct {
    float slots[MAX_SLOTS][MAX_D];
    float P_dec[MAX_DEC_LAYERS][MAX_SLOTS][4 * MAX_D];
    float P_final[MAX_SLOTS][2 * MAX_D];
    float h_gru[MAX_DEC_LAYERS][MAX_D];
    float h_next[MAX_D];
    float conv_buf[MAX_DEC_LAYERS][MAX_D][CONV_LONG_K];

    float x[MAX_D];
    float u[MAX_D];
    float u_conv[MAX_D];
    float gn[MAX_D];
    float u2[MAX_D];
    float sha[MAX_DFF];
    float e0_a[MAX_DFF];
    float e1_a[MAX_DFF];
    float x_out[MAX_D];
    float logits[MAX_SVG_VOCAB];
    float film_tmp[2 * MAX_D];
    int e_idx0, e_idx1;
    float e_w0, e_w1;
} RunState;

static inline void blend_film(float *film_out, const float P[][4 * MAX_D], int off,
                              const float *bias, const float *alpha, int K, int n_out) {
    memcpy(film_out, bias, (size_t)n_out * sizeof(float));
    for (int k = 0; k < K; k++) {
        __m256 va = _mm256_set1_ps(alpha[k]);
        const float *pk = P[k] + off;
        int i = 0;
        for (; i <= n_out - 8; i += 8) {
            _mm256_storeu_ps(film_out + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(pk + i), _mm256_loadu_ps(film_out + i)));
        }
        for (; i < n_out; i++) film_out[i] += alpha[k] * pk[i];
    }
}

static inline void blend_film_final(float *film_out, const float P[][2 * MAX_D],
                                    const float *bias, const float *alpha, int K, int n_out) {
    memcpy(film_out, bias, (size_t)n_out * sizeof(float));
    for (int k = 0; k < K; k++) {
        __m256 va = _mm256_set1_ps(alpha[k]);
        const float *pk = P[k];
        int i = 0;
        for (; i <= n_out - 8; i += 8) {
            _mm256_storeu_ps(film_out + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(pk + i), _mm256_loadu_ps(film_out + i)));
        }
        for (; i < n_out; i++) film_out[i] += alpha[k] * pk[i];
    }
}

/* Fused per-thread work phases (ONLY 4 dispatches per layer + 1 lm_head!) */
typedef enum {
    JOB_NONE = 0,
    JOB_GRU_STEP,
    JOB_OUT_PROJ,
    JOB_MOE_W13,
    JOB_MOE_W2_ADD,
    JOB_LM_HEAD,
    JOB_QUIT,
} JobKind;

typedef struct {
    const Model *m;
    RunState *st;
    int n_threads;
    volatile int job_kind;
    volatile int layer_idx;
    volatile int job_gen;
    volatile int workers_done;
#ifdef _WIN32
    HANDLE threads[MAX_THREADS];
    HANDLE wake_ev;
#endif
} SpinPool;

static SpinPool g_pool;

static void execute_job_slice(const Model *m, RunState *st, int job, int l, int tid, int nth) {
    int D = m->d_model;
    if (job == JOB_GRU_STEP) {
        /* Fused GRU: each thread computes rows [i0, i1) of r, z, n and h_next[i] in ONE pass! */
        const DecLayerW *L = &m->dec[l];
        int chunk = (D + nth - 1) / nth;
        int i0 = tid * chunk;
        int i1 = i0 + chunk;
        if (i1 > D) i1 = D;
        const float *u = st->u_conv;
        const float *hp = st->h_gru[l];
        const uint16_t *wih_r = L->gru_w_ih;
        const uint16_t *wih_z = L->gru_w_ih + (size_t)D * D;
        const uint16_t *wih_n = L->gru_w_ih + (size_t)(2 * D) * D;
        const uint16_t *whh_r = L->gru_w_hh;
        const uint16_t *whh_z = L->gru_w_hh + (size_t)D * D;
        const uint16_t *whh_n = L->gru_w_hh + (size_t)(2 * D) * D;
        for (int i = i0; i < i1; i++) {
            float gi_r = dot_f16_f32(wih_r + (size_t)i * D, u, D) + L->gru_b_ih[i];
            float gh_r = dot_f16_f32(whh_r + (size_t)i * D, hp, D) + L->gru_b_hh[i];
            float gi_z = dot_f16_f32(wih_z + (size_t)i * D, u, D) + L->gru_b_ih[D + i];
            float gh_z = dot_f16_f32(whh_z + (size_t)i * D, hp, D) + L->gru_b_hh[D + i];
            float gi_n = dot_f16_f32(wih_n + (size_t)i * D, u, D) + L->gru_b_ih[2 * D + i];
            float gh_n = dot_f16_f32(whh_n + (size_t)i * D, hp, D) + L->gru_b_hh[2 * D + i];
            float r = sigmoid_f(gi_r + gh_r);
            float z = sigmoid_f(gi_z + gh_z);
            float n = tanhf(gi_n + r * gh_n);
            st->h_next[i] = (1.0f - z) * n + z * hp[i];
        }
    } else if (job == JOB_OUT_PROJ) {
        const DecLayerW *L = &m->dec[l];
        int chunk = ((D + nth - 1) / nth + 3) & ~3;
        int r0 = tid * chunk;
        int r1 = r0 + chunk;
        if (r0 < D) {
            if (r1 > D) r1 = D;
            float tmp[MAX_D];
            matvec_f16_range(tmp, L->out_proj_w, st->gn, NULL, r0, r1, D);
            for (int i = r0; i < r1; i++) st->x[i] += tmp[i];
        }
    } else if (job == JOB_MOE_W13) {
        /* Fused Shared + Top-2 w13 + SiLU*gate across threads! */
        const DecLayerW *L = &m->dec[l];
        int DSH = m->d_ff_shared;
        int DEX = m->d_ff_exp;
        int total_rows = DSH + 2 * DEX;
        int chunk = (total_rows + nth - 1) / nth;
        int idx0 = tid * chunk;
        int idx1 = idx0 + chunk;
        if (idx1 > total_rows) idx1 = total_rows;
        const float *u2 = st->u2;
        const uint16_t *wsh = L->shared_exp.w13_w;
        const uint16_t *we0 = L->experts[st->e_idx0].w13_w;
        const uint16_t *we1 = L->experts[st->e_idx1].w13_w;
        for (int idx = idx0; idx < idx1; idx++) {
            if (idx < DSH) {
                float g1 = dot_f16_f32(wsh + (size_t)idx * D, u2, D);
                float g3 = dot_f16_f32(wsh + (size_t)(DSH + idx) * D, u2, D);
                st->sha[idx] = silu_f(g1) * g3;
            } else if (idx < DSH + DEX) {
                int j = idx - DSH;
                float g1 = dot_f16_f32(we0 + (size_t)j * D, u2, D);
                float g3 = dot_f16_f32(we0 + (size_t)(DEX + j) * D, u2, D);
                st->e0_a[j] = silu_f(g1) * g3;
            } else {
                int j = idx - DSH - DEX;
                float g1 = dot_f16_f32(we1 + (size_t)j * D, u2, D);
                float g3 = dot_f16_f32(we1 + (size_t)(DEX + j) * D, u2, D);
                st->e1_a[j] = silu_f(g1) * g3;
            }
        }
    } else if (job == JOB_MOE_W2_ADD) {
        /* Fused Shared + Top-2 w2 + weighted residual add straight into x[r]! */
        const DecLayerW *L = &m->dec[l];
        int DSH = m->d_ff_shared;
        int DEX = m->d_ff_exp;
        int chunk = (D + nth - 1) / nth;
        int r0 = tid * chunk;
        int r1 = r0 + chunk;
        if (r1 > D) r1 = D;
        const uint16_t *wsh = L->shared_exp.w2_w;
        const uint16_t *we0 = L->experts[st->e_idx0].w2_w;
        const uint16_t *we1 = L->experts[st->e_idx1].w2_w;
        float w0 = st->e_w0, w1 = st->e_w1;
        for (int r = r0; r < r1; r++) {
            float y_sh = dot_f16_f32(wsh + (size_t)r * DSH, st->sha, DSH);
            float y_e0 = dot_f16_f32(we0 + (size_t)r * DEX, st->e0_a, DEX);
            float y_e1 = dot_f16_f32(we1 + (size_t)r * DEX, st->e1_a, DEX);
            st->x[r] += y_sh + w0 * y_e0 + w1 * y_e1;
        }
    } else if (job == JOB_LM_HEAD) {
        int V = m->svg_vocab_size;
        int chunk = ((V + nth - 1) / nth + 3) & ~3;
        int r0 = tid * chunk;
        int r1 = r0 + chunk;
        if (r0 < V) {
            if (r1 > V) r1 = V;
            matvec_f16_range(st->logits, m->svg_emb_w, st->x_out, m->lm_head_bias, r0, r1, D);
        }
    }
}

#ifdef _WIN32
static volatile int g_active_spin = 0;

static unsigned __stdcall pool_worker_fn(void *arg) {
    int tid = (int)(intptr_t)arg;
    int last_gen = 0;
    for (;;) {
        int gen = __atomic_load_n(&g_pool.job_gen, __ATOMIC_ACQUIRE);
        if (gen == last_gen) {
            if (__atomic_load_n(&g_active_spin, __ATOMIC_RELAXED)) {
                _mm_pause();
                continue;
            }
            WaitForSingleObject(g_pool.wake_ev, 5);
            continue;
        }
        last_gen = gen;
        int kind = g_pool.job_kind;
        if (kind == JOB_QUIT) break;
        execute_job_slice(g_pool.m, g_pool.st, kind, g_pool.layer_idx, tid, g_pool.n_threads);
        __atomic_fetch_add(&g_pool.workers_done, 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static void pool_init(const Model *m, RunState *st, int n_threads) {
    memset(&g_pool, 0, sizeof(g_pool));
    g_pool.m = m;
    g_pool.st = st;
    g_pool.n_threads = n_threads;
    if (n_threads <= 1) return;
    g_pool.wake_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
    for (int t = 1; t < n_threads; t++) {
        g_pool.threads[t] = (HANDLE)_beginthreadex(NULL, 0, pool_worker_fn, (void *)(intptr_t)t, 0, NULL);
    }
}

static void pool_begin_burst(void) {
    if (g_pool.n_threads <= 1) return;
    __atomic_store_n(&g_active_spin, 1, __ATOMIC_RELEASE);
    SetEvent(g_pool.wake_ev);
}

static void pool_end_burst(void) {
    if (g_pool.n_threads <= 1) return;
    __atomic_store_n(&g_active_spin, 0, __ATOMIC_RELEASE);
    ResetEvent(g_pool.wake_ev);
}

static inline void pool_dispatch(int kind, int layer_idx) {
    if (g_pool.n_threads <= 1) {
        execute_job_slice(g_pool.m, g_pool.st, kind, layer_idx, 0, 1);
        return;
    }
    g_pool.job_kind = kind;
    g_pool.layer_idx = layer_idx;
    __atomic_store_n(&g_pool.workers_done, 0, __ATOMIC_RELAXED);
    __atomic_fetch_add(&g_pool.job_gen, 1, __ATOMIC_RELEASE);
    /* Main thread does slice 0! */
    execute_job_slice(g_pool.m, g_pool.st, kind, layer_idx, 0, g_pool.n_threads);
    int need = g_pool.n_threads - 1;
    while (__atomic_load_n(&g_pool.workers_done, __ATOMIC_ACQUIRE) < need) {
        _mm_pause();
    }
}

static void pool_shutdown(void) {
    if (g_pool.n_threads <= 1) return;
    g_pool.job_kind = JOB_QUIT;
    __atomic_store_n(&g_active_spin, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_pool.job_gen, 1, __ATOMIC_RELEASE);
    SetEvent(g_pool.wake_ev);
    for (int t = 1; t < g_pool.n_threads; t++) {
        if (g_pool.threads[t]) {
            WaitForSingleObject(g_pool.threads[t], INFINITE);
            CloseHandle(g_pool.threads[t]);
        }
    }
    CloseHandle(g_pool.wake_ev);
}
#else
static void pool_init(const Model *m, RunState *st, int n_threads) {
    g_pool.m = m; g_pool.st = st; g_pool.n_threads = n_threads;
}
static void pool_begin_burst(void) {}
static void pool_end_burst(void) {}
static inline void pool_dispatch(int kind, int layer_idx) {
    int nth = g_pool.n_threads;
    #pragma omp parallel num_threads(nth)
    {
        execute_job_slice(g_pool.m, g_pool.st, kind, layer_idx, omp_get_thread_num(), omp_get_num_threads());
    }
}
static void pool_shutdown(void) {}
#endif

static void precompute_prompt_state(const Model *m, const int *p_ids, int p_len, RunState *st) {
    encode_prompt(m, p_ids, p_len, st->slots);

    int D = m->d_model;
    int DS = m->d_slot;
    int K = m->n_slots;
    int NL = m->n_dec_layers;

    memset(st->conv_buf, 0, sizeof(st->conv_buf));

    for (int l = 0; l < NL; l++) {
        const DecLayerW *L = &m->dec[l];
        for (int k = 0; k < K; k++) {
            matvec_f16_seq(st->P_dec[l][k], L->film_proj_w, st->slots[k], NULL, 4 * D, DS);
        }
        float mix[MAX_D];
        memset(mix, 0, (size_t)DS * sizeof(float));
        for (int k = 0; k < K; k++) {
            float iw = sigmoid_f(L->init_slot_w[k]) * 0.25f;
            for (int d = 0; d < DS; d++) mix[d] += iw * st->slots[k][d];
        }
        float hraw[MAX_D];
        matvec_f16_seq(hraw, L->init_h_proj_w, mix, L->init_h_proj_b, D, DS);
        for (int d = 0; d < D; d++) st->h_gru[l][d] = tanhf(hraw[d]);
    }

    for (int k = 0; k < K; k++) {
        matvec_f16_seq(st->P_final[k], m->final_film_w, st->slots[k], NULL, 2 * D, DS);
    }
}

static void decoder_step(const Model *m, RunState *st, int cur_tok) {
    int D = m->d_model;
    int K = m->n_slots;
    int NL = m->n_dec_layers;
    int E = m->n_experts;

    load_emb_row(st->x, m->svg_emb_w, cur_tok, D);

    for (int l = 0; l < NL; l++) {
        const DecLayerW *L = &m->dec[l];

        /* Hyper-FiLM 1 + Dual-Scale Causal Conv (k=3, k=7) */
        float a1[MAX_SLOTS];
        matvec_f16_seq(a1, L->slot_sel1_w, st->x, L->slot_sel1_b, K, D);
        for (int k = 0; k < K; k++) a1[k] = sigmoid_f(a1[k]) * 0.25f;
        blend_film(st->film_tmp, st->P_dec[l], 0, L->film_proj_b, a1, K, 2 * D);
        ada_rms_norm(st->u, st->x, L->norm1_w, st->film_tmp, st->film_tmp + D, D, m->eps);

        for (int d = 0; d < D; d++) {
            float *cb = st->conv_buf[l][d];
            cb[0] = cb[1]; cb[1] = cb[2]; cb[2] = cb[3];
            cb[3] = cb[4]; cb[4] = cb[5]; cb[5] = cb[6];
            cb[6] = st->u[d];
            const float *w3 = L->conv3_w + d * 3;
            const float *w7 = L->conv7_w + d * 7;
            float c3 = L->conv3_b[d] + cb[4]*w3[0] + cb[5]*w3[1] + cb[6]*w3[2];
            float c7 = L->conv7_b[d] + cb[0]*w7[0] + cb[1]*w7[1] + cb[2]*w7[2]
                     + cb[3]*w7[3] + cb[4]*w7[4] + cb[5]*w7[5] + cb[6]*w7[6];
            st->u_conv[d] = st->u[d] + silu_f(c3 + c7);
        }

        /* Dispatch 1: Fused GRU step */
        pool_dispatch(JOB_GRU_STEP, l);
        memcpy(st->h_gru[l], st->h_next, (size_t)D * sizeof(float));
        rms_norm(st->gn, st->h_gru[l], L->gru_norm_w, D, m->eps);

        /* Dispatch 2: out_proj + residual add into x */
        pool_dispatch(JOB_OUT_PROJ, l);

        /* Hyper-FiLM 2 + Sigmoid Top-2 MoE Router */
        float a2[MAX_SLOTS];
        matvec_f16_seq(a2, L->slot_sel2_w, st->x, L->slot_sel2_b, K, D);
        for (int k = 0; k < K; k++) a2[k] = sigmoid_f(a2[k]) * 0.25f;
        blend_film(st->film_tmp, st->P_dec[l], 2 * D, L->film_proj_b + 2 * D, a2, K, 2 * D);
        ada_rms_norm(st->u2, st->x, L->norm2_w, st->film_tmp, st->film_tmp + D, D, m->eps);

        float r_raw[MAX_EXPERTS];
        matvec_f16_seq(r_raw, L->router_w, st->u2, NULL, E, D);
        int b0 = 0, b1 = 1;
        float v0 = -1e30f, v1 = -1e30f;
        for (int e = 0; e < E; e++) {
            float s = sigmoid_f(r_raw[e]);
            if (s > v0) { v1 = v0; b1 = b0; v0 = s; b0 = e; }
            else if (s > v1) { v1 = s; b1 = e; }
        }
        float wsum = v0 + v1;
        if (wsum < 1e-6f) wsum = 1e-6f;
        st->e_idx0 = b0; st->e_idx1 = b1;
        st->e_w0 = v0 / wsum; st->e_w1 = v1 / wsum;

        /* Dispatch 3: Fused Shared + Top-2 w13 + SiLU */
        pool_dispatch(JOB_MOE_W13, l);

        /* Dispatch 4: Fused Shared + Top-2 w2 + weighted residual add into x */
        pool_dispatch(JOB_MOE_W2_ADD, l);
    }

    /* Final Hyper-FiLM + Norm + LM Head */
    float af[MAX_SLOTS];
    matvec_f16_seq(af, m->final_slot_sel_w, st->x, m->final_slot_sel_b, K, D);
    for (int k = 0; k < K; k++) af[k] = sigmoid_f(af[k]) * 0.25f;
    blend_film_final(st->film_tmp, st->P_final, m->final_film_b, af, K, 2 * D);
    ada_rms_norm(st->x_out, st->x, m->final_norm_w, st->film_tmp, st->film_tmp + D, D, m->eps);

    pool_dispatch(JOB_LM_HEAD, 0);
}

static void handle_check(const Model *m, RunState *st, const int *p_ids, int p_len) {
    precompute_prompt_state(m, p_ids, p_len, st);
    pool_begin_burst();
    decoder_step(m, st, SVG_BOS);
    pool_end_burst();

    int V = m->svg_vocab_size;
    int top_i[5] = {0, 0, 0, 0, 0};
    float top_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    for (int i = 0; i < V; i++) {
        float v = st->logits[i];
        for (int k = 0; k < 5; k++) {
            if (v > top_v[k]) {
                for (int j = 4; j > k; j--) { top_v[j] = top_v[j - 1]; top_i[j] = top_i[j - 1]; }
                top_v[k] = v; top_i[k] = i;
                break;
            }
        }
    }
    printf("CHECK_OK %d:%.5f %d:%.5f %d:%.5f %d:%.5f %d:%.5f | S0=%.6f,%.6f,%.6f,%.6f | S7=%.6f,%.6f,%.6f,%.6f\n",
           top_i[0], top_v[0], top_i[1], top_v[1], top_i[2], top_v[2], top_i[3], top_v[3], top_i[4], top_v[4],
           st->slots[0][0], st->slots[0][1], st->slots[0][2], st->slots[0][3],
           st->slots[7][0], st->slots[7][1], st->slots[7][2], st->slots[7][3]);
    fflush(stdout);
}

static void handle_gen(const Model *m, RunState *st, const int *p_ids, int p_len,
                       float temp, int max_tokens, uint32_t seed, float top_p, int use_grammar) {
    if (max_tokens > 512) max_tokens = 512;
    if (max_tokens < 16) max_tokens = 16;

    precompute_prompt_state(m, p_ids, p_len, st);

    static int gen_ids[520];
    static uint8_t allow_mask[MAX_SVG_VOCAB];
    AstFsm fsm;
    fsm_init(&fsm);

    int n_gen = 0;
    int cur_tok = SVG_BOS;
    uint32_t rng = seed ? seed : 1337u;

    pool_begin_burst();
    for (int step = 0; step < max_tokens; step++) {
        decoder_step(m, st, cur_tok);

        /* Soft 6-gram loop breaker: discourage verbatim repeating path/shape loops without altering valid distinct shapes */
        if (n_gen >= 5) {
            for (int p = 0; p <= n_gen - 6; p++) {
                if (gen_ids[p]     == gen_ids[n_gen - 5] &&
                    gen_ids[p + 1] == gen_ids[n_gen - 4] &&
                    gen_ids[p + 2] == gen_ids[n_gen - 3] &&
                    gen_ids[p + 3] == gen_ids[n_gen - 2] &&
                    gen_ids[p + 4] == gen_ids[n_gen - 1]) {
                    int rep_tok = gen_ids[p + 5];
                    if (rep_tok >= 0 && rep_tok < m->svg_vocab_size) {
                        st->logits[rep_tok] -= 6.0f;
                    }
                }
            }
        }

        const uint8_t *mask_ptr = NULL;
        if (use_grammar) {
            fsm_build_mask(&fsm, allow_mask, m->svg_vocab_size);
            mask_ptr = allow_mask;
        } else {
            memset(allow_mask, 1, (size_t)m->svg_vocab_size);
            allow_mask[SVG_PAD] = 0;
            allow_mask[SVG_BOS] = 0;
            mask_ptr = allow_mask;
        }
        int nxt = sample_token(st->logits, mask_ptr, m->svg_vocab_size, temp, top_p, &rng);
        if (nxt == SVG_EOS) break;
        gen_ids[n_gen++] = nxt;
        if (use_grammar) fsm_advance(&fsm, nxt);
        cur_tok = nxt;
    }
    pool_end_burst();

    printf("OK %d", n_gen);
    for (int i = 0; i < n_gen; i++) printf(" %d", gen_ids[i]);
    printf("\n");
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <config.json> <weights.fp16.bin> [num_threads]\n", argv[0]);
        return 1;
    }

    int n_procs = omp_get_num_procs();
    int n_threads = (argc >= 4) ? atoi(argv[3]) : (n_procs >= 8 ? 6 : (n_procs >= 4 ? 4 : n_procs));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    omp_set_num_threads(n_threads);

    Model *m = (Model *)calloc(1, sizeof(Model));
    RunState *st = (RunState *)aligned_alloc_32(sizeof(RunState));
    if (!m || !st) { fprintf(stderr, "OOM\n"); return 1; }

    if (load_model(m, argv[1], argv[2]) != 0) return 1;
    pool_init(m, st, n_threads);

    printf("READY\n");
    fflush(stdout);

    static char line[16384];
    int p_ids[MAX_PROMPT_LEN];
    while (fgets(line, sizeof(line), stdin)) {
        if (strncmp(line, "QUIT", 4) == 0) break;
        if (strncmp(line, "CHECK", 5) == 0) {
            char *p = line + 5;
            int plen = (int)strtol(p, &p, 10);
            if (plen > MAX_PROMPT_LEN) plen = MAX_PROMPT_LEN;
            for (int i = 0; i < plen; i++) p_ids[i] = (int)strtol(p, &p, 10);
            handle_check(m, st, p_ids, plen);
        } else if (strncmp(line, "GEN", 3) == 0) {
            char *p = line + 3;
            float temp = strtof(p, &p);
            int max_toks = (int)strtol(p, &p, 10);
            uint32_t seed = (uint32_t)strtoul(p, &p, 10);
            float top_p = strtof(p, &p);
            int plen = (int)strtol(p, &p, 10);
            if (plen > MAX_PROMPT_LEN) plen = MAX_PROMPT_LEN;
            for (int i = 0; i < plen; i++) p_ids[i] = (int)strtol(p, &p, 10);
            handle_gen(m, st, p_ids, plen, temp, max_toks, seed, top_p, 1);
        }
    }

    pool_shutdown();
    aligned_free_32(st);
    aligned_free_32(m->blob);
    free(m);
    return 0;
}
