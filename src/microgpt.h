#ifndef MICROGPT_H
#define MICROGPT_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  static inline double now_s(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
  }
#else
  #include <time.h>
  #include <dirent.h>
  static inline double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
  }
#endif

#ifdef _WIN32
  #include <malloc.h>
  #define MG_ALIGNED_ALLOC(a, n) _aligned_malloc((n), (a))
  #define MG_ALIGNED_FREE(p)     _aligned_free(p)
#else
  #define MG_ALIGNED_ALLOC(a, n) aligned_alloc((a), (n))
  #define MG_ALIGNED_FREE(p)     free(p)
#endif

/* ---- SIMD platform detection ---- */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  #define MG_SIMD_AVX2 1
  #define MG_SIMD_NAME "AVX2"
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define MG_SIMD_NEON 1
  #define MG_SIMD_NAME "NEON"
#else
  #error "microGPT-C requires x86-64 (AVX2) or AArch64 (NEON)"
#endif

#ifdef MG_SIMD_AVX2
  #include <immintrin.h>
#else
  #include <arm_neon.h>
#endif

/* ---- Model constants ---- */
#define N_EMBD 16
#define N_HEAD 4
#define N_LAYER 31
#define BLOCK_SIZE 512
#define HEAD_DIM (N_EMBD / N_HEAD)
#define MLP_DIM (4 * N_EMBD)

#define MAX_DOCS 85000
#define MAX_DOC_LEN 512
#define MAX_CHARS 128

#define LM_PAD_MAX ((((MAX_CHARS + 1) + 3) / 4) * 4)
#define ATTN_SCALE (0.5f)

#define MG_MODE_CPU 0
#define MG_MODE_GPU 1

#define WEIGHT_FILE ".weight"

#ifdef MG_USE_HIP
  #define MG_GPU_NAME "HIP/ROCm"
#else
  #define MG_GPU_NAME "GPU (not compiled in)"
#endif

/* ---- Structs ---- */
typedef struct {
  float x_embed[N_EMBD];
  float rms_scale_init;
  float x_in[N_LAYER][N_EMBD];
  float xn_attn[N_LAYER][N_EMBD];
  float rms_scale_attn[N_LAYER];
  float q[N_LAYER][N_EMBD];
  float aw[N_LAYER][N_HEAD][BLOCK_SIZE];
  float attn_out[N_LAYER][N_EMBD];
  float x_mid[N_LAYER][N_EMBD];
  float xn_mlp[N_LAYER][N_EMBD];
  float rms_scale_mlp[N_LAYER];
  float mlp_pre[N_LAYER][MLP_DIM];
  float mlp_post[N_LAYER][MLP_DIM];
  float x_out[N_EMBD];
} PosActs;

typedef struct {
  float xin[N_EMBD];
  float q[N_EMBD];
  float k[N_EMBD];
  float v[N_EMBD];
} PreTok;

/* ---- Globals: data/tokenizer ---- */
extern char docs[MAX_DOCS][MAX_DOC_LEN];
extern int num_docs;
extern char uchars_arr[MAX_CHARS];
extern int vocab_size, BOS, num_uchars;

/* ---- Globals: model weights ---- */
extern float *wte, *d_wte;
extern float *wpe, *d_wpe;
extern float *lm_head, *d_lm_head;

extern float *attn_wq[N_LAYER], *d_attn_wq[N_LAYER];
extern float *attn_wk[N_LAYER], *d_attn_wk[N_LAYER];
extern float *attn_wv[N_LAYER], *d_attn_wv[N_LAYER];
extern float *attn_wo[N_LAYER], *d_attn_wo[N_LAYER];
extern float *mlp_fc1[N_LAYER], *d_mlp_fc1[N_LAYER];
extern float *mlp_fc2[N_LAYER], *d_mlp_fc2[N_LAYER];

extern float *adam_m_wte, *adam_v_wte;
extern float *adam_m_wpe, *adam_v_wpe;
extern float *adam_m_lm, *adam_v_lm;
extern float *adam_m_wq[N_LAYER], *adam_v_wq[N_LAYER];
extern float *adam_m_wk[N_LAYER], *adam_v_wk[N_LAYER];
extern float *adam_m_wv[N_LAYER], *adam_v_wv[N_LAYER];
extern float *adam_m_wo[N_LAYER], *adam_v_wo[N_LAYER];
extern float *adam_m_fc1[N_LAYER], *adam_v_fc1[N_LAYER];
extern float *adam_m_fc2[N_LAYER], *adam_v_fc2[N_LAYER];

extern int num_params;

extern PosActs saved[BLOCK_SIZE];
extern float saved_probs[BLOCK_SIZE][MAX_CHARS + 1];

extern float kv_keys[N_LAYER][BLOCK_SIZE][N_EMBD];
extern float kv_vals[N_LAYER][BLOCK_SIZE][N_EMBD];
extern float dk_accum[N_LAYER][BLOCK_SIZE][N_EMBD];
extern float dv_accum[N_LAYER][BLOCK_SIZE][N_EMBD];

extern int lm_pad;
extern PreTok *pretok;

extern int mg_mode;

/* ---- RNG ---- */
extern unsigned long long rng_state;
double rng_uniform(void);
float rng_gauss(float mean, float std);
void shuffle_ints(int *arr, int n);

/* ---- Utility ---- */
float fexpf(float x);
void trim(char *s);

/* ---- GPU ---- */
int gpu_check(void);

/* ---- Data (data.c) ---- */
void load_dataset(const char *filename);
void load_all_data(const char *dir);
void build_tokenizer(void);
int char_to_id(char c);

/* ---- Model (microgpt.c) ---- */
float *make_param(int size, float std);
float *make_zero(int size);
void init_params(void);
void gpt_forward(int token_id, int pos_id, float *logits_out, PosActs *act);
void gpt_backward(int n, const int *tokens, const int *targets);
void gpt_forward_infer(int token_id, int pos_id, float *logits_out);
void softmax_fwd_precise(const float *logits, int n, float *probs);
int sample_logits(float *logits, int n, int npad, float inv_t);
void infer_pack_weights(void);

/* ---- Training (train.c) ---- */
void adam_update(float *p, float *g, float *m, float *v, int sz,
                 float lr, float b1, float b2, float eps, int step);
void save_weights(void);
int load_weights(void);
void run_training(void);

/* ---- Inference (infer.c) ---- */
void run_chat(void);

#endif /* MICROGPT_H */
