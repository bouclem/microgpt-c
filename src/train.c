#include "microgpt.h"

void adam_update(float *p, float *g, float *m, float *v, int sz,
                 float lr, float b1, float b2, float eps, int step) {
  float b1c = 1.0f - powf(b1, step + 1);
  float b2c = 1.0f - powf(b2, step + 1);
  for (int i = 0; i < sz; i++) {
    m[i] = b1 * m[i] + (1 - b1) * g[i];
    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
    p[i] -= lr * (m[i] / b1c) / (sqrtf(v[i] / b2c) + eps);
    g[i] = 0;
  }
}

void save_weights(void) {
  FILE *f = fopen(WEIGHT_FILE, "wb");
  if (!f) { fprintf(stderr, "Cannot save weights\n"); return; }
  int es = vocab_size * N_EMBD, ps = BLOCK_SIZE * N_EMBD;
  int as = N_EMBD * N_EMBD, ms = MLP_DIM * N_EMBD;
  fwrite(&vocab_size, sizeof(int), 1, f);
  fwrite(&num_uchars, sizeof(int), 1, f);
  fwrite(&BOS, sizeof(int), 1, f);
  fwrite(uchars_arr, sizeof(char), MAX_CHARS, f);
  fwrite(wte, sizeof(float), es, f);
  fwrite(wpe, sizeof(float), ps, f);
  fwrite(lm_head, sizeof(float), es, f);
  for (int l = 0; l < N_LAYER; l++) {
    fwrite(attn_wq[l], sizeof(float), as, f);
    fwrite(attn_wk[l], sizeof(float), as, f);
    fwrite(attn_wv[l], sizeof(float), as, f);
    fwrite(attn_wo[l], sizeof(float), as, f);
    fwrite(mlp_fc1[l], sizeof(float), ms, f);
    fwrite(mlp_fc2[l], sizeof(float), ms, f);
  }
  fclose(f);
  printf("weights saved to %s\n", WEIGHT_FILE);
}

int load_weights(void) {
  FILE *f = fopen(WEIGHT_FILE, "rb");
  if (!f) return 0;
  int vs, nu, bos;
  if (fread(&vs, sizeof(int), 1, f) != 1) { fclose(f); return 0; }
  if (fread(&nu, sizeof(int), 1, f) != 1) { fclose(f); return 0; }
  if (fread(&bos, sizeof(int), 1, f) != 1) { fclose(f); return 0; }
  if (fread(uchars_arr, sizeof(char), MAX_CHARS, f) != MAX_CHARS) { fclose(f); return 0; }
  vocab_size = vs;
  num_uchars = nu;
  BOS = bos;
  int es = vocab_size * N_EMBD, ps = BLOCK_SIZE * N_EMBD;
  int as = N_EMBD * N_EMBD, ms = MLP_DIM * N_EMBD;
  if (fread(wte, sizeof(float), es, f) != (size_t)es) { fclose(f); return 0; }
  if (fread(wpe, sizeof(float), ps, f) != (size_t)ps) { fclose(f); return 0; }
  if (fread(lm_head, sizeof(float), es, f) != (size_t)es) { fclose(f); return 0; }
  for (int l = 0; l < N_LAYER; l++) {
    if (fread(attn_wq[l], sizeof(float), as, f) != (size_t)as) { fclose(f); return 0; }
    if (fread(attn_wk[l], sizeof(float), as, f) != (size_t)as) { fclose(f); return 0; }
    if (fread(attn_wv[l], sizeof(float), as, f) != (size_t)as) { fclose(f); return 0; }
    if (fread(attn_wo[l], sizeof(float), as, f) != (size_t)as) { fclose(f); return 0; }
    if (fread(mlp_fc1[l], sizeof(float), ms, f) != (size_t)ms) { fclose(f); return 0; }
    if (fread(mlp_fc2[l], sizeof(float), ms, f) != (size_t)ms) { fclose(f); return 0; }
  }
  fclose(f);
  printf("weights loaded from %s\n", WEIGHT_FILE);
  return 1;
}

void run_training(void) {
  float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  float running_loss = 3.3f;
  int num_steps = 20000;

  for (int step = 0; step < num_steps; step++) {
    char *doc = docs[step % num_docs];
    int doc_len = (int)strlen(doc);

    int tokens[MAX_DOC_LEN + 2], targets[BLOCK_SIZE];
    tokens[0] = BOS;
    for (int i = 0; i < doc_len; i++)
      tokens[i + 1] = char_to_id(doc[i]);
    tokens[doc_len + 1] = BOS;
    int n = BLOCK_SIZE < (doc_len + 1) ? BLOCK_SIZE : (doc_len + 1);

    memset(kv_keys, 0, sizeof(kv_keys));
    memset(kv_vals, 0, sizeof(kv_vals));

    float total_loss = 0;
    float logits[MAX_CHARS + 1];
    for (int pos = 0; pos < n; pos++) {
      targets[pos] = tokens[pos + 1];
      gpt_forward(tokens[pos], pos, logits, &saved[pos]);
      softmax_fwd_precise(logits, vocab_size, saved_probs[pos]);
      total_loss += -logf(saved_probs[pos][targets[pos]] + 1e-30f);
    }
    float loss = total_loss / n;

    gpt_backward(n, tokens, targets);

    {
      float gnorm2 = 0;
      int es2 = vocab_size * N_EMBD, ps2 = BLOCK_SIZE * N_EMBD;
      int as2 = N_EMBD * N_EMBD, ms2 = MLP_DIM * N_EMBD;
      for (int i = 0; i < es2; i++) gnorm2 += d_wte[i]*d_wte[i] + d_lm_head[i]*d_lm_head[i];
      for (int i = 0; i < ps2; i++) gnorm2 += d_wpe[i]*d_wpe[i];
      for (int l = 0; l < N_LAYER; l++) {
        for (int i = 0; i < as2; i++)
          gnorm2 += d_attn_wq[l][i]*d_attn_wq[l][i] + d_attn_wk[l][i]*d_attn_wk[l][i]
                  + d_attn_wv[l][i]*d_attn_wv[l][i] + d_attn_wo[l][i]*d_attn_wo[l][i];
        for (int i = 0; i < ms2; i++)
          gnorm2 += d_mlp_fc1[l][i]*d_mlp_fc1[l][i] + d_mlp_fc2[l][i]*d_mlp_fc2[l][i];
      }
      float gnorm = sqrtf(gnorm2);
      float clip = 1.0f;
      if (gnorm > clip) {
        float scale = clip / gnorm;
        for (int i = 0; i < es2; i++) { d_wte[i]*=scale; d_lm_head[i]*=scale; }
        for (int i = 0; i < ps2; i++) d_wpe[i]*=scale;
        for (int l = 0; l < N_LAYER; l++) {
          for (int i = 0; i < as2; i++) {
            d_attn_wq[l][i]*=scale; d_attn_wk[l][i]*=scale;
            d_attn_wv[l][i]*=scale; d_attn_wo[l][i]*=scale;
          }
          for (int i = 0; i < ms2; i++) { d_mlp_fc1[l][i]*=scale; d_mlp_fc2[l][i]*=scale; }
        }
      }
    }
    float lr_t =
        lr * 0.5f * (1.0f + cosf((float)M_PI * step / (float)num_steps));
    int es = vocab_size * N_EMBD, ps = BLOCK_SIZE * N_EMBD;
    int as = N_EMBD * N_EMBD, ms = MLP_DIM * N_EMBD;
    adam_update(wte, d_wte, adam_m_wte, adam_v_wte, es, lr_t, b1, b2, eps,
                step);
    adam_update(wpe, d_wpe, adam_m_wpe, adam_v_wpe, ps, lr_t, b1, b2, eps,
                step);
    adam_update(lm_head, d_lm_head, adam_m_lm, adam_v_lm, es, lr_t, b1, b2, eps,
                step);
    for (int i = 0; i < N_LAYER; i++) {
      adam_update(attn_wq[i], d_attn_wq[i], adam_m_wq[i], adam_v_wq[i], as,
                  lr_t, b1, b2, eps, step);
      adam_update(attn_wk[i], d_attn_wk[i], adam_m_wk[i], adam_v_wk[i], as,
                  lr_t, b1, b2, eps, step);
      adam_update(attn_wv[i], d_attn_wv[i], adam_m_wv[i], adam_v_wv[i], as,
                  lr_t, b1, b2, eps, step);
      adam_update(attn_wo[i], d_attn_wo[i], adam_m_wo[i], adam_v_wo[i], as,
                  lr_t, b1, b2, eps, step);
      adam_update(mlp_fc1[i], d_mlp_fc1[i], adam_m_fc1[i], adam_v_fc1[i], ms,
                  lr_t, b1, b2, eps, step);
      adam_update(mlp_fc2[i], d_mlp_fc2[i], adam_m_fc2[i], adam_v_fc2[i], ms,
                  lr_t, b1, b2, eps, step);
    }

    running_loss = running_loss * 0.99f + loss * 0.01f;
    if ((step + 1) % 100 == 0 || step == 0 || step == num_steps - 1)
      printf("step %4d / %4d | loss %.4f  (avg %.4f)\n",
             step + 1, num_steps, loss, running_loss);
    if (loss != loss) {
      printf("NaN detected at step %d, stopping training\n", step + 1);
      break;
    }
  }

  save_weights();
}
