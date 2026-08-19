#include "microgpt.h"

static void load_config(const char *filename) {
  FILE *f = fopen(filename, "r");
  if (!f) return;
  char line[256];
  while (fgets(line, sizeof(line), f)) {
    trim(line);
    if (line[0] == '#' || line[0] == 0) continue;
    char *colon = strchr(line, ':');
    if (!colon) continue;
    *colon = 0;
    char *key = line;
    char *val = colon + 1;
    trim(key);
    trim(val);
    if (strcmp(key, "mode") == 0) {
      if (strcmp(val, "gpu") == 0) mg_mode = MG_MODE_GPU;
      else mg_mode = MG_MODE_CPU;
    }
  }
  fclose(f);
}

int main(int argc, char **argv) {
  load_config("config.yaml");
  if (mg_mode == MG_MODE_GPU) gpu_check();

  if (argc > 1) {
    for (int i = 1; i < argc; i++)
      load_dataset(argv[i]);
  } else {
    load_all_data("data");
  }

  int *doc_order = (int *)malloc(num_docs * sizeof(int));
  for (int i = 0; i < num_docs; i++)
    doc_order[i] = i;
  shuffle_ints(doc_order, num_docs);
  char (*docs_tmp)[MAX_DOC_LEN] = malloc((size_t)num_docs * MAX_DOC_LEN);
  for (int i = 0; i < num_docs; i++)
    memcpy(docs_tmp[i], docs[doc_order[i]], MAX_DOC_LEN);
  memcpy(docs, docs_tmp, (size_t)num_docs * MAX_DOC_LEN);
  free(docs_tmp);
  free(doc_order);

  printf("num docs: %d\n", num_docs);
  build_tokenizer();
  printf("vocab size: %d\n", vocab_size);
  init_params();

  int skip_training = load_weights();
  if (!skip_training) {
    run_training();
  }

  run_chat();

  free(wte);
  free(d_wte);
  free(adam_m_wte);
  free(adam_v_wte);
  free(wpe);
  free(d_wpe);
  free(adam_m_wpe);
  free(adam_v_wpe);
  free(lm_head);
  free(d_lm_head);
  free(adam_m_lm);
  free(adam_v_lm);
  for (int i = 0; i < N_LAYER; i++) {
    free(attn_wq[i]);
    free(d_attn_wq[i]);
    free(adam_m_wq[i]);
    free(adam_v_wq[i]);
    free(attn_wk[i]);
    free(d_attn_wk[i]);
    free(adam_m_wk[i]);
    free(adam_v_wk[i]);
    free(attn_wv[i]);
    free(d_attn_wv[i]);
    free(adam_m_wv[i]);
    free(adam_v_wv[i]);
    free(attn_wo[i]);
    free(d_attn_wo[i]);
    free(adam_m_wo[i]);
    free(adam_v_wo[i]);
    free(mlp_fc1[i]);
    free(d_mlp_fc1[i]);
    free(adam_m_fc1[i]);
    free(adam_v_fc1[i]);
    free(mlp_fc2[i]);
    free(d_mlp_fc2[i]);
    free(adam_m_fc2[i]);
    free(adam_v_fc2[i]);
  }
  MG_ALIGNED_FREE(pretok);
  return 0;
}
