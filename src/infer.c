#include "microgpt.h"

void run_chat(void) {
  float temperature = 0.5f;
  const float inv_t = 1.0f / temperature;

  static const char sys_prompt[] =
      "You are MicroGPT, a helpful assistant made in C. "
      "Be conversational and friendly.";

  printf("\nmode: %s\n", mg_mode == MG_MODE_GPU ? MG_GPU_NAME : "CPU");
  printf("parameters: %d\n", num_params);
  printf("inference ready\n");

  infer_pack_weights();

  char input[512];
  printf("\nchat mode (type /quit to exit, /mode gpu|cpu to switch)\n");

  for (;;) {
    printf("\n> ");
    fflush(stdout);
    if (!fgets(input, sizeof(input), stdin)) break;
    trim(input);
    if (input[0] == 0) continue;

    if (strcmp(input, "/quit") == 0) {
      printf("goodbye!\n");
      break;
    }
    if (strncmp(input, "/mode", 5) == 0) {
      char *arg = input + 5;
      while (*arg == ' ') arg++;
      if (strcmp(arg, "gpu") == 0) {
        mg_mode = MG_MODE_GPU;
        gpu_check();
        printf("mode: %s\n", mg_mode == MG_MODE_GPU ? MG_GPU_NAME : "CPU");
      } else if (strcmp(arg, "cpu") == 0) {
        mg_mode = MG_MODE_CPU;
        printf("mode: CPU\n");
      } else {
        printf("usage: /mode gpu|cpu\n");
      }
      continue;
    }

    int sys_len = (int)strlen(sys_prompt);
    if (sys_len > BLOCK_SIZE) sys_len = BLOCK_SIZE;
    int in_len = (int)strlen(input);
    if (in_len > BLOCK_SIZE) in_len = BLOCK_SIZE;

    int in_tokens[BLOCK_SIZE + 1];
    in_tokens[0] = BOS;
    int ti = 1;
    for (int i = 0; i < sys_len && ti < BLOCK_SIZE; i++)
      in_tokens[ti++] = char_to_id(sys_prompt[i]);
    for (int i = 0; i < in_len && ti < BLOCK_SIZE; i++) {
      int id = char_to_id(input[i]);
      in_tokens[ti++] = (id >= 0) ? id : BOS;
    }

    memset(kv_keys, 0, sizeof(kv_keys));
    memset(kv_vals, 0, sizeof(kv_vals));

    int n = ti;
    if (n > BLOCK_SIZE) n = BLOCK_SIZE;

    float logits[LM_PAD_MAX];
    for (int pos = 0; pos < n; pos++) {
      gpt_forward_infer(in_tokens[pos], pos, logits);
    }

    int token_id = in_tokens[n - 1];
    char buf[BLOCK_SIZE + 1] = {0};
    int blen = 0;
    for (int pos = n; pos < BLOCK_SIZE; pos++) {
      gpt_forward_infer(token_id, pos, logits);
      token_id = sample_logits(logits, vocab_size, lm_pad, inv_t);
      if (token_id == BOS) break;
      if (token_id < num_uchars) buf[blen++] = uchars_arr[token_id];
    }
    printf("MicroGPT: %s\n", buf);
    memset(kv_keys, 0, sizeof(kv_keys));
    memset(kv_vals, 0, sizeof(kv_vals));
  }

  long long N = 5000000LL;
  long long emitted = 0;
  int tok = BOS, pos = 0;
  double t0 = now_s();

  float logits[LM_PAD_MAX];

  for (long long i = 0; i < N; i++) {
    if (pos >= BLOCK_SIZE) { pos = 0; }
    gpt_forward_infer(tok, pos, logits);
    int nxt = sample_logits(logits, vocab_size, lm_pad, inv_t);
    if (nxt == BOS) { tok = BOS; pos = 0; }
    else { tok = nxt; pos++; }
    emitted++;
  }

  double elapsed = now_s() - t0;
  printf("  c fp32+%s %14.0f tok/sec\n",
         mg_mode == MG_MODE_GPU ? MG_GPU_NAME : MG_SIMD_NAME,
         emitted / elapsed);
}
