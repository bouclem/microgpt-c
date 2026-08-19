#include "microgpt.h"

char docs[MAX_DOCS][MAX_DOC_LEN];
int num_docs = 0;

char uchars_arr[MAX_CHARS];
int vocab_size, BOS, num_uchars = 0;

static int has_txt_ext(const char *name) {
  int len = (int)strlen(name);
  return len > 4 && strcmp(name + len - 4, ".txt") == 0;
}

void load_dataset(const char *filename) {
  FILE *f = fopen(filename, "r");
  if (!f) {
    fprintf(stderr, "Cannot open %s\n", filename);
    exit(1);
  }
  char line[256];
  while (fgets(line, sizeof(line), f) && num_docs < MAX_DOCS) {
    int len = (int)strlen(line);
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
      line[--len] = 0;
    if (len > 0) {
      strncpy(docs[num_docs], line, MAX_DOC_LEN - 1);
      docs[num_docs][MAX_DOC_LEN - 1] = 0;
      num_docs++;
    }
  }
  fclose(f);
}

void load_all_data(const char *dir) {
#ifdef _WIN32
  char pattern[MAX_PATH];
  snprintf(pattern, sizeof(pattern), "%s\\*", dir);
  WIN32_FIND_DATA fd;
  HANDLE h = FindFirstFileA(pattern, &fd);
  if (h == INVALID_HANDLE_VALUE) {
    fprintf(stderr, "Cannot open directory %s\n", dir);
    exit(1);
  }
  do {
    if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
    if (!has_txt_ext(fd.cFileName)) continue;
    char path[MAX_PATH];
    snprintf(path, sizeof(path), "%s/%s", dir, fd.cFileName);
    load_dataset(path);
  } while (FindNextFileA(h, &fd));
  FindClose(h);
#else
  DIR *d = opendir(dir);
  if (!d) {
    fprintf(stderr, "Cannot open directory %s\n", dir);
    exit(1);
  }
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (ent->d_name[0] == '.') continue;
    if (!has_txt_ext(ent->d_name)) continue;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, ent->d_name);
    load_dataset(path);
  }
  closedir(d);
#endif
}

int char_to_id(char c) {
  for (int i = 0; i < num_uchars; i++)
    if (uchars_arr[i] == c)
      return i;
  return -1;
}

static int cmp_char(const void *a, const void *b) {
  return *(const char *)a - *(const char *)b;
}

void build_tokenizer(void) {
  int seen[256] = {0};
  for (int d = 0; d < num_docs; d++)
    for (int i = 0; docs[d][i]; i++)
      seen[(unsigned char)docs[d][i]] = 1;
  for (int i = 0; i < 256; i++)
    if (seen[i])
      uchars_arr[num_uchars++] = (char)i;
  qsort(uchars_arr, num_uchars, sizeof(char), cmp_char);
  BOS = num_uchars;
  vocab_size = num_uchars + 1;
}
