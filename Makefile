CC ?= cc

# clang ignores the in-file `#pragma GCC target`, so on x86 the AVX2/FMA
# feature flags have to be passed explicitly or the intrinsics won't build.
ifeq ($(OS),Windows_NT)
  UNAME_M := x86_64
else
  UNAME_M := $(shell uname -m)
endif
ifeq ($(filter arm64 aarch64,$(UNAME_M)),)
  ARCHFLAGS ?= -march=native -mavx2 -mfma
else
  ARCHFLAGS ?= -march=native
endif

CFLAGS  ?= -O3 $(ARCHFLAGS) -ffast-math -Wall
LDLIBS  := -lm
BIN     := microgpt
SRC     := src/microgpt.c src/data.c src/train.c src/infer.c src/main.c
HDR     := src/microgpt.h

all: $(BIN)

$(BIN): $(SRC) $(HDR)
	$(CC) $(CFLAGS) -o $@ $(SRC) $(LDLIBS)

# GPU build for AMD ROCm/HIP (requires ROCm installed)
# On Windows with Python ROCm SDK, set ROCM_PATH if auto-detection fails
ROCM_PATH ?= C:/Users/Utilisateur/AppData/Local/Programs/Python/Python312/Lib/site-packages/_rocm_sdk_devel
gpu: $(SRC) $(HDR)
	hipcc $(CFLAGS) -DMG_USE_HIP -D__HIP_PLATFORM_AMD__ -I"$(ROCM_PATH)/include" -L"$(ROCM_PATH)/lib" -o $(BIN).exe $(SRC) -lamdhip64

run: $(BIN)
	./$(BIN)

clean:
	rm -rf $(BIN) *.o *.dSYM *.exe

.PHONY: all run clean gpu
