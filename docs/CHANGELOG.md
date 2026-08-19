# Changelog

## 1.1.2

- Upgraded context window from 16 to 512 tokens (BLOCK_SIZE 16 -> 512)
- System prompt now fully fits in context alongside user input and generation
- Parameter count increased to ~105K (larger position embeddings)

## 1.1.1

- Added system prompt to chat mode ("You are MicroGPT, a helpful assistant made in C. Be conversational and friendly.")
- Expanded `data/english.txt` with 120+ more lines of proverbs, quotes, and English text
- Expanded `data/maths.txt` with 50+ school textbook-style math problems with answers
- Added more conversation data to `data/conversation.txt`
- Removed `data/names.txt`
- Updated README for 1.1.1

## 1.1.0

- Refactored `microgpt.c` into modular source files:
  - `src/microgpt.h`: shared header with constants, globals, structs, prototypes
  - `src/microgpt.c`: model core (SIMD kernels, forward/backward, init, inference)
  - `src/data.c`: data loading and tokenizer
  - `src/train.c`: training loop, Adam optimizer, weight save/load
  - `src/infer.c`: chat loop and benchmark
  - `src/main.c`: entry point, config loading, orchestration
- Scaled model to ~97K parameters (N_LAYER 15 -> 31)
- Added `data/english.txt` with 200+ lines of varied English text
- Updated Makefile for multi-file compilation
- Fixed NaN during training with 31 layers (replaced `fexpf` with `expf` in training forward pass, lowered learning rate from 3e-3 to 1e-3, added NaN guard)
- Updated README for 1.1.0

## 1.0.4

- Fixed `/mode gpu` in chat mode (now properly falls back to CPU with a message when GPU not compiled in)
- Fixed GPU build on Windows with Python ROCm SDK (include path, platform define, linker flags)
- Scaled model to ~48K parameters (N_LAYER 10 -> 15)
- Added more conversation data to `data/conversation.txt`
- Updated README for 1.0.4

## 1.0.3

- Added weight saving/loading (`.weight` file)
  - After training, weights are saved to `.weight`
  - On launch, if `.weight` exists, training is skipped and chat starts immediately
  - Delete `.weight` to force retraining
- Added way more conversation data to `data/conversation.txt`
- Updated README for weight saving

## 1.0.2

- Added CPU and GPU mode (AMD ROCm/HIP)
  - `config.yaml` to set `mode: cpu` or `mode: gpu`
  - `make gpu` builds with `hipcc` for AMD GPU support
  - Falls back to CPU if no GPU detected
- Added chat mode after training
  - Interactive prompt to talk to MicroGPT
  - `/quit` to exit chat mode
  - `/mode gpu` or `/mode cpu` to switch compute mode at runtime
  - Prints parameter count on startup
- Added minimal YAML config parser (pure C, no dependencies)
- Rewrote README from scratch

## 1.0.1

- Scaled model parameters to ~32K (N_LAYER 1 -> 10)
- Added `data/conversation.txt` with human-to-MicroGPT conversations
- Training loads all `.txt` files in `data/` directory automatically
- Updated Makefile to not hardcode dataset names

## 1.0.0

- Forked from [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c)
- Original: character-level GPT in pure C, 4192 parameters, 1 layer
- Trained on ~32k names, generates new ones
