# Changelog

## 1.0.2

- Added CPU and GPU mode (AMD ROCm/HIP)
  - `config.yaml` to set `mode: cpu` or `mode: gpu`
  - `make gpu` builds with `hipcc` for AMD GPU support
  - Falls back to CPU if no GPU detected
- Added chat mode after training
  - Interactive prompt to talk to MicroGPT
  - `/quit` to exit chat mode
  - `/mode gpu` or `/mode cpu` to switch compute mode at runtime
- Model scaled to ~32K parameters (N_LAYER 1 -> 10)
- Training now loads all `.txt` files in `data/` directory automatically
- Added `data/conversation.txt` with human-to-MicroGPT conversations
- Added minimal YAML config parser (pure C, no dependencies)

## 1.0.1

- Scaled model parameters to ~32K (N_LAYER 1 -> 10)
- Added `data/conversation.txt` with conversation data
- Training loads all data files in `data/` instead of one hardcoded file
- Updated Makefile to not hardcode dataset names

## 1.0.0

- Forked from [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c)
- Original: character-level GPT in pure C, 4192 parameters, 1 layer
- Trained on ~32k names, generates new ones
