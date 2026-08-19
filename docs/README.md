# microGPT-C (fork)

A character-level GPT transformer in pure, dependency-free C.
Forward pass, backprop, Adam optimizer, and sampling — all in C,
nothing beyond libc.

This is a fork of [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c).
All credit for the original implementation goes to the original author.
This fork adds: larger model (~97K params), modular source files,
chat mode, GPU support (AMD ROCm/HIP), weight saving, and config.yaml.

## Features

- ~105K parameter transformer (31 layers, 16-dim embeddings, 4 heads, 512 context)
- Trains on all `.txt` files in `data/` automatically
- Saves weights to `.weight` — skips training on next launch
- Interactive chat mode after training
- CPU (AVX2/NEON) and GPU (AMD ROCm/HIP) support
- Runtime mode switching via CLI or config file
- Pure C, no external dependencies

## Quick start

```bash
make run
```

Trains on all `data/*.txt` files, saves weights to `.weight`, then enters chat mode.
On subsequent runs, if `.weight` exists, training is skipped and chat starts instantly.

To force retraining, delete `.weight`:

```bash
rm .weight
make run
```

To train on specific files only:

```bash
./microgpt data/conversation.txt data/maths.txt
```

## Build

### CPU (default)

```bash
make
```

### GPU (AMD ROCm/HIP)

```bash
make gpu
```

Requires ROCm installed. Uses `hipcc` to compile with HIP runtime API.
Falls back to CPU automatically if no AMD GPU is detected.

## Configuration

`config.yaml` controls the compute mode at startup:

```yaml
# microGPT-C configuration
# mode: cpu or gpu (AMD ROCm/HIP)
mode: cpu
```

## Chat mode

After training completes, you enter an interactive chat prompt.

Commands:
- `/quit` — exit chat mode
- `/mode gpu` — switch to GPU mode
- `/mode cpu` — switch to CPU mode

Anything else is sent to MicroGPT as input.

```
step 20000 / 20000 | loss 2.3463  (avg 2.2201)

mode: CPU
inference ready

chat mode (type /quit to exit, /mode gpu|cpu to switch)

> Hello MicroGPT
MicroGPT: ...
> /quit
goodbye!
  c fp32+AVX2     6927775 tok/sec
```

## Data

Put any `.txt` file in the `data/` directory — one document per line.
The model trains on all of them automatically.

Current data files:
- `data/maths.txt` — school textbook-style math problems with answers
- `data/conversation.txt` — human-to-MicroGPT conversations
- `data/english.txt` — varied English sentences, proverbs, and quotes

A system prompt is prepended to the chat context to set the model's behavior:
`You are MicroGPT, a helpful assistant made in C. Be conversational and friendly.`

## Model details

- 31 transformer layers, 16-dim embeddings, 4 attention heads
- ~105K parameters total
- 512-token context window
- Character-level tokenization
- RMS norm, squared ReLU activation, residual connections
- Adam optimizer with cosine learning rate schedule
- Gradient clipping at 1.0

Training and inference use separate forward passes. `gpt_forward` stores
activations for backprop; `gpt_forward_infer` is a specialised
single-token path whose logits match it to within fp32 rounding.
See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) for details.

## Source structure

| File | Responsibility |
|------|---------------|
| `src/microgpt.h` | Shared header: constants, globals, structs, prototypes |
| `src/microgpt.c` | Model core: SIMD kernels, forward/backward, init, inference |
| `src/data.c` | Data loading and tokenizer |
| `src/train.c` | Training loop, Adam optimizer, weight save/load |
| `src/infer.c` | Chat loop and benchmark |
| `src/main.c` | Entry point, config loading, orchestration |

## License

See [LICENSE](LICENSE).

## Credits

This is a fork of [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c)
by vixhal-baraiya. The original implementation is theirs.
