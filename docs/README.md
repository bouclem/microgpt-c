# microGPT-C

The most atomic way to train and inference a GPT in pure, dependency-free C.

A character-level transformer with forward pass, backprop, Adam and
sampling, in one C file with nothing beyond libc. It trains on all `.txt`
files in the `data/` directory in a couple of seconds and generates text.

## this is a fork of [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c)
so dont say it's mine, it's not !
also i might modify and add more thing such as data or param

## Build and run

```bash
make run
```

This trains on all `.txt` files in `data/` and drops you into chat mode.

Or run it directly on specific files:

```bash
./microgpt data/conversation.txt data/maths.txt
```

Builds on macOS, Linux and Windows (MSYS2), on ARM64 with NEON and x86-64
with AVX2. The Makefile picks the flags for the host.

### GPU mode (AMD ROCm/HIP)

To build with AMD GPU support via HIP/ROCm:

```bash
make gpu
./microgpt
```

Requires ROCm installed. Set `mode: gpu` in `config.yaml` or use `/mode gpu`
in chat mode to switch at runtime. Falls back to CPU if no GPU is found.

### Configuration

Edit `config.yaml` to set the compute mode:

```yaml
mode: cpu   # or gpu
```

### Chat mode

After training, you enter chat mode. Type anything to talk to MicroGPT.

CLI commands:
- `/quit` — exit chat mode
- `/mode gpu` — switch to GPU mode
- `/mode cpu` — switch to CPU mode

```
step 5000 / 20000 | loss 2.6036  (avg 2.2940)
step 10000 / 20000 | loss 1.9639  (avg 2.2564)
step 15000 / 20000 | loss 2.7007  (avg 2.2151)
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

## Notes

The model has ~32K parameters (10 layers, 16-dim embeddings, 4 heads)
and generalises rather than memorises.

Training and inference use separate forward passes. `gpt_forward` stores
activations for backprop; `gpt_forward_infer` is a specialised
single-token path whose logits match it to within fp32 rounding.
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) covers how that path works and
what limits it.

| machine | backend | tok/sec |
| --- | --- | --- |
| Apple M5 Pro | NEON | 10,168,430 |
| AMD Ryzen 5 5600H | AVX2 | 6,927,775 |

### this is a fork of [microgpt-c](https://github.com/vixhal-baraiya/microgpt-c)
