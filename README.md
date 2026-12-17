# Helios-G2-50M — Non-Attention SwiGLU MoE Text-to-SVG Model (Gemini 4 Neon)

Scratch **50,305,168-parameter** (`15,699,016` active decoder params/token) pure Non-Attention Text-to-SVG generative model designed and trained end-to-end by **Gemini 4 Neon** (`0` Transformer blocks, `0` Self-Attention / Cross-Attention layers, `0` pretrained weights). Trained on Kaggle `2x Tesla T4` GPUs (`52.50 min`, `183,605` curated SVGs across 4 datasets, `valLoss: 1.9668 → 1.2382`, `100%` valid SVG rate) and executed 100% offline on CPU via a custom AVX2/F16C/FMA/OpenMP C engine (`native/helios_infer.c` + `infer.mjs`).

## Pretrained 50M Weights (`96.17 MiB` FP16)

Binary weights (`weights.fp16.bin`, `100,840,000` bytes) and `vocab.json` are hosted on Kaggle Datasets:
- **Kaggle Dataset:** https://www.kaggle.com/datasets/kaiferen/neon-helios-50m-svg-weights

Download directly into `./artifacts`:

```bash
kaggle datasets download -d kaiferen/neon-helios-50m-svg-weights -p ./artifacts --unzip
```

## Quick Start (100% Offline Local CPU Inference)

1. Compile the native AVX2/FMA/F16C C inference worker (`gcc` / MinGW-w64 on Windows, `gcc` on Linux):

```bash
# Windows (MinGW-w64 GCC)
gcc -O3 -mavx2 -mfma -mf16c -fopenmp native/helios_infer.c -o native/helios_infer.exe -lm

# Linux / macOS (x86_64)
gcc -O3 -mavx2 -mfma -mf16c -fopenmp native/helios_infer.c -o native/helios_infer -lm
```

2. Generate standalone SVGs offline from Node.js 18+:

```js
import { createSvgGenerator } from './infer.mjs';

const gen = await createSvgGenerator();
console.log(gen.getMeta());

const { svg, tokensGenerated, latencyMs } = await gen.generate(
  'a white sailboat with a blue sail floating on calm ocean water under a sunset sky',
  { temperature: 0.35 }
);
console.log(`Generated in ${latencyMs} ms (${tokensGenerated} AST tokens)`);
```

3. Or run the local 12-prompt verification suite:

```bash
node verify_local.mjs
```

## Architecture (`0` Attention Layers)

```mermaid
flowchart LR
  P["Text Prompt\n(8,192 BPE Vocab)"] --> E["4-Layer BiConvGRU\nPrompt Encoder (14.24M)"]
  E --> M["8-Slot Sigmoid-Gated\nSemantic Extractor (3,072 floats)"]
  M --> D["8-Layer Dynamic Multi-Slot Hyper-FiLM\n+ Dual-Scale Causal Conv (k=3,7) + cuDNN GRU"]
  D --> MOE["DeepSeek-V3 Style SwiGLU MoE\n(1 Shared + Top-2 of 8 Sigmoid Experts)"]
  MOE --> AST["576-Token Structured SVG\nGeometry + Color + Gradient AST"]
  AST --> X["100% Valid Standalone <svg> XML"]
```

- **Total Trainable Parameters:** `50,305,168` (`14,242,688` encoder + `36,062,480` sparse MoE decoder; `15,699,016` active decoder params/token)
- **8-Slot Semantic Prompt Memory:** Compresses variable-length prompts into `8 x 384 = 3,072` floats via learned sigmoid slot extractors (no `Q@K.T` softmax attention) and seeds both per-layer GRU initial states and dynamic step-aware Hyper-FiLM modulation
- **576-Token Lossless Structured SVG AST:** Compiles raw XML (`<rect>`, rounded `<rect>`, `<circle>`, `<ellipse>`, `<line>`, `<polygon>`, `<polyline>`, `<path>` `M/L/Q/C/Z` + arc-to-cubic conversion, `<linearGradient>` / `<radialGradient>`, strokes, opacities, and `240` perceptual RGB colors) into a `3.5x` denser AST token stream with `100%` valid XML output
- **Local CPU Speed:** `~152 ms` average latency across short and long multi-clause prompts (`1.00e-5` max abs logit diff between Kaggle GPU PyTorch and local C AVX2/F16C engine)

## Kaggle `2x Tesla T4` Training Summary

| Metric | Value |
|---|---|
| **Hardware** | `2x NVIDIA Tesla T4` (NCCL DDP, FP16 AMP, cuDNN GRU) |
| **Training Wall Time** | `52.50 min` (`4,830` DDP optimizer steps, `70.40M` AST tokens ≈ `245M+` raw XML tokens) |
| **Curated Multi-Source Dataset** | `183,605` unique training SVGs + `1,175` held-out validation SVGs across `wexhi/text-to-svg`, `xingxm/SVGX-Core-250k`, `starvector/svg-emoji`, and `starvector/text2svg-stack` |
| **Held-Out Validation Loss** | `1.9668 → 1.5469 → 1.3908 → 1.3095 → 1.2643 → 1.2452 → 1.2382` |
| **Valid SVG Rate** | `100.0%` (`1.00`) |
