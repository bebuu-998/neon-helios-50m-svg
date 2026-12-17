// ./infer.mjs — Helios-G2-50M Local Offline CPU Inference Engine (Zero Attention)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import readline from "node:readline";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ARTIFACTS_DIR = path.join(__dirname, "artifacts");
const NATIVE_EXE = path.join(__dirname, "native", process.platform === "win32" ? "helios_infer.exe" : "helios_infer");

const TXT_SPECIAL_IDS = new Set([0, 1, 2, 3]);

// Structured SVG AST Constants (100% exact parity with kaggle_kernel/train_svg.py & native/helios_infer.c)
const SVG_PAD = 0;
const SVG_BOS = 1;
const SVG_EOS = 2;
const CANVAS_SPECS = {
  3: [256, 256], // CANVAS_1_1
  4: [256, 154], // CANVAS_5_3
  5: [256, 192], // CANVAS_4_3
  6: [192, 256], // CANVAS_3_4
};

const TOK_RECT = 7;
const TOK_RRECT = 8;
const TOK_CIRCLE = 9;
const TOK_ELLIPSE = 10;
const TOK_LINE = 11;
const TOK_POLY = 12;
const TOK_PLINE = 13;
const TOK_PATH = 14;
const TOK_GRAD_LIN = 15;
const TOK_GRAD_RAD = 16;

const TOK_P_M = 17;
const TOK_P_L = 18;
const TOK_P_Q = 19;
const TOK_P_C = 20;
const TOK_P_Z = 21;

const SW_BASE = 22;
const SW_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
const OP_BASE = 30;
const OP_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
const GSLOT_BASE = 39;
const TOK_CAP_ROUND = 43;

const X_BASE = 48;
const Y_BASE = 177;
const COORD_MAX = 128;

const COL_NONE = 306;
const COL_GRAD_BASE = 307;
const COL_RGB_BASE = 311;
const NUM_PALETTE = 240;

function buildDefaultPaletteHex() {
  const hex = [];
  const levels = [0, 51, 102, 153, 204, 255];
  const h2 = (v) => v.toString(16).padStart(2, "0");
  for (const r of levels) {
    for (const g of levels) {
      for (const b of levels) {
        hex.push(`#${h2(r)}${h2(g)}${h2(b)}`);
      }
    }
  }
  const extraGrays = [
    [17, 17, 17], [34, 34, 34], [43, 43, 43], [68, 68, 68],
    [85, 85, 85], [119, 119, 119], [136, 136, 136], [170, 170, 170],
    [187, 187, 187], [221, 221, 221], [238, 238, 238], [245, 245, 245],
  ];
  for (const [r, g, b] of extraGrays) hex.push(`#${h2(r)}${h2(g)}${h2(b)}`);
  const curated = [
    [255, 219, 172], [241, 194, 125], [224, 172, 105], [198, 134, 66],
    [141, 85, 36],   [135, 206, 235], [30, 144, 255],  [11, 29, 58],
    [34, 139, 34],   [255, 127, 80],  [255, 215, 0],   [220, 20, 60],
  ];
  for (const [r, g, b] of curated) hex.push(`#${h2(r)}${h2(g)}${h2(b)}`);
  return hex;
}

function buildBytesToUnicode() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Array(256);
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u[bs[i]] = ch;
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

class PromptBpeTokenizer {
  constructor(vocabJson) {
    this.vocabSize = vocabJson.vocab_size;
    this.vocab = vocabJson.vocab;
    this.idToToken = new Array(this.vocabSize);
    for (const [tok, id] of Object.entries(this.vocab)) {
      this.idToToken[id] = tok;
    }
    this.mergeRanks = new Map();
    const merges = vocabJson.merges || [];
    for (let i = 0; i < merges.length; i++) {
      this.mergeRanks.set(merges[i], i);
    }
    this.pretokRegex = new RegExp(vocabJson.pat, "g");
    const { b2u, u2b } = buildBytesToUnicode();
    this.b2u = b2u;
    this.u2b = u2b;
    this.bpeCache = new Map();
  }

  _bpeWord(word) {
    const cached = this.bpeCache.get(word);
    if (cached) return cached;

    let symbols = Array.from(word);
    if (symbols.length <= 1) {
      this.bpeCache.set(word, symbols);
      return symbols;
    }

    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestA = null;
      let bestB = null;
      for (let i = 0; i < symbols.length - 1; i++) {
        const pair = symbols[i] + " " + symbols[i + 1];
        const rank = this.mergeRanks.get(pair);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestA = symbols[i];
          bestB = symbols[i + 1];
        }
      }
      if (bestRank === Infinity) break;

      const merged = [];
      let i = 0;
      while (i < symbols.length) {
        if (i < symbols.length - 1 && symbols[i] === bestA && symbols[i + 1] === bestB) {
          merged.push(bestA + bestB);
          i += 2;
        } else {
          merged.push(symbols[i]);
          i += 1;
        }
      }
      symbols = merged;
    }

    if (this.bpeCache.size < 32768) {
      this.bpeCache.set(word, symbols);
    }
    return symbols;
  }

  encode(text) {
    if (!text) return [];
    const chunks = text.match(this.pretokRegex);
    if (!chunks) return [];
    const ids = [];
    for (const chunk of chunks) {
      const buf = Buffer.from(chunk, "utf8");
      let byteStr = "";
      for (let i = 0; i < buf.length; i++) {
        byteStr += this.b2u[buf[i]];
      }
      const pieces = this._bpeWord(byteStr);
      for (const p of pieces) {
        const id = this.vocab[p];
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }

  decode(ids) {
    let str = "";
    for (let i = 0; i < ids.length; i++) {
      const id = ids[i];
      if (TXT_SPECIAL_IDS.has(id)) continue;
      const tok = this.idToToken[id];
      if (tok !== undefined) str += tok;
    }
    const bytes = [];
    for (const ch of str) {
      const b = this.u2b.get(ch);
      if (b !== undefined) bytes.push(b);
    }
    return Buffer.from(bytes).toString("utf8");
  }
}

function cleanPromptText(prompt) {
  return String(prompt ?? "").trim().toLowerCase().replace(/\s+/g, " ").slice(0, 480);
}

/**
 * Deterministic Structured SVG AST -> Standalone <svg> renderer.
 * 100% parity with kaggle_kernel/train_svg.py ast_tokens_to_svg().
 * Never fabricates shapes; purely serializes the neural network's predicted AST tokens.
 */
function decodeAstToSvg(tokens, paletteHex) {
  const toks = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i] | 0;
    if (t !== SVG_PAD && t !== SVG_BOS && t !== SVG_EOS) toks.push(t);
  }
  if (toks.length === 0) {
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"></svg>';
  }

  let idx = 0;
  let cw = 256;
  let ch = 256;
  if (CANVAS_SPECS[toks[0]]) {
    [cw, ch] = CANVAS_SPECS[toks[0]];
    idx = 1;
  }

  const n = toks.length;
  const defsParts = [];
  const bodyParts = [];

  const isX = (t) => t >= X_BASE && t <= X_BASE + COORD_MAX;
  const isY = (t) => t >= Y_BASE && t <= Y_BASE + COORD_MAX;
  const isCol = (t) => t >= COL_NONE && t < COL_RGB_BASE + NUM_PALETTE;
  const vx = (t) => (t - X_BASE) * 2;
  const vy = (t) => (t - Y_BASE) * 2;
  const colStr = (t) => {
    if (t === COL_NONE) return "none";
    if (t >= COL_GRAD_BASE && t < COL_GRAD_BASE + 4) return `url(#g${t - COL_GRAD_BASE})`;
    if (t >= COL_RGB_BASE && t < COL_RGB_BASE + NUM_PALETTE) return paletteHex[t - COL_RGB_BASE];
    return "none";
  };

  const readStyle = (isLine = false) => {
    const attrs = [];
    if (!isLine) {
      if (idx < n && isCol(toks[idx])) {
        attrs.push(`fill="${colStr(toks[idx])}"`);
        idx++;
      } else {
        attrs.push('fill="none"');
      }
    }
    if (idx < n && toks[idx] >= SW_BASE && toks[idx] < SW_BASE + SW_VALUES.length) {
      const swVal = SW_VALUES[toks[idx] - SW_BASE];
      idx++;
      let scol = "#000000";
      if (idx < n && isCol(toks[idx])) {
        scol = colStr(toks[idx]);
        idx++;
      }
      attrs.push(`stroke="${scol}"`);
      const swS = Number.isInteger(swVal) ? String(swVal) : swVal.toFixed(1);
      attrs.push(`stroke-width="${swS}"`);
      if (idx < n && toks[idx] === TOK_CAP_ROUND) {
        attrs.push('stroke-linecap="round" stroke-linejoin="round"');
        idx++;
      }
    }
    if (idx < n && toks[idx] >= OP_BASE && toks[idx] < OP_BASE + OP_VALUES.length) {
      const opVal = OP_VALUES[toks[idx] - OP_BASE];
      attrs.push(`opacity="${opVal.toFixed(1)}"`);
      idx++;
    }
    return attrs.join(" ");
  };

  while (idx < n) {
    const t = toks[idx++];

    if (t === TOK_GRAD_LIN) {
      if (idx + 6 <= n && toks[idx] >= GSLOT_BASE && toks[idx] < GSLOT_BASE + 4) {
        const slot = toks[idx++] - GSLOT_BASE;
        if (isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3])) {
          const x1 = vx(toks[idx]), y1 = vy(toks[idx + 1]), x2 = vx(toks[idx + 2]), y2 = vy(toks[idx + 3]);
          idx += 4;
          const cols = [];
          while (idx < n && cols.length < 3 && isCol(toks[idx])) {
            cols.push(colStr(toks[idx++]));
          }
          if (cols.length >= 2) {
            const st =
              cols.length === 2
                ? `<stop offset="0%" stop-color="${cols[0]}"/><stop offset="100%" stop-color="${cols[1]}"/>`
                : `<stop offset="0%" stop-color="${cols[0]}"/><stop offset="50%" stop-color="${cols[1]}"/><stop offset="100%" stop-color="${cols[2]}"/>`;
            defsParts.push(
              `<linearGradient id="g${slot}" gradientUnits="userSpaceOnUse" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}">${st}</linearGradient>`
            );
          }
        }
      }
    } else if (t === TOK_GRAD_RAD) {
      if (idx + 5 <= n && toks[idx] >= GSLOT_BASE && toks[idx] < GSLOT_BASE + 4) {
        const slot = toks[idx++] - GSLOT_BASE;
        if (isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2])) {
          const cx = vx(toks[idx]), cy = vy(toks[idx + 1]), r = Math.max(2, vx(toks[idx + 2]));
          idx += 3;
          const cols = [];
          while (idx < n && cols.length < 3 && isCol(toks[idx])) {
            cols.push(colStr(toks[idx++]));
          }
          if (cols.length >= 2) {
            const st =
              cols.length === 2
                ? `<stop offset="0%" stop-color="${cols[0]}"/><stop offset="100%" stop-color="${cols[1]}"/>`
                : `<stop offset="0%" stop-color="${cols[0]}"/><stop offset="50%" stop-color="${cols[1]}"/><stop offset="100%" stop-color="${cols[2]}"/>`;
            defsParts.push(
              `<radialGradient id="g${slot}" gradientUnits="userSpaceOnUse" cx="${cx}" cy="${cy}" r="${r}">${st}</radialGradient>`
            );
          }
        }
      }
    } else if (t === TOK_RECT) {
      const st = readStyle();
      if (idx + 3 < n && isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3])) {
        const x = vx(toks[idx]), y = vy(toks[idx + 1]), w = vx(toks[idx + 2]), h = vy(toks[idx + 3]);
        idx += 4;
        if (w > 0 && h > 0) bodyParts.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" ${st}/>`);
      }
    } else if (t === TOK_RRECT) {
      const st = readStyle();
      if (
        idx + 4 < n &&
        isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3]) && isX(toks[idx + 4])
      ) {
        const x = vx(toks[idx]), y = vy(toks[idx + 1]), w = vx(toks[idx + 2]), h = vy(toks[idx + 3]), rx = vx(toks[idx + 4]);
        idx += 5;
        if (w > 0 && h > 0) bodyParts.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" ${st}/>`);
      }
    } else if (t === TOK_CIRCLE) {
      const st = readStyle();
      if (idx + 2 < n && isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2])) {
        const cx = vx(toks[idx]), cy = vy(toks[idx + 1]), r = vx(toks[idx + 2]);
        idx += 3;
        if (r > 0) bodyParts.push(`<circle cx="${cx}" cy="${cy}" r="${r}" ${st}/>`);
      }
    } else if (t === TOK_ELLIPSE) {
      const st = readStyle();
      if (idx + 3 < n && isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3])) {
        const cx = vx(toks[idx]), cy = vy(toks[idx + 1]), rx = vx(toks[idx + 2]), ry = vy(toks[idx + 3]);
        idx += 4;
        if (rx > 0 && ry > 0) bodyParts.push(`<ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" ${st}/>`);
      }
    } else if (t === TOK_LINE) {
      const st = readStyle(true);
      if (idx + 3 < n && isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3])) {
        const x1 = vx(toks[idx]), y1 = vy(toks[idx + 1]), x2 = vx(toks[idx + 2]), y2 = vy(toks[idx + 3]);
        idx += 4;
        bodyParts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${st}/>`);
      }
    } else if (t === TOK_POLY || t === TOK_PLINE) {
      const st = readStyle();
      const pts = [];
      while (idx + 1 < n && isX(toks[idx]) && isY(toks[idx + 1])) {
        pts.push(`${vx(toks[idx])},${vy(toks[idx + 1])}`);
        idx += 2;
      }
      if (pts.length >= (t === TOK_POLY ? 3 : 2)) {
        const tag = t === TOK_POLY ? "polygon" : "polyline";
        bodyParts.push(`<${tag} points="${pts.join(" ")}" ${st}/>`);
      }
    } else if (t === TOK_PATH) {
      const st = readStyle();
      const dParts = [];
      while (idx < n && toks[idx] >= TOK_P_M && toks[idx] <= TOK_P_Z) {
        const pc = toks[idx++];
        if (pc === TOK_P_M && idx + 1 < n && isX(toks[idx]) && isY(toks[idx + 1])) {
          dParts.push(`M${vx(toks[idx])} ${vy(toks[idx + 1])}`);
          idx += 2;
        } else if (pc === TOK_P_L && idx + 1 < n && isX(toks[idx]) && isY(toks[idx + 1])) {
          dParts.push(`L${vx(toks[idx])} ${vy(toks[idx + 1])}`);
          idx += 2;
        } else if (
          pc === TOK_P_Q &&
          idx + 3 < n && isX(toks[idx]) && isY(toks[idx + 1]) && isX(toks[idx + 2]) && isY(toks[idx + 3])
        ) {
          dParts.push(`Q${vx(toks[idx])} ${vy(toks[idx + 1])} ${vx(toks[idx + 2])} ${vy(toks[idx + 3])}`);
          idx += 4;
        } else if (
          pc === TOK_P_C &&
          idx + 5 < n &&
          isX(toks[idx]) && isY(toks[idx + 1]) &&
          isX(toks[idx + 2]) && isY(toks[idx + 3]) &&
          isX(toks[idx + 4]) && isY(toks[idx + 5])
        ) {
          dParts.push(
            `C${vx(toks[idx])} ${vy(toks[idx + 1])} ${vx(toks[idx + 2])} ${vy(toks[idx + 3])} ${vx(toks[idx + 4])} ${vy(toks[idx + 5])}`
          );
          idx += 6;
        } else if (pc === TOK_P_Z) {
          dParts.push("Z");
        } else {
          break;
        }
      }
      if (dParts.length > 0 && dParts[0].startsWith("M")) {
        bodyParts.push(`<path d="${dParts.join(" ")}" ${st}/>`);
      }
    }
  }

  const defsXml = defsParts.length > 0 ? `<defs>${defsParts.join("")}</defs>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${cw} ${ch}">${defsXml}${bodyParts.join("")}</svg>`;
}

class NativeHeliosWorker {
  constructor(cfgPath, binPath) {
    this.cfgPath = cfgPath;
    this.binPath = binPath;
    this.proc = null;
    this.rl = null;
    this.readyPromise = null;
    this.queue = Promise.resolve();
    this.pendingResolve = null;
    this.pendingReject = null;
    this.activeCount = 0;
  }

  async start() {
    if (this.readyPromise) return this.readyPromise;
    this.readyPromise = new Promise((resolve, reject) => {
      const proc = spawn(NATIVE_EXE, [this.cfgPath, this.binPath], {
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
        env: { ...process.env, OMP_WAIT_POLICY: "ACTIVE" },
      });
      this.proc = proc;

      let stderrBuf = "";
      proc.stderr.on("data", (chunk) => {
        stderrBuf += chunk.toString("utf8");
      });

      const rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
      this.rl = rl;

      let isReady = false;
      rl.on("line", (line) => {
        if (!isReady) {
          if (line.trim() === "READY") {
            isReady = true;
            this._setIdleUnref();
            resolve();
          }
          return;
        }
        if (this.pendingResolve) {
          const res = this.pendingResolve;
          this.pendingResolve = null;
          this.pendingReject = null;
          res(line);
        }
      });

      proc.on("error", (err) => {
        if (!isReady) reject(err);
        if (this.pendingReject) this.pendingReject(err);
      });

      proc.on("exit", (code) => {
        const err = new Error(`helios_infer exited with code ${code}: ${stderrBuf.trim()}`);
        if (!isReady) reject(err);
        if (this.pendingReject) {
          const rej = this.pendingReject;
          this.pendingResolve = null;
          this.pendingReject = null;
          rej(err);
        }
      });

      const cleanup = () => {
        try { proc.stdin.write("QUIT\n"); } catch {}
        try { proc.stdin.end(); } catch {}
        try { proc.kill("SIGKILL"); } catch {}
      };
      process.once("beforeExit", cleanup);
      process.once("exit", cleanup);
      process.once("SIGINT", () => { cleanup(); process.exit(130); });
      process.once("SIGTERM", () => { cleanup(); process.exit(143); });
    });
    return this.readyPromise;
  }

  _setActiveRef() {
    this.activeCount++;
    if (this.proc) {
      this.proc.ref();
      this.proc.stdout?.ref?.();
      this.proc.stderr?.ref?.();
      this.proc.stdin?.ref?.();
    }
  }

  _setIdleUnref() {
    if (this.activeCount > 0) this.activeCount--;
    if (this.activeCount === 0 && this.proc) {
      this.proc.unref();
      this.proc.stdout?.unref?.();
      this.proc.stderr?.unref?.();
      this.proc.stdin?.unref?.();
    }
  }

  sendCommand(cmdLine) {
    const run = async () => {
      await this.start();
      this._setActiveRef();
      try {
        return await new Promise((resolve, reject) => {
          this.pendingResolve = resolve;
          this.pendingReject = reject;
          this.proc.stdin.write(cmdLine + "\n");
        });
      } finally {
        this._setIdleUnref();
      }
    };
    this.queue = this.queue.then(run, run);
    return this.queue;
  }
}

export async function createSvgGenerator(customArtifactsDir = null) {
  const artDir = customArtifactsDir || ARTIFACTS_DIR;
  const vocabPath = path.join(artDir, "vocab.json");
  const cfgPath = path.join(artDir, "config.json");
  const binPath = path.join(artDir, "weights.fp16.bin");
  const metricsPath = path.join(artDir, "metrics.json");

  const vocabJson = JSON.parse(fs.readFileSync(vocabPath, "utf8"));
  const cfgJson = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
  const metricsJson = fs.existsSync(metricsPath) ? JSON.parse(fs.readFileSync(metricsPath, "utf8")) : {};

  const paletteHex = Array.isArray(vocabJson.palette_hex) && vocabJson.palette_hex.length === NUM_PALETTE
    ? vocabJson.palette_hex
    : buildDefaultPaletteHex();

  const tokenizer = new PromptBpeTokenizer(vocabJson);
  const worker = new NativeHeliosWorker(cfgPath, binPath);
  await worker.start();

  const meta = {
    name: metricsJson.name || cfgJson.name || "Helios-G2-50M",
    architecture:
      metricsJson.architecture ||
      "Helios-G2-50M (Zero Attention): 4-Layer BiConvGRU Prompt Encoder + 8-Slot Sigmoid Semantic Extractor -> Dynamic Multi-Slot Hyper-FiLM + 8-Layer Dual-Scale Causal Conv (k=3,k=7) + cuDNN GRU + DeepSeek-V3 Shared & Top-2 of 8 Sigmoid-Routed SwiGLU MoE Decoder",
    tokenizer:
      metricsJson.tokenizer ||
      `Dual-Domain: ${vocabJson.vocab_size}-vocab English Prompt BPE + ${cfgJson.svg_vocab_size || 576}-token Structured SVG Geometry/Color/Gradient AST`,
    paramCount: Number(metricsJson.paramCount ?? cfgJson.param_count),
    valLoss: Number(metricsJson.valLoss ?? 0),
    validSvgRate: Number(metricsJson.validSvgRate ?? 0),
    trainMinutes: Number(metricsJson.trainMinutes ?? 0),
    kaggleKernel: String(metricsJson.kaggleKernel || "kaiferen/svg50m-workspace-neon"),
  };

  return {
    getMeta() {
      return { ...meta };
    },

    _debug: {
      encode: (t) => tokenizer.encode(t),
      decodePrompt: (ids) => tokenizer.decode(ids),
      decodeAst: (ids) => decodeAstToSvg(ids, paletteHex),
      checkPrompt: async (prompt) => {
        const pIds = tokenizer.encode(cleanPromptText(prompt)).slice(0, cfgJson.max_prompt_len || 128);
        return worker.sendCommand(`CHECK ${pIds.length || 1} ${(pIds.length ? pIds : [1]).join(" ")}`);
      },
      checkIds: async (ids) => {
        const pIds = ids.slice(0, cfgJson.max_prompt_len || 128);
        return worker.sendCommand(`CHECK ${pIds.length} ${pIds.join(" ")}`);
      },
    },

    async generate(prompt, options = {}) {
      const t0 = performance.now();
      const temperature = options.temperature !== undefined ? Number(options.temperature) : 0.25;
      const maxTokens = Math.min(384, Math.max(16, Number(options.maxTokens ?? 260)));
      const topP = options.topP !== undefined ? Number(options.topP) : 0.90;
      const seed =
        options.seed !== undefined
          ? (Number(options.seed) >>> 0) || 1
          : ((Math.floor(Math.random() * 0xffffffff) >>> 0) || 1337);

      const cleaned = cleanPromptText(prompt);
      let pIds = tokenizer.encode(cleaned).slice(0, cfgJson.max_prompt_len || 128);
      if (pIds.length === 0) pIds = [1];

      const cmd = `GEN ${temperature.toFixed(4)} ${maxTokens} ${seed} ${topP.toFixed(4)} ${pIds.length} ${pIds.join(" ")}`;
      const line = await worker.sendCommand(cmd);
      const parts = line.trim().split(/\s+/);
      if (parts[0] !== "OK") {
        throw new Error(`Unexpected native worker output: ${line}`);
      }
      const nGen = Number(parts[1]);
      const genIds = new Array(nGen);
      for (let i = 0; i < nGen; i++) {
        genIds[i] = Number(parts[2 + i]);
      }

      const svg = decodeAstToSvg(genIds, paletteHex);
      const latencyMs = Math.round(performance.now() - t0);

      return {
        svg,
        tokensGenerated: nGen,
        latencyMs,
      };
    },
  };
}
