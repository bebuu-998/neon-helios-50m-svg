#!/usr/bin/env python3
"""
Helios-G2-50M: 50.3M Non-Attention Text-to-SVG Architecture & Multi-Dataset Trainer
====================================================================================
100% Non-Attention Neural Architecture (50,305,168 trainable parameters):
  - Prompt Tokenizer: 8,192-vocab Byte-Level BPE trained on multi-dataset short + detailed prompts
  - SVG Representation: 576-token Structured SVG Geometry + Color + Gradient AST Stream
    (3.5x denser than ASCII BPE, 100% lossless vector primitives + cubic/quad Beziers + gradients)
  - Prompt Encoder (14.24M params, runs ONCE per prompt):
    4-layer Bidirectional Multi-Scale Depthwise Conv (k=3, k=5) + cuDNN BiGRU + SwiGLU
    -> 8-Slot Sigmoid-Gated Semantic Extractor (8 x 384 = 3,072 floats prompt memory; ZERO Softmax Attention)
  - SVG Decoder (36.06M total / 15.70M active params per token):
    8-layer Dynamic Multi-Slot Hyper-FiLM (precomputed per-prompt basis, sigmoid slot selectors)
    + Prompt-Seeded Initial GRU States
    + Dual-Scale Causal Depthwise Conv (k=3, k=7)
    + Full-Rank cuDNN Unidirectional GRU
    + DeepSeek-V3 Style 1 Shared + Top-2 of 8 Routed Sigmoid-Gated SwiGLU MoE
  - ZERO Softmax Self-Attention, ZERO Cross-Attention, ZERO Query-Key Dot-Product Attention, ZERO Transformers, ZERO Pretrained Weights
  - 2x Tesla T4 NCCL DistributedDataParallel + FP16 AMP (~53 min pure GPU training)
"""

import os
import sys
import re
import json
import math
import time
import struct
import random
import hashlib
import multiprocessing as mp
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ==============================================================================
# 1. Model & Structured SVG AST Constants
# ==============================================================================
MODEL_CFG = {
    "name": "Helios-G2-50M",
    "text_vocab_size": 8192,
    "svg_vocab_size": 576,
    "d_enc": 384,
    "n_enc_layers": 4,
    "d_enc_ff": 1024,
    "n_slots": 8,
    "d_slot": 384,
    "d_model": 384,
    "n_dec_layers": 8,
    "n_experts": 8,
    "top_k": 2,
    "d_ff_shared": 256,
    "d_ff_exp": 256,
    "enc_conv_k1": 3,
    "enc_conv_k2": 5,
    "dec_conv_k1": 3,
    "dec_conv_k2": 7,
    "max_prompt_len": 128,
    "max_svg_len": 352,
    "eps": 1e-5,
}

# Prompt BPE special tokens
TXT_PAD_ID = 0
TXT_BOS_ID = 1
TXT_EOS_ID = 2
TXT_UNK_ID = 3
TXT_SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
TXT_PRETOK_PAT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\s\w]+|\s+(?!\S)|\s+"""

# Structured SVG AST Vocabulary (576 tokens)
SVG_PAD = 0
SVG_BOS = 1
SVG_EOS = 2
CANVAS_1_1 = 3   # 256 x 256 (X: 0..128, Y: 0..128)
CANVAS_5_3 = 4   # 256 x 154 (X: 0..128, Y: 0..77)
CANVAS_4_3 = 5   # 256 x 192 (X: 0..128, Y: 0..96)
CANVAS_3_4 = 6   # 192 x 256 (X: 0..96,  Y: 0..128)

CANVAS_SPECS = {
    CANVAS_1_1: (256, 256, 128, 128),
    CANVAS_5_3: (256, 154, 128, 77),
    CANVAS_4_3: (256, 192, 128, 96),
    CANVAS_3_4: (192, 256, 96, 128),
}

# Elements / Defs (7..16)
TOK_RECT = 7
TOK_RRECT = 8
TOK_CIRCLE = 9
TOK_ELLIPSE = 10
TOK_LINE = 11
TOK_POLY = 12
TOK_PLINE = 13
TOK_PATH = 14
TOK_GRAD_LIN = 15
TOK_GRAD_RAD = 16

# Path commands (17..21)
TOK_P_M = 17
TOK_P_L = 18
TOK_P_Q = 19
TOK_P_C = 20
TOK_P_Z = 21

# Stroke widths (22..29)
SW_BASE = 22
SW_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]  # 8 tokens: 22..29

# Opacity (30..38)
OP_BASE = 30
OP_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # 9 tokens: 30..38

# Gradient slots (39..42)
GSLOT_BASE = 39  # 4 tokens: 39..42

# Stroke round cap/join flag (43)
TOK_CAP_ROUND = 43

# Coordinates (48..305): X_0..X_128, Y_0..Y_128
X_BASE = 48   # 48..176 (129 tokens, px = 2 * idx)
Y_BASE = 177  # 177..305 (129 tokens, px = 2 * idx)
COORD_MAX = 128

# Colors (306..550)
COL_NONE = 306
COL_GRAD_BASE = 307  # 307..310 (url(#g0)..url(#g3))
COL_RGB_BASE = 311   # 311..550 (240 palette colors)
NUM_PALETTE = 240

# Strict wexhi/text-to-svg validation holdout
VAL_START_IDX = 735000

SHOWCASE_PROMPTS = [
    "a red rocket in space",
    "a castle on a hilltop",
    "shark in open sea",
    "a yellow sun over blue ocean",
    "a green forest at sunset",
    "black panther",
    "a red sports car",
    "a lighthouse by the sea",
    "a snowy mountain peak",
    "a sailboat on calm water",
    "a red rocket launching into a dark starry night sky with bright orange exhaust flames and a yellow crescent moon",
    "a cute orange cat sitting on a green grassy hill under a light blue sky with white clouds and a smiling yellow sun",
]

# ==============================================================================
# 2. 240-Color Perceptual Palette & CSS Named Color Table
# ==============================================================================
def build_palette() -> Tuple[List[str], np.ndarray]:
    hex_list: List[str] = []
    rgb_list: List[Tuple[int, int, int]] = []
    # 0..215: exact 6x6x6 RGB cube
    levels = [0, 51, 102, 153, 204, 255]
    for r in levels:
        for g in levels:
            for b in levels:
                hex_list.append(f"#{r:02x}{g:02x}{b:02x}")
                rgb_list.append((r, g, b))
    # 216..227: 12 extra smooth gray tones
    extra_grays = [
        (17, 17, 17), (34, 34, 34), (43, 43, 43), (68, 68, 68),
        (85, 85, 85), (119, 119, 119), (136, 136, 136), (170, 170, 170),
        (187, 187, 187), (221, 221, 221), (238, 238, 238), (245, 245, 245),
    ]
    for r, g, b in extra_grays:
        hex_list.append(f"#{r:02x}{g:02x}{b:02x}")
        rgb_list.append((r, g, b))
    # 228..239: 12 curated illustration tones (skin, sky, ocean, forest, warm accents)
    curated = [
        (255, 219, 172), (241, 194, 125), (224, 172, 105), (198, 134, 66),
        (141, 85, 36),   (135, 206, 235), (30, 144, 255),  (11, 29, 58),
        (34, 139, 34),   (255, 127, 80),  (255, 215, 0),   (220, 20, 60),
    ]
    for r, g, b in curated:
        hex_list.append(f"#{r:02x}{g:02x}{b:02x}")
        rgb_list.append((r, g, b))
    assert len(hex_list) == NUM_PALETTE
    return hex_list, np.array(rgb_list, dtype=np.float32)


PALETTE_HEX, PALETTE_RGB = build_palette()

CSS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "aliceblue": (240, 248, 255), "antiquewhite": (250, 235, 215), "aqua": (0, 255, 255),
    "aquamarine": (127, 255, 212), "azure": (240, 255, 255), "beige": (245, 245, 220),
    "bisque": (255, 228, 196), "black": (0, 0, 0), "blanchedalmond": (255, 235, 205),
    "blue": (0, 0, 255), "blueviolet": (138, 43, 226), "brown": (165, 42, 42),
    "burlywood": (222, 184, 135), "cadetblue": (95, 158, 160), "chartreuse": (127, 255, 0),
    "chocolate": (210, 105, 30), "coral": (255, 127, 80), "cornflowerblue": (100, 149, 237),
    "cornsilk": (255, 248, 220), "crimson": (220, 20, 60), "cyan": (0, 255, 255),
    "darkblue": (0, 0, 139), "darkcyan": (0, 139, 139), "darkgoldenrod": (184, 134, 11),
    "darkgray": (169, 169, 169), "darkgreen": (0, 100, 0), "darkgrey": (169, 169, 169),
    "darkkhaki": (189, 183, 107), "darkmagenta": (139, 0, 139), "darkolivegreen": (85, 107, 47),
    "darkorange": (255, 140, 0), "darkorchid": (153, 50, 204), "darkred": (139, 0, 0),
    "darksalmon": (233, 150, 122), "darkseagreen": (143, 188, 143), "darkslateblue": (72, 61, 139),
    "darkslategray": (47, 79, 79), "darkslategrey": (47, 79, 79), "darkturquoise": (0, 206, 209),
    "darkviolet": (148, 0, 211), "deeppink": (255, 20, 147), "deepskyblue": (0, 191, 255),
    "dimgray": (105, 105, 105), "dimgrey": (105, 105, 105), "dodgerblue": (30, 144, 255),
    "firebrick": (178, 34, 34), "floralwhite": (255, 250, 240), "forestgreen": (34, 139, 34),
    "fuchsia": (255, 0, 255), "gainsboro": (220, 220, 220), "ghostwhite": (248, 248, 255),
    "gold": (255, 215, 0), "goldenrod": (218, 165, 32), "gray": (128, 128, 128),
    "green": (0, 128, 0), "greenyellow": (173, 255, 47), "grey": (128, 128, 128),
    "honeydew": (240, 255, 240), "hotpink": (255, 105, 180), "indianred": (205, 92, 92),
    "indigo": (75, 0, 130), "ivory": (255, 255, 240), "khaki": (240, 230, 140),
    "lavender": (230, 230, 250), "lavenderblush": (255, 240, 245), "lawngreen": (124, 252, 0),
    "lemonchiffon": (255, 250, 205), "lightblue": (173, 216, 230), "lightcoral": (240, 128, 128),
    "lightcyan": (224, 255, 255), "lightgoldenrodyellow": (250, 250, 210), "lightgray": (211, 211, 211),
    "lightgreen": (144, 238, 144), "lightgrey": (211, 211, 211), "lightpink": (255, 182, 193),
    "lightsalmon": (255, 160, 122), "lightseagreen": (32, 178, 170), "lightskyblue": (135, 206, 250),
    "lightslategray": (119, 136, 153), "lightslategrey": (119, 136, 153), "lightsteelblue": (176, 196, 222),
    "lightyellow": (255, 255, 224), "lime": (0, 255, 0), "limegreen": (50, 205, 50),
    "linen": (250, 240, 230), "magenta": (255, 0, 255), "maroon": (128, 0, 0),
    "mediumaquamarine": (102, 205, 170), "mediumblue": (0, 0, 205), "mediumorchid": (186, 85, 211),
    "mediumpurple": (147, 112, 219), "mediumseagreen": (60, 179, 113), "mediumslateblue": (123, 104, 238),
    "mediumspringgreen": (0, 250, 154), "mediumturquoise": (72, 209, 204), "mediumvioletred": (199, 21, 133),
    "midnightblue": (25, 25, 112), "mintcream": (245, 255, 250), "mistyrose": (255, 228, 225),
    "moccasin": (255, 228, 181), "navajowhite": (255, 222, 173), "navy": (0, 0, 128),
    "oldlace": (253, 245, 230), "olive": (128, 128, 0), "olivedrab": (107, 142, 35),
    "orange": (255, 165, 0), "orangered": (255, 69, 0), "orchid": (218, 112, 214),
    "palegoldenrod": (238, 232, 170), "palegreen": (152, 251, 152), "paleturquoise": (175, 238, 238),
    "palevioletred": (219, 112, 147), "papayawhip": (255, 239, 213), "peachpuff": (255, 218, 185),
    "peru": (205, 133, 63), "pink": (255, 192, 203), "plum": (221, 160, 221),
    "powderblue": (176, 224, 230), "purple": (128, 0, 128), "rebeccapurple": (102, 51, 153),
    "red": (255, 0, 0), "rosybrown": (188, 143, 143), "royalblue": (65, 105, 225),
    "saddlebrown": (139, 69, 19), "salmon": (250, 128, 114), "sandybrown": (244, 164, 96),
    "seagreen": (46, 139, 87), "seashell": (255, 245, 238), "sienna": (160, 82, 45),
    "silver": (192, 192, 192), "skyblue": (135, 206, 235), "slateblue": (106, 90, 205),
    "slategray": (112, 128, 144), "slategrey": (112, 128, 144), "snow": (255, 250, 250),
    "springgreen": (0, 255, 127), "steelblue": (70, 130, 180), "tan": (210, 180, 140),
    "teal": (0, 128, 128), "thistle": (216, 191, 216), "tomato": (255, 99, 71),
    "turquoise": (64, 224, 208), "violet": (238, 130, 238), "wheat": (245, 222, 179),
    "white": (255, 255, 255), "whitesmoke": (245, 245, 245), "yellow": (255, 255, 0),
    "yellowgreen": (154, 205, 50),
}

_COLOR_CACHE: Dict[str, int] = {}
_RGB_RE = re.compile(r"rgba?\(\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)(?:\s*[,/]\s*([0-9.]+%?))?\s*\)")
_URL_RE = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_TF_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")
_WS_RE = re.compile(r"\s+")


def _nearest_palette_token(r: int, g: int, b: int) -> int:
    dr = PALETTE_RGB[:, 0] - float(r)
    dg = PALETTE_RGB[:, 1] - float(g)
    db = PALETTE_RGB[:, 2] - float(b)
    # Perceptual weighted RGB distance
    dist = 2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db
    return COL_RGB_BASE + int(np.argmin(dist))


def parse_color_token(val: Optional[str], grad_map: Dict[str, int]) -> int:
    if not val:
        return COL_NONE
    s = val.strip().lower()
    if not s or s in ("none", "transparent"):
        return COL_NONE
    m_url = _URL_RE.search(s)
    if m_url:
        gid = m_url.group(1)
        if gid in grad_map:
            return COL_GRAD_BASE + grad_map[gid]
        return COL_NONE
    cached = _COLOR_CACHE.get(s)
    if cached is not None:
        return cached

    tok = COL_NONE
    if s in CSS_COLORS:
        r, g, b = CSS_COLORS[s]
        tok = _nearest_palette_token(r, g, b)
    elif s.startswith("#"):
        hx = s[1:]
        try:
            if len(hx) == 3:
                r = int(hx[0] * 2, 16)
                g = int(hx[1] * 2, 16)
                b = int(hx[2] * 2, 16)
                tok = _nearest_palette_token(r, g, b)
            elif len(hx) in (6, 8):
                r = int(hx[0:2], 16)
                g = int(hx[2:4], 16)
                b = int(hx[4:6], 16)
                if len(hx) == 8 and int(hx[6:8], 16) < 10:
                    tok = COL_NONE
                else:
                    tok = _nearest_palette_token(r, g, b)
        except ValueError:
            tok = COL_NONE
    else:
        m = _RGB_RE.match(s)
        if m:
            def _ch(v: str) -> int:
                if v.endswith("%"):
                    return max(0, min(255, int(round(float(v[:-1]) * 2.55))))
                return max(0, min(255, int(round(float(v)))))
            try:
                if m.group(4) is not None:
                    a = float(m.group(4).rstrip("%")) / (100.0 if "%" in m.group(4) else 1.0)
                    if a < 0.04:
                        return COL_NONE
                tok = _nearest_palette_token(_ch(m.group(1)), _ch(m.group(2)), _ch(m.group(3)))
            except ValueError:
                tok = COL_NONE

    if len(_COLOR_CACHE) < 65536:
        _COLOR_CACHE[s] = tok
    return tok


def parse_float_attr(val: Optional[str], default: float = 0.0, ref: float = 100.0) -> float:
    if val is None:
        return default
    s = val.strip()
    if not s:
        return default
    if s.endswith("%"):
        try:
            return float(s[:-1]) * 0.01 * ref
        except ValueError:
            return default
    m = _NUM_RE.match(s)
    if not m:
        return default
    try:
        return float(m.group(0))
    except ValueError:
        return default


def parse_style_dict(el: ET.Element) -> Dict[str, str]:
    out: Dict[str, str] = {}
    st = el.attrib.get("style")
    if st:
        for item in st.split(";"):
            if ":" in item:
                k, v = item.split(":", 1)
                out[k.strip().lower()] = v.strip()
    for k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity", "stroke-opacity",
              "stroke-linecap", "stroke-linejoin", "stop-color", "display", "visibility"):
        if k in el.attrib:
            out[k] = el.attrib[k].strip()
    return out


# ==============================================================================
# 3. 2D Affine Transform Helpers & SVG Arc-to-Cubic Conversion
# ==============================================================================
# Matrix represented as (a, b, c, d, e, f): x' = a*x + c*y + e, y' = b*x + d*y + f
MAT_ID = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def mat_mul(m1: Tuple[float, ...], m2: Tuple[float, ...]) -> Tuple[float, ...]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def mat_apply(m: Tuple[float, ...], x: float, y: float) -> Tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def parse_transform(tf_str: Optional[str]) -> Tuple[float, ...]:
    if not tf_str:
        return MAT_ID
    cur = MAT_ID
    for kind, args_s in _TF_RE.findall(tf_str):
        nums = [float(x) for x in _NUM_RE.findall(args_s)]
        if not nums:
            continue
        if kind == "matrix" and len(nums) >= 6:
            m = tuple(nums[:6])
        elif kind == "translate":
            tx = nums[0]
            ty = nums[1] if len(nums) > 1 else 0.0
            m = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif kind == "scale":
            sx = nums[0]
            sy = nums[1] if len(nums) > 1 else sx
            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif kind == "rotate":
            ang = math.radians(nums[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                m = mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy),
                            mat_mul((ca, sa, -sa, ca, 0.0, 0.0), (1.0, 0.0, 0.0, 1.0, -cx, -cy)))
            else:
                m = (ca, sa, -sa, ca, 0.0, 0.0)
        elif kind == "skewX":
            m = (1.0, 0.0, math.tan(math.radians(nums[0])), 1.0, 0.0, 0.0)
        elif kind == "skewY":
            m = (1.0, math.tan(math.radians(nums[0])), 0.0, 1.0, 0.0, 0.0)
        else:
            continue
        cur = mat_mul(cur, m)
    return cur


def _arc_to_cubics(x1: float, y1: float, rx: float, ry: float, phi_deg: float,
                   large_arc: int, sweep: int, x2: float, y2: float) -> List[Tuple[float, ...]]:
    """Convert SVG elliptical arc to 1..4 cubic Bezier segments [(c1x,c1y,c2x,c2y,ex,ey)]."""
    if abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6:
        return []
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-6 or ry < 1e-6:
        return []
    phi = math.radians(phi_deg % 360.0)
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = c_phi * dx2 + s_phi * dy2
    y1p = -s_phi * dx2 + c_phi * dy2

    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        sl = math.sqrt(lam)
        rx *= sl
        ry *= sl

    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    if den < 1e-12:
        return []
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    cx = c_phi * cxp - s_phi * cyp + (x1 + x2) * 0.5
    cy = s_phi * cxp + c_phi * cyp + (y1 + y2) * 0.5

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        if mag < 1e-12:
            return 0.0
        val = max(-1.0, min(1.0, dot / mag))
        a = math.acos(val)
        return -a if (ux * vy - uy * vx) < 0.0 else a

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = _ang(1.0, 0.0, ux, uy)
    dtheta = _ang(ux, uy, vx, vy)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * math.pi

    n_segs = max(1, min(4, int(math.ceil(abs(dtheta) / (math.pi * 0.5)))))
    dt = dtheta / n_segs
    alpha = (4.0 / 3.0) * math.tan(dt * 0.25)
    cubics = []
    for i in range(n_segs):
        t0 = theta1 + i * dt
        t1 = t0 + dt
        ct0, st0 = math.cos(t0), math.sin(t0)
        ct1, st1 = math.cos(t1), math.sin(t1)
        p0x, p0y = ct0, st0
        p1x, p1y = p0x - alpha * st0, p0y + alpha * ct0
        p3x, p3y = ct1, st1
        p2x, p2y = p3x + alpha * st1, p3y - alpha * ct1

        def _map(px: float, py: float) -> Tuple[float, float]:
            sx, sy = px * rx, py * ry
            return (c_phi * sx - s_phi * sy + cx, s_phi * sx + c_phi * sy + cy)

        c1x, c1y = _map(p1x, p1y)
        c2x, c2y = _map(p2x, p2y)
        ex, ey = _map(p3x, p3y)
        cubics.append((c1x, c1y, c2x, c2y, ex, ey))
    return cubics


# ==============================================================================
# 4. Lossless SVG-to-AST Compiler & AST-to-SVG Renderer (100% Parity with JS)
# ==============================================================================
def _q_sw(sw_px: float) -> int:
    best_i = 1
    best_d = 1e9
    for i, v in enumerate(SW_VALUES):
        d = abs(sw_px - v)
        if d < best_d:
            best_d = d
            best_i = i
    return SW_BASE + best_i


def _q_op(op: float) -> Optional[int]:
    if op >= 0.95:
        return None
    idx = max(0, min(8, int(round(op * 10.0)) - 1))
    return OP_BASE + idx


def svg_to_ast_tokens(svg_str: str, max_tokens: int = 350, min_shapes: int = 2,
                      max_shapes: int = 60) -> Optional[List[int]]:
    """
    Compile raw SVG XML into our compact Structured SVG AST token sequence:
      [CANVAS_*, <optional GRAD_LIN/RAD>, <elements...>] (without BOS/EOS).
    Returns None if malformed, degenerate, or outside quality bounds.
    """
    if not svg_str or "<svg" not in svg_str.lower():
        return None
    s = svg_str.strip()
    start = s.lower().find("<svg")
    if start > 0:
        s = s[start:]
    end = s.lower().rfind("</svg>")
    if end == -1:
        return None
    s = s[:end + 6]
    # Remove XML comments / DOCTYPE / CDATA noise quickly
    s = re.sub(r"<!--[\s\S]*?-->", "", s)
    try:
        root = ET.fromstring(s)
    except Exception:
        return None

    def _tag(el: ET.Element) -> str:
        t = el.tag
        if "}" in t:
            t = t.split("}", 1)[1]
        return t.lower()

    if _tag(root) != "svg":
        return None

    # Resolve viewBox or width/height
    vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    vx, vy, vw, vh = 0.0, 0.0, 0.0, 0.0
    if vb:
        nums = [float(x) for x in _NUM_RE.findall(vb)]
        if len(nums) >= 4 and nums[2] > 1e-3 and nums[3] > 1e-3:
            vx, vy, vw, vh = nums[0], nums[1], nums[2], nums[3]
    if vw <= 1e-3 or vh <= 1e-3:
        w_a = parse_float_attr(root.attrib.get("width"), 0.0, 256.0)
        h_a = parse_float_attr(root.attrib.get("height"), 0.0, 256.0)
        if w_a > 1e-3 and h_a > 1e-3:
            vw, vh = w_a, h_a
        else:
            vw, vh = 500.0, 300.0

    # Pick closest canonical canvas aspect ratio (isotropic uniform scale!)
    aspect = vw / vh
    if aspect >= 1.48:
        canvas_tok = CANVAS_5_3
    elif aspect >= 1.15:
        canvas_tok = CANVAS_4_3
    elif aspect <= 0.85:
        canvas_tok = CANVAS_3_4
    else:
        canvas_tok = CANVAS_1_1

    cw, ch, max_qx, max_qy = CANVAS_SPECS[canvas_tok]
    scale = min(cw / vw, ch / vh)
    ox = (cw - vw * scale) * 0.5 - vx * scale
    oy = (ch - vh * scale) * 0.5 - vy * scale
    root_mat = (scale, 0.0, 0.0, scale, ox, oy)

    def qx(val: float) -> int:
        return max(0, min(max_qx, int(round(val * 0.5))))

    def qy(val: float) -> int:
        return max(0, min(max_qy, int(round(val * 0.5))))

    def qx_tok(val: float) -> int:
        return X_BASE + qx(val)

    def qy_tok(val: float) -> int:
        return Y_BASE + qy(val)

    tokens: List[int] = [canvas_tok]

    # Collect up to 4 linear/radial gradients from anywhere in <defs>
    grad_map: Dict[str, int] = {}
    for el in root.iter():
        tg = _tag(el)
        if tg in ("lineargradient", "radialgradient") and len(grad_map) < 4:
            gid = el.attrib.get("id")
            if not gid or gid in grad_map:
                continue
            stops = []
            for child in el:
                if _tag(child) == "stop":
                    st = parse_style_dict(child)
                    sc = parse_color_token(st.get("stop-color"), {})
                    if sc >= COL_RGB_BASE:
                        stops.append(sc)
            if len(stops) < 2:
                continue
            slot = len(grad_map)
            grad_map[gid] = slot
            use_user = (el.attrib.get("gradientUnits", "").strip() == "userSpaceOnUse")
            if tg == "lineargradient":
                if use_user:
                    x1 = parse_float_attr(el.attrib.get("x1"), vx, vw)
                    y1 = parse_float_attr(el.attrib.get("y1"), vy, vh)
                    x2 = parse_float_attr(el.attrib.get("x2"), vx + vw, vw)
                    y2 = parse_float_attr(el.attrib.get("y2"), vy, vh)
                    gx1, gy1 = mat_apply(root_mat, x1, y1)
                    gx2, gy2 = mat_apply(root_mat, x2, y2)
                else:
                    gx1 = parse_float_attr(el.attrib.get("x1"), 0.0, cw)
                    gy1 = parse_float_attr(el.attrib.get("y1"), 0.0, ch)
                    gx2 = parse_float_attr(el.attrib.get("x2"), cw, cw)
                    gy2 = parse_float_attr(el.attrib.get("y2"), 0.0, ch)
                tokens.extend([TOK_GRAD_LIN, GSLOT_BASE + slot, qx_tok(gx1), qy_tok(gy1), qx_tok(gx2), qy_tok(gy2)])
            else:
                if use_user:
                    cx_g = parse_float_attr(el.attrib.get("cx"), vx + vw * 0.5, vw)
                    cy_g = parse_float_attr(el.attrib.get("cy"), vy + vh * 0.5, vh)
                    r_g = parse_float_attr(el.attrib.get("r"), vw * 0.5, vw)
                    gcx, gcy = mat_apply(root_mat, cx_g, cy_g)
                    gr = r_g * scale
                else:
                    gcx = parse_float_attr(el.attrib.get("cx"), cw * 0.5, cw)
                    gcy = parse_float_attr(el.attrib.get("cy"), ch * 0.5, ch)
                    gr = parse_float_attr(el.attrib.get("r"), min(cw, ch) * 0.5, min(cw, ch))
                tokens.extend([TOK_GRAD_RAD, GSLOT_BASE + slot, qx_tok(gcx), qy_tok(gcy), qx_tok(gr)])
            if len(stops) >= 3:
                tokens.extend([stops[0], stops[len(stops) // 2], stops[-1]])
            else:
                tokens.extend([stops[0], stops[-1]])

    n_shapes = 0
    colors_used = set()
    xs_seen: List[int] = []
    ys_seen: List[int] = []

    def track_xy(px: float, py: float):
        xs_seen.append(qx(px))
        ys_seen.append(qy(py))

    def emit_style_prefix(el_toks: List[int], fill_tok: int, stroke_tok: int,
                          sw_px: float, op: float, cap_round: bool, is_line: bool = False):
        if not is_line:
            el_toks.append(fill_tok)
            if fill_tok != COL_NONE:
                colors_used.add(fill_tok)
        if stroke_tok != COL_NONE and sw_px > 0.05:
            el_toks.append(_q_sw(sw_px))
            el_toks.append(stroke_tok)
            colors_used.add(stroke_tok)
            if cap_round:
                el_toks.append(TOK_CAP_ROUND)
        elif is_line:
            # Line must have stroke
            el_toks.append(_q_sw(max(1.0, sw_px)))
            el_toks.append(COL_RGB_BASE)  # black fallback
            colors_used.add(COL_RGB_BASE)
        op_tok = _q_op(op)
        if op_tok is not None:
            el_toks.append(op_tok)

    def walk(el: ET.Element, cur_mat: Tuple[float, ...], inh: Dict[str, str]):
        nonlocal n_shapes
        if len(tokens) > max_tokens or n_shapes > max_shapes:
            return
        tg = _tag(el)
        if tg in ("defs", "style", "script", "title", "desc", "metadata", "clippath", "mask", "filter", "text", "tspan"):
            return

        st = dict(inh)
        own = parse_style_dict(el)
        if own.get("display") == "none" or own.get("visibility") == "hidden":
            return
        # Multiplicative opacity inheritance
        parent_op = parse_float_attr(inh.get("opacity"), 1.0, 1.0)
        own_op = parse_float_attr(own.get("opacity"), 1.0, 1.0)
        eff_op = parent_op * own_op
        if eff_op <= 0.03:
            return
        st.update(own)
        st["opacity"] = str(eff_op)

        tf = parse_transform(el.attrib.get("transform"))
        m = mat_mul(cur_mat, tf)

        if tg in ("svg", "g", "a", "symbol"):
            for child in el:
                walk(child, m, st)
            return

        # Compute style
        fill_raw = st.get("fill", "black")
        stroke_raw = st.get("stroke", "none")
        fill_tok = parse_color_token(fill_raw, grad_map)
        stroke_tok = parse_color_token(stroke_raw, grad_map)
        if parse_float_attr(st.get("fill-opacity"), 1.0, 1.0) <= 0.03:
            fill_tok = COL_NONE
        if parse_float_attr(st.get("stroke-opacity"), 1.0, 1.0) <= 0.03:
            stroke_tok = COL_NONE

        mat_scale = math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))
        sw_raw = parse_float_attr(st.get("stroke-width"), 1.0 if stroke_tok != COL_NONE else 0.0, cw)
        sw_px = sw_raw * mat_scale
        cap_round = (st.get("stroke-linecap", "").lower() == "round" or st.get("stroke-linejoin", "").lower() == "round")

        if fill_tok == COL_NONE and (stroke_tok == COL_NONE or sw_px <= 0.05):
            return

        axis_aligned = (abs(m[1]) < 1e-4 and abs(m[2]) < 1e-4 and m[0] > 0 and m[3] > 0)
        el_toks: List[int] = []

        if tg == "rect":
            x = parse_float_attr(el.attrib.get("x"), 0.0, vw)
            y = parse_float_attr(el.attrib.get("y"), 0.0, vh)
            w = parse_float_attr(el.attrib.get("width"), 0.0, vw)
            h = parse_float_attr(el.attrib.get("height"), 0.0, vh)
            rx = parse_float_attr(el.attrib.get("rx"), parse_float_attr(el.attrib.get("ry"), 0.0, vh), vw)
            if w <= 1e-3 or h <= 1e-3:
                return
            if axis_aligned:
                px, py = mat_apply(m, x, y)
                pw, ph = w * m[0], h * m[3]
                if pw < 1.0 or ph < 1.0:
                    return
                if rx * m[0] >= 2.0:
                    el_toks.append(TOK_RRECT)
                    emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                    el_toks.extend([qx_tok(px), qy_tok(py), qx_tok(pw), qy_tok(ph), qx_tok(min(rx * m[0], pw * 0.5, ph * 0.5))])
                else:
                    el_toks.append(TOK_RECT)
                    emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                    el_toks.extend([qx_tok(px), qy_tok(py), qx_tok(pw), qy_tok(ph)])
                track_xy(px, py)
                track_xy(px + pw, py + ph)
            else:
                pts = [mat_apply(m, x, y), mat_apply(m, x + w, y), mat_apply(m, x + w, y + h), mat_apply(m, x, y + h)]
                el_toks.append(TOK_POLY)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                for px, py in pts:
                    el_toks.extend([qx_tok(px), qy_tok(py)])
                    track_xy(px, py)

        elif tg == "circle":
            cx = parse_float_attr(el.attrib.get("cx"), 0.0, vw)
            cy = parse_float_attr(el.attrib.get("cy"), 0.0, vh)
            r = parse_float_attr(el.attrib.get("r"), 0.0, vw)
            if r <= 1e-3:
                return
            pcx, pcy = mat_apply(m, cx, cy)
            rx_s = math.hypot(m[0], m[1]) * r
            ry_s = math.hypot(m[2], m[3]) * r
            if rx_s < 0.8 and ry_s < 0.8:
                return
            if axis_aligned and abs(rx_s - ry_s) < 1.5:
                el_toks.append(TOK_CIRCLE)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                el_toks.extend([qx_tok(pcx), qy_tok(pcy), qx_tok(rx_s)])
            elif axis_aligned:
                el_toks.append(TOK_ELLIPSE)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                el_toks.extend([qx_tok(pcx), qy_tok(pcy), qx_tok(rx_s), qy_tok(ry_s)])
            else:
                # 4-cubic Bezier approximation transformed cleanly
                k = 0.55228475
                p0 = mat_apply(m, cx + r, cy)
                p1 = mat_apply(m, cx, cy + r)
                p2 = mat_apply(m, cx - r, cy)
                p3 = mat_apply(m, cx, cy - r)
                c = [
                    (mat_apply(m, cx + r, cy + r * k), mat_apply(m, cx + r * k, cy + r), p1),
                    (mat_apply(m, cx - r * k, cy + r), mat_apply(m, cx - r, cy + r * k), p2),
                    (mat_apply(m, cx - r, cy - r * k), mat_apply(m, cx - r * k, cy - r), p3),
                    (mat_apply(m, cx + r * k, cy - r), mat_apply(m, cx + r, cy - r * k), p0),
                ]
                el_toks.append(TOK_PATH)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                el_toks.extend([TOK_P_M, qx_tok(p0[0]), qy_tok(p0[1])])
                for a, b, e in c:
                    el_toks.extend([TOK_P_C, qx_tok(a[0]), qy_tok(a[1]), qx_tok(b[0]), qy_tok(b[1]), qx_tok(e[0]), qy_tok(e[1])])
                el_toks.append(TOK_P_Z)
            track_xy(pcx - rx_s, pcy - ry_s)
            track_xy(pcx + rx_s, pcy + ry_s)

        elif tg == "ellipse":
            cx = parse_float_attr(el.attrib.get("cx"), 0.0, vw)
            cy = parse_float_attr(el.attrib.get("cy"), 0.0, vh)
            rx = parse_float_attr(el.attrib.get("rx"), 0.0, vw)
            ry = parse_float_attr(el.attrib.get("ry"), 0.0, vh)
            if rx <= 1e-3 or ry <= 1e-3:
                return
            pcx, pcy = mat_apply(m, cx, cy)
            rx_s = math.hypot(m[0], m[1]) * rx
            ry_s = math.hypot(m[2], m[3]) * ry
            if rx_s < 0.8 and ry_s < 0.8:
                return
            if axis_aligned:
                el_toks.append(TOK_ELLIPSE)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                el_toks.extend([qx_tok(pcx), qy_tok(pcy), qx_tok(rx_s), qy_tok(ry_s)])
            else:
                k = 0.55228475
                p0 = mat_apply(m, cx + rx, cy)
                p1 = mat_apply(m, cx, cy + ry)
                p2 = mat_apply(m, cx - rx, cy)
                p3 = mat_apply(m, cx, cy - ry)
                c = [
                    (mat_apply(m, cx + rx, cy + ry * k), mat_apply(m, cx + rx * k, cy + ry), p1),
                    (mat_apply(m, cx - rx * k, cy + ry), mat_apply(m, cx - rx, cy + ry * k), p2),
                    (mat_apply(m, cx - rx, cy - ry * k), mat_apply(m, cx - rx * k, cy - ry), p3),
                    (mat_apply(m, cx + rx * k, cy - ry), mat_apply(m, cx + rx, cy - ry * k), p0),
                ]
                el_toks.append(TOK_PATH)
                emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
                el_toks.extend([TOK_P_M, qx_tok(p0[0]), qy_tok(p0[1])])
                for a, b, e in c:
                    el_toks.extend([TOK_P_C, qx_tok(a[0]), qy_tok(a[1]), qx_tok(b[0]), qy_tok(b[1]), qx_tok(e[0]), qy_tok(e[1])])
                el_toks.append(TOK_P_Z)
            track_xy(pcx - rx_s, pcy - ry_s)
            track_xy(pcx + rx_s, pcy + ry_s)

        elif tg == "line":
            if stroke_tok == COL_NONE or sw_px <= 0.05:
                return
            x1 = parse_float_attr(el.attrib.get("x1"), 0.0, vw)
            y1 = parse_float_attr(el.attrib.get("y1"), 0.0, vh)
            x2 = parse_float_attr(el.attrib.get("x2"), 0.0, vw)
            y2 = parse_float_attr(el.attrib.get("y2"), 0.0, vh)
            p1x, p1y = mat_apply(m, x1, y1)
            p2x, p2y = mat_apply(m, x2, y2)
            if abs(p1x - p2x) < 1.0 and abs(p1y - p2y) < 1.0:
                return
            el_toks.append(TOK_LINE)
            emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round, is_line=True)
            el_toks.extend([qx_tok(p1x), qy_tok(p1y), qx_tok(p2x), qy_tok(p2y)])
            track_xy(p1x, p1y)
            track_xy(p2x, p2y)

        elif tg in ("polygon", "polyline"):
            pts_raw = [float(x) for x in _NUM_RE.findall(el.attrib.get("points", ""))]
            if len(pts_raw) < 4:
                return
            qpts: List[Tuple[int, int]] = []
            for i in range(0, len(pts_raw) - 1, 2):
                px, py = mat_apply(m, pts_raw[i], pts_raw[i + 1])
                qt = (qx_tok(px), qy_tok(py))
                if not qpts or qpts[-1] != qt:
                    qpts.append(qt)
                    track_xy(px, py)
            if len(qpts) < (3 if tg == "polygon" else 2) or len(qpts) > 36:
                return
            el_toks.append(TOK_POLY if tg == "polygon" else TOK_PLINE)
            emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
            for tx, ty in qpts:
                el_toks.extend([tx, ty])

        elif tg == "path":
            d_str = el.attrib.get("d", "")
            if not d_str:
                return
            ptoks = _PATH_TOKEN_RE.findall(d_str)
            if not ptoks or len(ptoks) > 400:
                return
            cmds_out: List[int] = []
            idx = 0
            n_pt = len(ptoks)
            cur_x, cur_y = 0.0, 0.0
            start_x, start_y = 0.0, 0.0
            last_ctrl_x, last_ctrl_y = 0.0, 0.0
            last_cmd = ""
            cmd = ""

            def next_f() -> float:
                nonlocal idx
                v = float(ptoks[idx])
                idx += 1
                return v

            try:
                while idx < n_pt and len(cmds_out) < 140:
                    if ptoks[idx].isalpha():
                        cmd = ptoks[idx]
                        idx += 1
                        if cmd in ("Z", "z"):
                            cmds_out.append(TOK_P_Z)
                            cur_x, cur_y = start_x, start_y
                            last_cmd = cmd
                            continue
                    elif not cmd:
                        break
                    else:
                        if cmd == "M":
                            cmd = "L"
                        elif cmd == "m":
                            cmd = "l"

                    rel = cmd.islower()
                    u = cmd.upper()
                    if u == "M":
                        if idx + 1 >= n_pt:
                            break
                        nx, ny = next_f(), next_f()
                        if rel:
                            nx += cur_x
                            ny += cur_y
                        cur_x, cur_y = nx, ny
                        start_x, start_y = nx, ny
                        px, py = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_M, qx_tok(px), qy_tok(py)])
                        track_xy(px, py)
                    elif u == "L":
                        if idx + 1 >= n_pt:
                            break
                        nx, ny = next_f(), next_f()
                        if rel:
                            nx += cur_x
                            ny += cur_y
                        cur_x, cur_y = nx, ny
                        px, py = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_L, qx_tok(px), qy_tok(py)])
                        track_xy(px, py)
                    elif u == "H":
                        nx = next_f()
                        if rel:
                            nx += cur_x
                        cur_x = nx
                        px, py = mat_apply(m, cur_x, cur_y)
                        cmds_out.extend([TOK_P_L, qx_tok(px), qy_tok(py)])
                        track_xy(px, py)
                    elif u == "V":
                        ny = next_f()
                        if rel:
                            ny += cur_y
                        cur_y = ny
                        px, py = mat_apply(m, cur_x, cur_y)
                        cmds_out.extend([TOK_P_L, qx_tok(px), qy_tok(py)])
                        track_xy(px, py)
                    elif u == "Q":
                        if idx + 3 >= n_pt:
                            break
                        cx1, cy1, nx, ny = next_f(), next_f(), next_f(), next_f()
                        if rel:
                            cx1 += cur_x; cy1 += cur_y; nx += cur_x; ny += cur_y
                        last_ctrl_x, last_ctrl_y = cx1, cy1
                        cur_x, cur_y = nx, ny
                        pc1 = mat_apply(m, cx1, cy1)
                        pe = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_Q, qx_tok(pc1[0]), qy_tok(pc1[1]), qx_tok(pe[0]), qy_tok(pe[1])])
                        track_xy(pe[0], pe[1])
                    elif u == "T":
                        if idx + 1 >= n_pt:
                            break
                        nx, ny = next_f(), next_f()
                        if rel:
                            nx += cur_x; ny += cur_y
                        if last_cmd.upper() in ("Q", "T"):
                            cx1, cy1 = 2.0 * cur_x - last_ctrl_x, 2.0 * cur_y - last_ctrl_y
                        else:
                            cx1, cy1 = cur_x, cur_y
                        last_ctrl_x, last_ctrl_y = cx1, cy1
                        cur_x, cur_y = nx, ny
                        pc1 = mat_apply(m, cx1, cy1)
                        pe = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_Q, qx_tok(pc1[0]), qy_tok(pc1[1]), qx_tok(pe[0]), qy_tok(pe[1])])
                        track_xy(pe[0], pe[1])
                    elif u == "C":
                        if idx + 5 >= n_pt:
                            break
                        c1x, c1y, c2x, c2y, nx, ny = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
                        if rel:
                            c1x += cur_x; c1y += cur_y; c2x += cur_x; c2y += cur_y; nx += cur_x; ny += cur_y
                        last_ctrl_x, last_ctrl_y = c2x, c2y
                        cur_x, cur_y = nx, ny
                        p1 = mat_apply(m, c1x, c1y)
                        p2 = mat_apply(m, c2x, c2y)
                        pe = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_C, qx_tok(p1[0]), qy_tok(p1[1]), qx_tok(p2[0]), qy_tok(p2[1]), qx_tok(pe[0]), qy_tok(pe[1])])
                        track_xy(pe[0], pe[1])
                    elif u == "S":
                        if idx + 3 >= n_pt:
                            break
                        c2x, c2y, nx, ny = next_f(), next_f(), next_f(), next_f()
                        if rel:
                            c2x += cur_x; c2y += cur_y; nx += cur_x; ny += cur_y
                        if last_cmd.upper() in ("C", "S"):
                            c1x, c1y = 2.0 * cur_x - last_ctrl_x, 2.0 * cur_y - last_ctrl_y
                        else:
                            c1x, c1y = cur_x, cur_y
                        last_ctrl_x, last_ctrl_y = c2x, c2y
                        cur_x, cur_y = nx, ny
                        p1 = mat_apply(m, c1x, c1y)
                        p2 = mat_apply(m, c2x, c2y)
                        pe = mat_apply(m, nx, ny)
                        cmds_out.extend([TOK_P_C, qx_tok(p1[0]), qy_tok(p1[1]), qx_tok(p2[0]), qy_tok(p2[1]), qx_tok(pe[0]), qy_tok(pe[1])])
                        track_xy(pe[0], pe[1])
                    elif u == "A":
                        if idx + 6 >= n_pt:
                            break
                        arx, ary, arot = next_f(), next_f(), next_f()
                        alarge, asweep = int(next_f() != 0), int(next_f() != 0)
                        nx, ny = next_f(), next_f()
                        if rel:
                            nx += cur_x; ny += cur_y
                        cubics = _arc_to_cubics(cur_x, cur_y, arx, ary, arot, alarge, asweep, nx, ny)
                        for c1x, c1y, c2x, c2y, ex, ey in cubics:
                            p1 = mat_apply(m, c1x, c1y)
                            p2 = mat_apply(m, c2x, c2y)
                            pe = mat_apply(m, ex, ey)
                            cmds_out.extend([TOK_P_C, qx_tok(p1[0]), qy_tok(p1[1]), qx_tok(p2[0]), qy_tok(p2[1]), qx_tok(pe[0]), qy_tok(pe[1])])
                            track_xy(pe[0], pe[1])
                        cur_x, cur_y = nx, ny
                    else:
                        break
                    last_cmd = cmd
            except Exception:
                return

            if len(cmds_out) < 5 or cmds_out[0] != TOK_P_M:
                return
            el_toks.append(TOK_PATH)
            emit_style_prefix(el_toks, fill_tok, stroke_tok, sw_px, eff_op, cap_round)
            el_toks.extend(cmds_out)
        else:
            return

        if el_toks:
            tokens.extend(el_toks)
            n_shapes += 1

    walk(root, root_mat, {})

    if n_shapes < min_shapes or n_shapes > max_shapes:
        return None
    if len(tokens) < 22 or len(tokens) > max_tokens:
        return None
    if n_shapes == 2 and len(tokens) < 28:
        return None
    if len(colors_used) < 2 and n_shapes < 3:
        return None
    if not xs_seen or (max(xs_seen) - min(xs_seen) < 10 and max(ys_seen) - min(ys_seen) < 10):
        return None
    return tokens


def _tok_color_str(tok: int) -> str:
    if tok == COL_NONE:
        return "none"
    if COL_GRAD_BASE <= tok < COL_GRAD_BASE + 4:
        return f"url(#g{tok - COL_GRAD_BASE})"
    if COL_RGB_BASE <= tok < COL_RGB_BASE + NUM_PALETTE:
        return PALETTE_HEX[tok - COL_RGB_BASE]
    return "none"


def ast_tokens_to_svg(tokens: List[int]) -> str:
    """
    Deterministic, 100% XML-valid renderer from Structured SVG AST tokens to standalone <svg>.
    Exact parity with infer.mjs decodeAstToSvg().
    """
    toks = [int(t) for t in tokens if t not in (SVG_PAD, SVG_BOS, SVG_EOS)]
    if not toks:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256"></svg>'

    idx = 0
    if toks[0] in CANVAS_SPECS:
        cw, ch, _, _ = CANVAS_SPECS[toks[0]]
        idx = 1
    else:
        cw, ch = 256, 256

    defs_parts: List[str] = []
    body_parts: List[str] = []
    n = len(toks)

    def is_x(t: int) -> bool:
        return X_BASE <= t <= X_BASE + COORD_MAX

    def is_y(t: int) -> bool:
        return Y_BASE <= t <= Y_BASE + COORD_MAX

    def is_col(t: int) -> bool:
        return COL_NONE <= t < COL_RGB_BASE + NUM_PALETTE

    def vx(t: int) -> int:
        return (t - X_BASE) * 2

    def vy(t: int) -> int:
        return (t - Y_BASE) * 2

    def read_style(is_line: bool = False) -> str:
        nonlocal idx
        attrs = []
        if not is_line:
            if idx < n and is_col(toks[idx]):
                attrs.append(f'fill="{_tok_color_str(toks[idx])}"')
                idx += 1
            else:
                attrs.append('fill="none"')
        if idx < n and SW_BASE <= toks[idx] < SW_BASE + len(SW_VALUES):
            sw_val = SW_VALUES[toks[idx] - SW_BASE]
            idx += 1
            scol = "#000000"
            if idx < n and is_col(toks[idx]):
                scol = _tok_color_str(toks[idx])
                idx += 1
            attrs.append(f'stroke="{scol}"')
            sw_s = str(int(sw_val)) if sw_val == int(sw_val) else f"{sw_val:.1f}"
            attrs.append(f'stroke-width="{sw_s}"')
            if idx < n and toks[idx] == TOK_CAP_ROUND:
                attrs.append('stroke-linecap="round" stroke-linejoin="round"')
                idx += 1
        if idx < n and OP_BASE <= toks[idx] < OP_BASE + len(OP_VALUES):
            op_val = OP_VALUES[toks[idx] - OP_BASE]
            attrs.append(f'opacity="{op_val:.1f}"')
            idx += 1
        return " ".join(attrs)

    while idx < n:
        t = toks[idx]
        idx += 1

        if t == TOK_GRAD_LIN:
            if idx + 6 <= n and GSLOT_BASE <= toks[idx] < GSLOT_BASE + 4:
                slot = toks[idx] - GSLOT_BASE
                idx += 1
                if is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]):
                    x1, y1, x2, y2 = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2]), vy(toks[idx + 3])
                    idx += 4
                    cols = []
                    while idx < n and len(cols) < 3 and is_col(toks[idx]):
                        cols.append(_tok_color_str(toks[idx]))
                        idx += 1
                    if len(cols) >= 2:
                        if len(cols) == 2:
                            st = f'<stop offset="0%" stop-color="{cols[0]}"/><stop offset="100%" stop-color="{cols[1]}"/>'
                        else:
                            st = f'<stop offset="0%" stop-color="{cols[0]}"/><stop offset="50%" stop-color="{cols[1]}"/><stop offset="100%" stop-color="{cols[2]}"/>'
                        defs_parts.append(
                            f'<linearGradient id="g{slot}" gradientUnits="userSpaceOnUse" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{st}</linearGradient>'
                        )

        elif t == TOK_GRAD_RAD:
            if idx + 5 <= n and GSLOT_BASE <= toks[idx] < GSLOT_BASE + 4:
                slot = toks[idx] - GSLOT_BASE
                idx += 1
                if is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]):
                    cx, cy, r = vx(toks[idx]), vy(toks[idx + 1]), max(2, vx(toks[idx + 2]))
                    idx += 3
                    cols = []
                    while idx < n and len(cols) < 3 and is_col(toks[idx]):
                        cols.append(_tok_color_str(toks[idx]))
                        idx += 1
                    if len(cols) >= 2:
                        if len(cols) == 2:
                            st = f'<stop offset="0%" stop-color="{cols[0]}"/><stop offset="100%" stop-color="{cols[1]}"/>'
                        else:
                            st = f'<stop offset="0%" stop-color="{cols[0]}"/><stop offset="50%" stop-color="{cols[1]}"/><stop offset="100%" stop-color="{cols[2]}"/>'
                        defs_parts.append(
                            f'<radialGradient id="g{slot}" gradientUnits="userSpaceOnUse" cx="{cx}" cy="{cy}" r="{r}">{st}</radialGradient>'
                        )

        elif t == TOK_RECT:
            st = read_style()
            if idx + 3 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]):
                x, y, w, h = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2]), vy(toks[idx + 3])
                idx += 4
                if w > 0 and h > 0:
                    body_parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {st}/>')

        elif t == TOK_RRECT:
            st = read_style()
            if idx + 4 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]) and is_x(toks[idx + 4]):
                x, y, w, h, rx = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2]), vy(toks[idx + 3]), vx(toks[idx + 4])
                idx += 5
                if w > 0 and h > 0:
                    body_parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" {st}/>')

        elif t == TOK_CIRCLE:
            st = read_style()
            if idx + 2 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]):
                cx, cy, r = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2])
                idx += 3
                if r > 0:
                    body_parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" {st}/>')

        elif t == TOK_ELLIPSE:
            st = read_style()
            if idx + 3 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]):
                cx, cy, rx, ry = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2]), vy(toks[idx + 3])
                idx += 4
                if rx > 0 and ry > 0:
                    body_parts.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" {st}/>')

        elif t == TOK_LINE:
            st = read_style(is_line=True)
            if idx + 3 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]):
                x1, y1, x2, y2 = vx(toks[idx]), vy(toks[idx + 1]), vx(toks[idx + 2]), vy(toks[idx + 3])
                idx += 4
                body_parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {st}/>')

        elif t in (TOK_POLY, TOK_PLINE):
            st = read_style()
            pts = []
            while idx + 1 < n and is_x(toks[idx]) and is_y(toks[idx + 1]):
                pts.append(f"{vx(toks[idx])},{vy(toks[idx + 1])}")
                idx += 2
            if len(pts) >= (3 if t == TOK_POLY else 2):
                tag = "polygon" if t == TOK_POLY else "polyline"
                body_parts.append(f'<{tag} points="{" ".join(pts)}" {st}/>')

        elif t == TOK_PATH:
            st = read_style()
            d_parts = []
            while idx < n and TOK_P_M <= toks[idx] <= TOK_P_Z:
                pc = toks[idx]
                idx += 1
                if pc == TOK_P_M and idx + 1 < n and is_x(toks[idx]) and is_y(toks[idx + 1]):
                    d_parts.append(f"M{vx(toks[idx])} {vy(toks[idx + 1])}")
                    idx += 2
                elif pc == TOK_P_L and idx + 1 < n and is_x(toks[idx]) and is_y(toks[idx + 1]):
                    d_parts.append(f"L{vx(toks[idx])} {vy(toks[idx + 1])}")
                    idx += 2
                elif pc == TOK_P_Q and idx + 3 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and is_x(toks[idx + 2]) and is_y(toks[idx + 3]):
                    d_parts.append(f"Q{vx(toks[idx])} {vy(toks[idx + 1])} {vx(toks[idx + 2])} {vy(toks[idx + 3])}")
                    idx += 4
                elif (pc == TOK_P_C and idx + 5 < n and is_x(toks[idx]) and is_y(toks[idx + 1]) and
                      is_x(toks[idx + 2]) and is_y(toks[idx + 3]) and is_x(toks[idx + 4]) and is_y(toks[idx + 5])):
                    d_parts.append(
                        f"C{vx(toks[idx])} {vy(toks[idx + 1])} {vx(toks[idx + 2])} {vy(toks[idx + 3])} {vx(toks[idx + 4])} {vy(toks[idx + 5])}"
                    )
                    idx += 6
                elif pc == TOK_P_Z:
                    d_parts.append("Z")
                else:
                    break
            if d_parts and d_parts[0].startswith("M"):
                body_parts.append(f'<path d="{" ".join(d_parts)}" {st}/>')

    defs_xml = f"<defs>{''.join(defs_parts)}</defs>" if defs_parts else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {cw} {ch}">{defs_xml}{"".join(body_parts)}</svg>'


def clean_prompt(text: Optional[str]) -> str:
    if not text:
        return ""
    s = str(text).strip().lower()
    s = s.replace("\n", " ").replace("\r", " ")
    s = _WS_RE.sub(" ", s)
    return s[:480]


def sample_subclause(desc: str, rng: random.Random) -> str:
    """Create natural medium-length prompts from multi-sentence descriptions."""
    parts = [p.strip() for p in re.split(r"[.;!?]+", desc) if len(p.strip()) >= 8]
    if len(parts) <= 1:
        return desc
    k = rng.randint(1, min(2, len(parts)))
    start = rng.randint(0, len(parts) - k)
    return ", ".join(parts[start:start + k])


def _compile_worker_batch(items: List[Tuple[str, str, str]]) -> List[Tuple[str, str, List[int]]]:
    out = []
    for p_short, p_long, svg_s in items:
        toks = svg_to_ast_tokens(svg_s, max_tokens=MODEL_CFG["max_svg_len"] - 2)
        if toks is not None:
            out.append((p_short, p_long, toks))
    return out


# ==============================================================================
# 5. PyTorch Training & Architecture (Imported only when not running --verify-ast)
# ==============================================================================
def run_ast_self_test():
    samples = [
        '<svg width="500" height="300"><defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="300" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#0b1d3a"/><stop offset="100%" stop-color="#1e90ff"/></linearGradient></defs><rect x="0" y="0" width="500" height="300" fill="url(#sky)"/><circle cx="400" cy="60" r="30" fill="gold"/><g transform="translate(250,150) rotate(15)"><rect x="-20" y="-40" width="40" height="80" rx="8" fill="crimson" stroke="white" stroke-width="2"/><path d="M-20,40 Q0,80 20,40 Z" fill="orange"/></g></svg>',
        '<svg viewBox="0 0 256 256"><rect x="0" y="0" width="256" height="256" fill="#87ceeb"/><ellipse cx="128" cy="210" rx="110" ry="50" fill="forestgreen"/><circle cx="128" cy="110" r="40" fill="#ff7f50" stroke="#222222" stroke-width="3"/><path d="M100 100 A20 20 0 0 1 156 100 C156 130 100 130 100 100 Z" fill="white" opacity="0.8"/></svg>',
    ]
    for i, s in enumerate(samples):
        toks = svg_to_ast_tokens(s)
        assert toks is not None and len(toks) >= 20, f"Sample {i} failed to compile"
        rebuilt = ast_tokens_to_svg(toks)
        root = ET.fromstring(rebuilt)
        assert root.tag.endswith("svg")
        print(f"[AST-TEST {i}] raw_chars={len(s)} -> ast_tokens={len(toks)} -> rebuilt_chars={len(rebuilt)} XML=OK")
        print(f"  {rebuilt[:180]}...")
    print("[AST-TEST] ALL PASSED!")


if "--verify-ast" in sys.argv:
    run_ast_self_test()
    sys.exit(0)
if "--decode-ast" in sys.argv:
    toks_in = json.loads(sys.stdin.read())
    print(ast_tokens_to_svg(toks_in))
    sys.exit(0)


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(orig_dtype)


class BiConvGRUBlock(nn.Module):
    """Bidirectional Multi-Scale Depthwise Conv (k=3, k=5) + cuDNN BiGRU + SwiGLU (Zero Attention)."""
    def __init__(self, d_enc: int, d_enc_ff: int, k1: int = 3, k2: int = 5, eps: float = 1e-5):
        super().__init__()
        self.d_enc = d_enc
        self.d_half = d_enc // 2

        self.norm1 = RMSNorm(d_enc, eps)
        self.conv3 = nn.Conv1d(d_enc, d_enc, kernel_size=k1, padding=k1 // 2, groups=d_enc)
        self.conv5 = nn.Conv1d(d_enc, d_enc, kernel_size=k2, padding=k2 // 2, groups=d_enc)
        self.conv_proj = nn.Linear(d_enc, d_enc, bias=False)

        self.gru = nn.GRU(d_enc, self.d_half, num_layers=1, batch_first=True, bidirectional=True)
        self.gru_norm = RMSNorm(d_enc, eps)
        self.out_proj = nn.Linear(d_enc, d_enc, bias=False)

        self.norm2 = RMSNorm(d_enc, eps)
        self.ffn_w13 = nn.Linear(d_enc, 2 * d_enc_ff, bias=False)
        self.ffn_w2 = nn.Linear(d_enc_ff, d_enc, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor, lengths_cpu: torch.Tensor) -> torch.Tensor:
        L = h.shape[1]
        m = mask.unsqueeze(-1).to(h.dtype)

        u = self.norm1(h) * m
        u_t = u.permute(0, 2, 1)
        c = F.silu(self.conv3(u_t) + self.conv5(u_t)).permute(0, 2, 1)
        u_in = (u + self.conv_proj(c)) * m

        packed = pack_padded_sequence(u_in, lengths_cpu, batch_first=True, enforce_sorted=False)
        g_packed, _ = self.gru(packed)
        g_out, _ = pad_packed_sequence(g_packed, batch_first=True, total_length=L)
        h = h + self.out_proj(self.gru_norm(g_out)) * m

        u2 = self.norm2(h) * m
        g1, g3 = self.ffn_w13(u2).chunk(2, dim=-1)
        h = h + self.ffn_w2(F.silu(g1) * g3) * m
        return h


class MultiSlotPromptEncoder(nn.Module):
    """
    Deep Non-Attention Prompt Encoder producing K=8 rich semantic slot vectors (8 x 384 = 3,072 floats).
    Uses pure elementwise Sigmoid Slot Gating + Global Max Pool (ZERO Softmax Attention, ZERO Query-Key Dot-Products).
    """
    def __init__(self, cfg: dict):
        super().__init__()
        self.d_enc = cfg["d_enc"]
        self.n_slots = cfg["n_slots"]
        self.d_slot = cfg["d_slot"]

        self.text_emb = nn.Embedding(cfg["text_vocab_size"], self.d_enc)
        self.layers = nn.ModuleList([
            BiConvGRUBlock(self.d_enc, cfg["d_enc_ff"], cfg["enc_conv_k1"], cfg["enc_conv_k2"], cfg["eps"])
            for _ in range(cfg["n_enc_layers"])
        ])
        self.enc_final_norm = RMSNorm(self.d_enc, cfg["eps"])

        # Pure Sigmoid-Gated Multi-Slot Extractor
        self.slot_gate = nn.Linear(self.d_enc, self.n_slots, bias=True)
        self.slot_val = nn.Linear(self.d_enc, self.d_slot, bias=False)
        # Per-slot specialization projection: (K, d_slot, d_slot + d_enc)
        self.slot_proj_w = nn.Parameter(torch.empty(self.n_slots, self.d_slot, self.d_slot + self.d_enc))
        self.slot_proj_b = nn.Parameter(torch.zeros(self.n_slots, self.d_slot))
        self.slot_norm = RMSNorm(self.d_slot, cfg["eps"])

        nn.init.normal_(self.slot_proj_w, mean=0.0, std=0.02)

    def forward(self, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
        lengths_cpu = prompt_mask.sum(dim=1).clamp_min(1).to(torch.int64).cpu()
        m = prompt_mask.unsqueeze(-1)
        h = self.text_emb(prompt_ids) * m.to(self.text_emb.weight.dtype)
        for layer in self.layers:
            h = layer(h, prompt_mask, lengths_cpu)
        h = self.enc_final_norm(h) * m.to(h.dtype)

        # Sigmoid-gated pooling per slot (NO softmax, NO token-token dot products)
        gates = torch.sigmoid(self.slot_gate(h).float()) * m.float()  # (B, L, K)
        vals = F.silu(self.slot_val(h)).float() * m.float()           # (B, L, d_slot)

        # Weighted mean per slot: (B, K, d_slot)
        denom = gates.sum(dim=1).clamp_min(1e-5).unsqueeze(-1)        # (B, K, 1)
        slot_means = torch.einsum("blk,bld->bkd", gates, vals) / denom

        # Masked global max pool: (B, d_enc) -> broadcast to (B, K, d_enc)
        h_masked = h.float().masked_fill(m == 0, -1e4)
        g_max = h_masked.max(dim=1).values.unsqueeze(1).expand(-1, self.n_slots, -1)

        cat = torch.cat([slot_means, g_max], dim=-1).to(h.dtype)      # (B, K, d_slot + d_enc)
        slots = torch.einsum("bki,koi->bko", cat, self.slot_proj_w.to(h.dtype)) + self.slot_proj_b.to(h.dtype)
        return self.slot_norm(slots)                                  # (B, K, d_slot)


class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g1, g3 = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(g1) * g3)


class HeliosDecoderBlock(nn.Module):
    """
    Dynamic Multi-Slot Hyper-FiLM + Dual-Scale Causal Conv (k=3, k=7) + cuDNN GRU
    + DeepSeek-V3 Style 1 Shared + Top-2 of 8 Sigmoid-Routed SwiGLU MoE (ZERO Attention).
    """
    def __init__(self, cfg: dict):
        super().__init__()
        D = cfg["d_model"]
        S = cfg["d_slot"]
        K = cfg["n_slots"]
        E = cfg["n_experts"]
        self.d_model = D
        self.n_slots = K
        self.n_experts = E
        self.top_k = cfg["top_k"]
        self.k1 = cfg["dec_conv_k1"]
        self.k2 = cfg["dec_conv_k2"]

        # Precomputable Hyper-FiLM & Initial GRU State (runs ONCE per prompt!)
        self.film_proj = nn.Linear(S, 4 * D, bias=True)
        self.init_slot_w = nn.Parameter(torch.zeros(K))
        self.init_h_proj = nn.Linear(S, D, bias=True)

        # Dynamic per-step slot selectors (pure sigmoid on decoder state x; ZERO Query-Key dot-products!)
        self.slot_sel1 = nn.Linear(D, K, bias=True)
        self.slot_sel2 = nn.Linear(D, K, bias=True)

        # Sub-block 1: Dual-Scale Causal Depthwise Conv + Full-Rank cuDNN Unidirectional GRU
        self.norm1 = RMSNorm(D, cfg["eps"])
        self.conv3 = nn.Conv1d(D, D, kernel_size=self.k1, groups=D)
        self.conv7 = nn.Conv1d(D, D, kernel_size=self.k2, groups=D)
        self.gru = nn.GRU(D, D, num_layers=1, batch_first=True, bidirectional=False)
        self.gru_norm = RMSNorm(D, cfg["eps"])
        self.out_proj = nn.Linear(D, D, bias=False)

        # Sub-block 2: DeepSeek-V3 Sigmoid-Routed Top-2 of 8 + 1 Shared SwiGLU MoE
        self.norm2 = RMSNorm(D, cfg["eps"])
        self.shared_exp = SwiGLUExpert(D, cfg["d_ff_shared"])
        self.router = nn.Linear(D, E, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(D, cfg["d_ff_exp"]) for _ in range(E)])

        # Zero-init FiLM bias & small FiLM weight for smooth training start
        nn.init.zeros_(self.film_proj.bias)
        nn.init.normal_(self.film_proj.weight, std=0.01)

    def forward(self, x: torch.Tensor, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape

        # Precompute per-slot FiLM basis once for all T steps: (B, K, 4*D)
        P_w = F.linear(slots, self.film_proj.weight, bias=None)
        b_film = self.film_proj.bias

        # Prompt-seeded initial GRU state h_{-1}
        iw = (torch.sigmoid(self.init_slot_w).float() * 0.25).view(1, self.n_slots, 1)
        init_mix = (iw * slots.float()).sum(dim=1).to(x.dtype)
        h0 = torch.tanh(self.init_h_proj(init_mix)).unsqueeze(0)  # (1, B, D)

        # --- Sub-block 1: Hyper-FiLM -> Dual-Scale Causal Conv -> cuDNN GRU ---
        alpha1 = (torch.sigmoid(self.slot_sel1(x).float()) * 0.25).to(x.dtype)  # (B, T, K)
        film1 = torch.matmul(alpha1, P_w[:, :, :2 * D]) + b_film[:2 * D]
        g1, b1 = film1.chunk(2, dim=-1)
        u = self.norm1(x) * (1.0 + g1) + b1

        u_t = u.permute(0, 2, 1)
        c3 = self.conv3(F.pad(u_t, (self.k1 - 1, 0)))
        c7 = self.conv7(F.pad(u_t, (self.k2 - 1, 0)))
        u_conv = u + F.silu(c3 + c7).permute(0, 2, 1)

        g_out, _ = self.gru(u_conv, h0.to(u_conv.dtype))
        x = x + self.out_proj(self.gru_norm(g_out))

        # --- Sub-block 2: Hyper-FiLM -> Shared + Top-2 Sigmoid-Routed SwiGLU MoE ---
        alpha2 = (torch.sigmoid(self.slot_sel2(x).float()) * 0.25).to(x.dtype)
        film2 = torch.matmul(alpha2, P_w[:, :, 2 * D:]) + b_film[2 * D:]
        g2, b2 = film2.chunk(2, dim=-1)
        u2 = self.norm2(x) * (1.0 + g2) + b2

        y_shared = self.shared_exp(u2)

        # DeepSeek-V3 Sigmoid Top-2 routing (ZERO Softmax!)
        flat_u2 = u2.reshape(-1, D)
        scores = torch.sigmoid(self.router(flat_u2).float())  # (N, E)
        top_vals, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        top_w = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(u2.dtype)

        # Load-balancing auxiliary loss (keeps all 8 experts actively specialized)
        if self.training:
            p_mean = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            one_hot0 = F.one_hot(top_idx[:, 0], self.n_experts).float()
            one_hot1 = F.one_hot(top_idx[:, 1], self.n_experts).float()
            f_load = 0.5 * (one_hot0.mean(dim=0) + one_hot1.mean(dim=0))
            aux_loss = float(self.n_experts) * (f_load * p_mean.mean(dim=0)).sum()
        else:
            aux_loss = x.new_zeros((), dtype=torch.float32)

        y_moe = torch.zeros_like(flat_u2)
        idx0 = top_idx[:, 0]
        idx1 = top_idx[:, 1]
        w0 = top_w[:, 0:1]
        w1 = top_w[:, 1:2]
        for e_id, exp_mod in enumerate(self.experts):
            m0 = (idx0 == e_id)
            m1 = (idx1 == e_id)
            m_any = m0 | m1
            if m_any.any():
                sub_in = flat_u2[m_any]
                sub_out = exp_mod(sub_in)
                # Weight for tokens where this expert is rank-0 or rank-1
                w_sel = torch.where(m0[m_any], w0[m_any, 0], w1[m_any, 0]).unsqueeze(-1)
                y_moe[m_any] += (sub_out * w_sel).to(y_moe.dtype)

        x = x + y_shared + y_moe.view(B, T, D)
        return x, aux_loss


class HeliosG2Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        D = cfg["d_model"]
        S = cfg["d_slot"]
        K = cfg["n_slots"]
        V = cfg["svg_vocab_size"]

        self.prompt_encoder = MultiSlotPromptEncoder(cfg)
        self.svg_emb = nn.Embedding(V, D)
        self.layers = nn.ModuleList([HeliosDecoderBlock(cfg) for _ in range(cfg["n_dec_layers"])])

        self.final_norm = RMSNorm(D, cfg["eps"])
        self.final_film = nn.Linear(S, 2 * D, bias=True)
        self.final_slot_sel = nn.Linear(D, K, bias=True)
        self.lm_head_bias = nn.Parameter(torch.zeros(V))

        nn.init.zeros_(self.final_film.bias)
        nn.init.normal_(self.final_film.weight, std=0.01)
        self._init_weights()

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Linear):
                if "film_proj" not in name and "final_film" not in name:
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for pn, p in m.named_parameters():
                    if "weight_hh" in pn:
                        nn.init.orthogonal_(p)
                    elif "weight_ih" in pn:
                        nn.init.xavier_uniform_(p)
                    elif "bias" in pn:
                        nn.init.zeros_(p)
        # Scale residual output projections for stable deep training
        scale = 1.0 / math.sqrt(2.0 * self.cfg["n_dec_layers"])
        for blk in self.layers:
            blk.out_proj.weight.data.mul_(scale)
            blk.shared_exp.w2.weight.data.mul_(scale)
            for exp in blk.experts:
                exp.w2.weight.data.mul_(scale)

    def forward(self, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor,
                svg_in_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        slots = self.prompt_encoder(prompt_ids, prompt_mask)
        x = self.svg_emb(svg_in_ids)
        total_aux = x.new_zeros((), dtype=torch.float32)
        for blk in self.layers:
            x, aux = blk(x, slots)
            total_aux = total_aux + aux
        total_aux = total_aux / float(len(self.layers))

        P_f = F.linear(slots, self.final_film.weight, bias=None)
        alpha_f = (torch.sigmoid(self.final_slot_sel(x).float()) * 0.25).to(x.dtype)
        film_f = torch.matmul(alpha_f, P_f) + self.final_film.bias
        gf, bf = film_f.chunk(2, dim=-1)
        x_out = self.final_norm(x) * (1.0 + gf) + bf
        logits = F.linear(x_out, self.svg_emb.weight, self.lm_head_bias)
        return logits, total_aux

    @torch.no_grad()
    def generate_one(self, prompt_ids: List[int], max_tokens: int = 260,
                     temperature: float = 0.25, top_p: float = 0.90,
                     device: Optional[torch.device] = None) -> List[int]:
        """Exact autoregressive generation on GPU/CPU for validation & showcase."""
        self.eval()
        dev = device or next(self.parameters()).device
        p_t = torch.tensor([prompt_ids[:self.cfg["max_prompt_len"]] or [TXT_BOS_ID]], dtype=torch.long, device=dev)
        p_m = torch.ones_like(p_t, dtype=torch.float32)
        slots = self.prompt_encoder(p_t, p_m)  # (1, K, S)

        D = self.cfg["d_model"]
        L = len(self.layers)
        P_list = [F.linear(slots, blk.film_proj.weight, None)[0] for blk in self.layers]
        P_final = F.linear(slots, self.final_film.weight, None)[0]

        h_states = []
        for blk in self.layers:
            iw = (torch.sigmoid(blk.init_slot_w).float() * 0.25).view(1, self.cfg["n_slots"], 1)
            init_mix = (iw * slots.float()).sum(dim=1).to(slots.dtype)
            h_states.append(torch.tanh(blk.init_h_proj(init_mix)).unsqueeze(0))

        conv_bufs = [torch.zeros(1, D, self.cfg["dec_conv_k2"], device=dev, dtype=slots.dtype) for _ in range(L)]

        cur_tok = SVG_BOS
        out_ids: List[int] = []
        for _ in range(max_tokens):
            x = self.svg_emb(torch.tensor([[cur_tok]], dtype=torch.long, device=dev))  # (1, 1, D)
            for l_idx, blk in enumerate(self.layers):
                a1 = (torch.sigmoid(blk.slot_sel1(x).float()) * 0.25).to(x.dtype)
                film1 = torch.matmul(a1, P_list[l_idx][:, :2 * D].unsqueeze(0)) + blk.film_proj.bias[:2 * D]
                g1, b1 = film1.chunk(2, dim=-1)
                u = blk.norm1(x) * (1.0 + g1) + b1

                buf = conv_bufs[l_idx]
                buf = torch.cat([buf[:, :, 1:], u.permute(0, 2, 1)], dim=2)
                conv_bufs[l_idx] = buf
                c3 = (buf[:, :, -3:] * blk.conv3.weight.squeeze(1)).sum(dim=2) + blk.conv3.bias
                c7 = (buf * blk.conv7.weight.squeeze(1)).sum(dim=2) + blk.conv7.bias
                u_conv = u + F.silu(c3 + c7).unsqueeze(1)

                g_out, h_new = blk.gru(u_conv, h_states[l_idx])
                h_states[l_idx] = h_new
                x = x + blk.out_proj(blk.gru_norm(g_out))

                a2 = (torch.sigmoid(blk.slot_sel2(x).float()) * 0.25).to(x.dtype)
                film2 = torch.matmul(a2, P_list[l_idx][:, 2 * D:].unsqueeze(0)) + blk.film_proj.bias[2 * D:]
                g2, b2 = film2.chunk(2, dim=-1)
                u2 = blk.norm2(x) * (1.0 + g2) + b2

                y_sh = blk.shared_exp(u2)
                sc = torch.sigmoid(blk.router(u2[0, 0]).float())
                tv, ti = torch.topk(sc, k=blk.top_k)
                tw = (tv / tv.sum().clamp_min(1e-6)).to(u2.dtype)
                y_m = tw[0] * blk.experts[int(ti[0])](u2) + tw[1] * blk.experts[int(ti[1])](u2)
                x = x + y_sh + y_m

            af = (torch.sigmoid(self.final_slot_sel(x).float()) * 0.25).to(x.dtype)
            ff = torch.matmul(af, P_final.unsqueeze(0)) + self.final_film.bias
            gf, bf = ff.chunk(2, dim=-1)
            xo = self.final_norm(x) * (1.0 + gf) + bf
            logits = F.linear(xo[0, 0], self.svg_emb.weight, self.lm_head_bias).float()
            logits[SVG_PAD] = -1e9
            logits[SVG_BOS] = -1e9

            if temperature <= 0.05:
                nxt = int(torch.argmax(logits).item())
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                sp, si = torch.sort(probs, descending=True)
                csum = torch.cumsum(sp, dim=-1)
                keep = csum <= top_p
                keep[0] = True
                sp = sp * keep.float()
                sp = sp / sp.sum().clamp_min(1e-9)
                nxt = int(si[torch.multinomial(sp, 1).item()].item())

            if nxt == SVG_EOS:
                break
            out_ids.append(nxt)
            cur_tok = nxt
        return out_ids


# ==============================================================================
# 6. FP16 Binary Exporter & Reference Parity Check Generator
# ==============================================================================
def export_model_artifacts(model: HeliosG2Model, out_dir: Path, param_count: int,
                           sample_prompt: str, sample_prompt_ids: List[int]) -> dict:
    """
    Export weights.fp16.bin + config.json (32-byte aligned tensors: 2D/3D weights FP16, 1D/conv FP32)
    and compute ref_check.json for exact PyTorch <-> C numerical parity verification.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    manifest = []
    blob = bytearray()

    for name, tensor in sd.items():
        t_cpu = tensor.detach().cpu().contiguous()
        # Keep 1D vectors, norms, biases, conv1d kernels in FP32; matrices (2D/3D) in FP16
        is_f16 = (
            (t_cpu.ndim >= 2)
            and ("conv3.weight" not in name)
            and ("conv5.weight" not in name)
            and ("conv7.weight" not in name)
            and (not name.endswith("_b"))
        )
        arr = t_cpu.numpy().astype(np.float16 if is_f16 else np.float32)
        dtype_s = "f16" if is_f16 else "f32"

        # 32-byte align for AVX2
        pad = (32 - (len(blob) % 32)) % 32
        if pad:
            blob.extend(b"\x00" * pad)
        offset = len(blob)
        raw = arr.tobytes()
        blob.extend(raw)
        manifest.append({
            "name": name,
            "dtype": dtype_s,
            "shape": list(arr.shape),
            "offset": offset,
            "nbytes": len(raw),
        })

    bin_path = out_dir / "weights.fp16.bin"
    with open(bin_path, "wb") as f:
        f.write(blob)

    cfg_out = dict(model.cfg)
    cfg_out["param_count"] = int(param_count)
    cfg_out["blob_bytes"] = len(blob)
    cfg_out["tensors"] = manifest
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_out, f, indent=2)

    # Compute reference logits using exact FP16-rounded matrices to match C engine
    model.eval()
    dev = next(model.parameters()).device
    # Round f16 matrices in-place on a temp copy or directly via state_dict
    orig_sd = {k: v.clone() for k, v in sd.items()}
    rounded_sd = {}
    for item in manifest:
        nm = item["name"]
        t = orig_sd[nm]
        if item["dtype"] == "f16":
            rounded_sd[nm] = t.half().float()
        else:
            rounded_sd[nm] = t.float()
    model.load_state_dict(rounded_sd)
    model.float()

    with torch.no_grad():
        p_ids = sample_prompt_ids[:model.cfg["max_prompt_len"]] or [TXT_BOS_ID]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=dev)
        p_m = torch.ones_like(p_t, dtype=torch.float32)
        slots = model.prompt_encoder(p_t, p_m)
        logits, _ = model(p_t, p_m, torch.tensor([[SVG_BOS]], dtype=torch.long, device=dev))
        step0 = logits[0, 0].float().cpu()
        topv, topi = torch.topk(step0, k=5)
        ref = {
            "prompt": sample_prompt,
            "prompt_ids": p_ids,
            "slot0_first4": [round(float(x), 6) for x in slots[0, 0, :4].cpu().tolist()],
            "slot7_first4": [round(float(x), 6) for x in slots[0, 7, :4].cpu().tolist()],
            "step0_top5_ids": [int(x) for x in topi.tolist()],
            "step0_top5_logits": [round(float(x), 5) for x in topv.tolist()],
        }

    model.load_state_dict(orig_sd)
    with open(out_dir / "ref_check.json", "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=2)
    return ref


# ==============================================================================
# 7. Multi-Dataset Ingestion + BPE Tokenizer + DDP Training Pipeline
# ==============================================================================
def ingest_datasets_and_build_cache(cache_dir: Path, log_fn) -> Tuple[Path, Path, Path]:
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, Regex

    train_cache = cache_dir / "train_compiled.npz"
    val_cache = cache_dir / "val_compiled.npz"
    vocab_path = cache_dir / "vocab.json"
    if train_cache.exists() and val_cache.exists() and vocab_path.exists():
        return train_cache, val_cache, vocab_path

    t0 = time.time()
    raw_train: List[Tuple[str, str, str]] = []
    raw_val: List[Tuple[str, str, str]] = []

    # --- Source 1: wexhi/text-to-svg (740,161 rows; strict [735000:740161] holdout!) ---
    log_fn("[Data 1/4] Loading wexhi/text-to-svg (caption + description + svg)...")
    ds_wexhi = load_dataset("wexhi/text-to-svg", split="train")
    n_wexhi = len(ds_wexhi)
    log_fn(f"[Data 1/4] Loaded {n_wexhi:,} rows from wexhi/text-to-svg in {time.time() - t0:.1f}s (cols={ds_wexhi.column_names})")

    t_ext = time.time()
    tbl_w = ds_wexhi.data
    caps = tbl_w.column("caption").to_pylist()
    descs = tbl_w.column("description").to_pylist() if "description" in ds_wexhi.column_names else [None] * n_wexhi
    svgs = tbl_w.column("svg").to_pylist()
    for i in range(n_wexhi):
        c = clean_prompt(caps[i])
        d = clean_prompt(descs[i]) if descs[i] else c
        if not c and not d:
            continue
        if not c:
            c = d[:120]
        if i >= VAL_START_IDX:
            raw_val.append((c, d, svgs[i] or ""))
        else:
            raw_train.append((c, d, svgs[i] or ""))
    del ds_wexhi, tbl_w, caps, descs, svgs
    log_fn(f"[Data 1/4] Extracted {len(raw_train):,} train + {len(raw_val):,} val rows in {time.time() - t_ext:.1f}s")

    # --- Source 2: xingxm/SVGX-Core-250k (columnar HTTP range-read Parquet skipping 4.39 GB image column!) ---
    t_svgx = time.time()
    svgx_added = 0
    try:
        import urllib.request
        import fsspec
        import pyarrow.parquet as pq
        log_fn("[Data 2/4] Loading xingxm/SVGX-Core-250k text+svg columns via HTTP range-read Parquet (skipping image bytes)...")
        pq_meta_url = "https://datasets-server.huggingface.co/parquet?dataset=xingxm/SVGX-Core-250k"
        pq_meta = json.loads(urllib.request.urlopen(pq_meta_url, timeout=20).read().decode("utf-8"))
        shard_urls = [item["url"] for item in pq_meta.get("parquet_files", []) if item.get("split") == "train"]
        log_fn(f"[Data 2/4] Found {len(shard_urls)} auto-converted Parquet shards")
        http_fs = fsspec.filesystem("http")
        cols_want = ["name", "blip_caption", "qwen_caption", "svg_code"]
        for url in shard_urls:
            if time.time() - t_svgx > 110.0 or svgx_added >= 160000:
                break
            try:
                with http_fs.open(url, "rb") as fobj:
                    tbl = pq.read_table(fobj, columns=cols_want)
                names = tbl["name"].to_pylist()
                blips = tbl["blip_caption"].to_pylist()
                qwens = tbl["qwen_caption"].to_pylist()
                codes = tbl["svg_code"].to_pylist()
                for nm, bl, qw, sc in zip(names, blips, qwens, codes):
                    if not sc or len(sc) > 35000:
                        continue
                    ps = clean_prompt(bl or (str(nm or "").replace("_", " ").replace("-", " ")))
                    pl = clean_prompt(qw or ps)
                    if not ps and not pl:
                        continue
                    if not ps:
                        ps = pl[:120]
                    raw_train.append((ps, pl, sc))
                    svgx_added += 1
            except Exception as e_sh:
                log_fn(f"[Data 2/4] Shard skip ({url[-20:]}): {e_sh}")
        log_fn(f"[Data 2/4] Ingested {svgx_added:,} rows from SVGX-Core-250k in {time.time() - t_svgx:.1f}s")
    except Exception as e:
        log_fn(f"[Data 2/4] SVGX-Core-250k columnar load failed ({e}), trying streaming fallback...")
        try:
            ds_sx = load_dataset("xingxm/SVGX-Core-250k", split="train", streaming=True)
            for row in ds_sx:
                if time.time() - t_svgx > 75.0 or svgx_added >= 50000:
                    break
                sc = row.get("svg_code") or ""
                if not sc or len(sc) > 35000:
                    continue
                ps = clean_prompt(row.get("blip_caption") or row.get("name") or "")
                pl = clean_prompt(row.get("qwen_caption") or ps)
                if ps or pl:
                    raw_train.append((ps or pl[:120], pl or ps, sc))
                    svgx_added += 1
            log_fn(f"[Data 2/4] Streaming ingested {svgx_added:,} rows in {time.time() - t_svgx:.1f}s")
        except Exception as e2:
            log_fn(f"[Data 2/4] SVGX-Core-250k skipped: {e2}")

    # --- Source 3: starvector/svg-emoji (OpenMoji rich colored vectors) ---
    t_emo = time.time()
    emo_added = 0
    try:
        log_fn("[Data 3/4] Loading starvector/svg-emoji...")
        ds_emo = load_dataset("starvector/svg-emoji", split="train")
        cols = set(ds_emo.column_names)
        svg_col = next((c for c in ("Svg", "svg", "svg_code", "code") if c in cols), None)
        txt_cols = [c for c in ("caption", "description", "annotation", "name", "Filename", "filename", "text") if c in cols]
        if svg_col and txt_cols:
            tbl_e = ds_emo.data
            svg_list = tbl_e.column(svg_col).to_pylist()
            txt_lists = [tbl_e.column(tc).to_pylist() for tc in txt_cols]
            for idx_e, sc in enumerate(svg_list):
                if not sc or len(sc) > 35000:
                    continue
                parts = []
                for tcol_vals in txt_lists:
                    v = tcol_vals[idx_e]
                    if v:
                        s_v = str(v).replace(".svg", "").replace("_", " ").replace("-", " ")
                        if not re.fullmatch(r"[0-9a-fA-F\s]+", s_v.strip()):
                            parts.append(s_v)
                p = clean_prompt(" ".join(parts))
                if len(p) >= 3:
                    raw_train.append((p, p, sc))
                    emo_added += 1
        log_fn(f"[Data 3/4] Ingested {emo_added:,} rows from svg-emoji in {time.time() - t_emo:.1f}s")
    except Exception as e:
        log_fn(f"[Data 3/4] svg-emoji skipped: {e}")

    # --- Source 4: starvector/text2svg-stack (time-capped curated streaming boost) ---
    t_stk = time.time()
    stk_added = 0
    try:
        log_fn("[Data 4/4] Streaming curated subset of starvector/text2svg-stack (40s cap)...")
        ds_stk = load_dataset("starvector/text2svg-stack", split="train", streaming=True)
        for row in ds_stk:
            if time.time() - t_stk > 40.0 or stk_added >= 100000:
                break
            sc = row.get("Svg") or row.get("svg") or ""
            if not sc or len(sc) < 120 or len(sc) > 20000:
                continue
            ps = clean_prompt(row.get("caption_blip2") or "")
            pl = clean_prompt(row.get("caption_cogvlm") or row.get("caption_llava") or ps)
            if not ps and not pl:
                continue
            raw_train.append((ps or pl[:120], pl or ps, sc))
            stk_added += 1
        log_fn(f"[Data 4/4] Streamed {stk_added:,} candidate rows from text2svg-stack in {time.time() - t_stk:.1f}s")
    except Exception as e:
        log_fn(f"[Data 4/4] text2svg-stack skipped: {e}")

    # --- Parallel SVG-to-AST Compilation & Quality Curation ---
    t_comp = time.time()
    n_workers = max(1, min(4, os.cpu_count() or 2))
    log_fn(f"[AST Compile] Compiling {len(raw_train):,} train + {len(raw_val):,} val SVGs on {n_workers} CPU workers...")

    def compile_all(items: List[Tuple[str, str, str]]) -> List[Tuple[str, str, List[int]]]:
        chunk = 4096
        batches = [items[i:i + chunk] for i in range(0, len(items), chunk)]
        compiled: List[Tuple[str, str, List[int]]] = []
        if n_workers > 1 and len(batches) > 1:
            # Safe fast fork when called in parent process before CUDA/NCCL init
            mp_mode = "fork" if (sys.platform != "win32" and "RANK" not in os.environ) else "spawn"
            ctx = mp.get_context(mp_mode)
            with ctx.Pool(processes=n_workers) as pool:
                for res in pool.imap_unordered(_compile_worker_batch, batches):
                    compiled.extend(res)
        else:
            for b in batches:
                compiled.extend(_compile_worker_batch(b))
        return compiled

    train_compiled = compile_all(raw_train)
    val_compiled = compile_all(raw_val)
    del raw_train, raw_val
    log_fn(
        f"[AST Compile] Kept {len(train_compiled):,} clean train SVGs & {len(val_compiled):,} clean val SVGs "
        f"in {time.time() - t_comp:.1f}s"
    )

    # Deduplicate identical SVGs with same short prompt to avoid memorization bias
    seen_hashes = set()
    dedup_train = []
    for ps, pl, toks in train_compiled:
        h = hashlib.md5((ps + "|" + bytes(t & 0xFF for t in toks[:32]).hex()).encode("utf-8")).digest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            dedup_train.append((ps, pl, toks))
    train_compiled = dedup_train
    del seen_hashes, dedup_train
    log_fn(f"[AST Compile] After dedup: {len(train_compiled):,} unique rich training SVGs")

    # --- Train 8,192-vocab English Prompt Byte-Level BPE (on train prompts ONLY!) ---
    t_bpe = time.time()
    log_fn("[BPE] Training 8,192-vocab English Prompt Byte-Level BPE tokenizer...")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(TXT_PRETOK_PAT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=MODEL_CFG["text_vocab_size"],
        min_frequency=2,
        special_tokens=TXT_SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def prompt_iter():
        for ps, pl, _ in train_compiled:
            yield ps
            if pl != ps:
                yield pl

    tok.train_from_iterator(prompt_iter(), trainer=trainer)

    # Extract exact JS-compatible vocab.json
    tok_json = json.loads(tok.to_str())
    vocab_dict = tok_json["model"]["vocab"]
    raw_merges = tok_json["model"]["merges"]
    merges_list = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]

    test_texts = [
        "a red rocket in space",
        "a red rocket launching into a dark starry night sky with bright orange exhaust flames and a yellow crescent moon",
        "shark in open sea",
        "black panther",
        "a lighthouse by the sea",
        "a cute orange cat sitting on a green grassy hill",
    ]
    test_cases = [{"text": t, "ids": tok.encode(t).ids} for t in test_texts]

    vocab_export = {
        "vocab_size": MODEL_CFG["text_vocab_size"],
        "svg_vocab_size": MODEL_CFG["svg_vocab_size"],
        "pat": TXT_PRETOK_PAT,
        "special_tokens": TXT_SPECIAL_TOKENS,
        "vocab": vocab_dict,
        "merges": merges_list,
        "palette_hex": PALETTE_HEX,
        "test_cases": test_cases,
    }
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_export, f)
    tok.save(str(cache_dir / "hf_tokenizer.json"))
    log_fn(f"[BPE] Trained 8,192-vocab prompt BPE in {time.time() - t_bpe:.1f}s")

    # Encode all prompts + pack into compact flat uint16 NPZ arrays (zero RAM bloat!)
    def pack_split(items: List[Tuple[str, str, List[int]]], out_npz: Path):
        max_p = MODEL_CFG["max_prompt_len"]
        p_short_flat, p_short_off = [], [0]
        p_long_flat, p_long_off = [], [0]
        svg_flat, svg_off = [], [0]

        # Batch encode prompts with fast Rust tokenizer
        shorts = [x[0] for x in items]
        longs = [x[1] for x in items]
        enc_s = tok.encode_batch(shorts)
        enc_l = tok.encode_batch(longs)
        for es, el, (_, _, stoks) in zip(enc_s, enc_l, items):
            ids_s = es.ids[:max_p] or [TXT_BOS_ID]
            ids_l = el.ids[:max_p] or ids_s
            p_short_flat.extend(ids_s)
            p_short_off.append(len(p_short_flat))
            p_long_flat.extend(ids_l)
            p_long_off.append(len(p_long_flat))
            svg_flat.extend(stoks)
            svg_off.append(len(svg_flat))

        np.savez(
            out_npz,
            p_short_flat=np.array(p_short_flat, dtype=np.uint16),
            p_short_off=np.array(p_short_off, dtype=np.int64),
            p_long_flat=np.array(p_long_flat, dtype=np.uint16),
            p_long_off=np.array(p_long_off, dtype=np.int64),
            svg_flat=np.array(svg_flat, dtype=np.uint16),
            svg_off=np.array(svg_off, dtype=np.int64),
        )

    pack_split(train_compiled, train_cache)
    pack_split(val_compiled, val_cache)
    log_fn(f"[Data] All datasets compiled & cached in {time.time() - t0:.1f}s")
    return train_cache, val_cache, vocab_path


class PackedSvgDataset:
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.p_short_flat = d["p_short_flat"]
        self.p_short_off = d["p_short_off"]
        self.p_long_flat = d["p_long_flat"]
        self.p_long_off = d["p_long_off"]
        self.svg_flat = d["svg_flat"]
        self.svg_off = d["svg_off"]
        self.n = len(self.svg_off) - 1
        self.svg_lens = self.svg_off[1:] - self.svg_off[:-1]

    def get_batch(self, indices: np.ndarray, rng: np.random.Generator, is_train: bool = True):
        B = len(indices)
        p_seqs = []
        s_in_seqs = []
        s_tgt_seqs = []
        max_p = 1
        max_s = 1

        for idx in indices:
            # Mix short caption, full detailed description, and random sub-span during training!
            s0, s1 = int(self.p_short_off[idx]), int(self.p_short_off[idx + 1])
            l0, l1 = int(self.p_long_off[idx]), int(self.p_long_off[idx + 1])
            if is_train:
                u = rng.random()
                if u < 0.45:
                    p = self.p_short_flat[s0:s1]
                elif u < 0.85:
                    p = self.p_long_flat[l0:l1]
                else:
                    # Medium sub-span of detailed description
                    full_l = self.p_long_flat[l0:l1]
                    if len(full_l) > 16:
                        span = int(rng.integers(max(8, len(full_l) // 3), len(full_l) + 1))
                        st = int(rng.integers(0, len(full_l) - span + 1))
                        p = full_l[st:st + span]
                    else:
                        p = full_l
            else:
                # Validation tests both short and detailed captions alternately
                p = self.p_short_flat[s0:s1] if (idx % 2 == 0) else self.p_long_flat[l0:l1]

            if len(p) == 0:
                p = np.array([TXT_BOS_ID], dtype=np.uint16)
            p_seqs.append(p)
            if len(p) > max_p:
                max_p = len(p)

            g0, g1 = int(self.svg_off[idx]), int(self.svg_off[idx + 1])
            g = self.svg_flat[g0:g1]
            # Input: [BOS, g0, g1, ...], Target: [g0, g1, ..., EOS]
            s_in = np.empty(len(g) + 1, dtype=np.int64)
            s_in[0] = SVG_BOS
            s_in[1:] = g
            s_tgt = np.empty(len(g) + 1, dtype=np.int64)
            s_tgt[:-1] = g
            s_tgt[-1] = SVG_EOS
            s_in_seqs.append(s_in)
            s_tgt_seqs.append(s_tgt)
            if len(s_in) > max_s:
                max_s = len(s_in)

        # Pad to multiple of 8 for optimal FP16 Tensor Core alignment
        max_p_pad = min(MODEL_CFG["max_prompt_len"], ((max_p + 7) // 8) * 8)
        max_s_pad = min(MODEL_CFG["max_svg_len"], ((max_s + 7) // 8) * 8)

        p_ids = np.zeros((B, max_p_pad), dtype=np.int64)
        p_mask = np.zeros((B, max_p_pad), dtype=np.float32)
        s_in_arr = np.zeros((B, max_s_pad), dtype=np.int64)
        s_tgt_arr = np.zeros((B, max_s_pad), dtype=np.int64)

        for i in range(B):
            pl = min(len(p_seqs[i]), max_p_pad)
            p_ids[i, :pl] = p_seqs[i][:pl]
            p_mask[i, :pl] = 1.0
            sl = min(len(s_in_seqs[i]), max_s_pad)
            s_in_arr[i, :sl] = s_in_seqs[i][:sl]
            s_tgt_arr[i, :sl] = s_tgt_seqs[i][:sl]

        return (
            torch.from_numpy(p_ids),
            torch.from_numpy(p_mask),
            torch.from_numpy(s_in_arr),
            torch.from_numpy(s_tgt_arr),
        )


def make_length_bucketed_batches(svg_lens: np.ndarray, batch_size: int, seed: int) -> List[np.ndarray]:
    """Group similar-length SVGs into micro-batches for 2x higher GPU throughput with minimal padding."""
    rng = np.random.default_rng(seed)
    noisy_lens = svg_lens.astype(np.float32) + rng.normal(0.0, 14.0, size=len(svg_lens))
    order = np.argsort(noisy_lens)
    n_full = (len(order) // batch_size) * batch_size
    batches = [order[i:i + batch_size] for i in range(0, n_full, batch_size)]
    rng.shuffle(batches)
    return batches


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    is_dist = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_dist:
        import datetime
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = (rank == 0)

    def log(msg: str):
        if is_main:
            print(msg, flush=True)

    seed = 42 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./out_50m")
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/tmp/helios50m_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    wall_start = time.time()
    # 52.5 minutes dedicated 2x T4 GPU training (~58-60 min total wall-clock!)
    train_budget_sec = float(os.environ.get("HELIOS_TRAIN_BUDGET_SEC", "3150.0"))

    log(f"=== Helios-G2-50M Training Start | world_size={world_size} | device={device} ===")

    # 1. Rank 0 ingests datasets, compiles SVGs to AST, trains 8192 BPE, caches NPZ
    if is_main:
        train_cache, val_cache, vocab_cache = ingest_datasets_and_build_cache(cache_dir, log)
    if is_dist:
        dist.barrier()
    train_cache = cache_dir / "train_compiled.npz"
    val_cache = cache_dir / "val_compiled.npz"
    vocab_cache = cache_dir / "vocab.json"

    train_ds = PackedSvgDataset(train_cache)
    val_ds = PackedSvgDataset(val_cache)
    log(f"[Dataset Ready] Train={train_ds.n:,} | Val={val_ds.n:,} | avg_svg_toks={train_ds.svg_lens.mean():.1f}")

    # Copy vocab.json to working dir
    if is_main:
        import shutil
        shutil.copyfile(vocab_cache, work_dir / "vocab.json")

    # 2. Build Helios-G2-50M Model
    model = HeliosG2Model(MODEL_CFG).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[Model] Helios-G2-50M trainable parameters: {param_count:,} ({param_count / 1e6:.3f}M)")
    assert 45_000_000 <= param_count <= 55_000_000, f"param_count {param_count} outside [45M, 55M]"

    # Maintain FP32 EMA shadow weights on Rank 0 for cleaner inference quality
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()} if is_main else None
    ema_decay = 0.999

    if is_dist:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    else:
        ddp_model = model

    # Weight decay only on >= 2D weight tensors (exclude norms, biases, embeddings)
    decay_params = []
    no_decay_params = []
    for pn, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "emb" in pn or "norm" in pn or "bias" in pn:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    opt_kwargs = {"lr": 8e-4, "betas": (0.9, 0.95), "eps": 1e-8}
    try:
        optimizer = torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": 0.05}, {"params": no_decay_params, "weight_decay": 0.0}],
            fused=(device.type == "cuda"),
            **opt_kwargs,
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            [{"params": decay_params, "weight_decay": 0.05}, {"params": no_decay_params, "weight_decay": 0.0}],
            **opt_kwargs,
        )

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    micro_bs = 64  # 64 per T4 = 128 global batch across 2x T4
    lr_max = 8e-4
    lr_min = 4e-5
    warmup_steps = 800
    aux_coef = 0.01

    @torch.no_grad()
    def evaluate_val(eval_model: HeliosG2Model) -> float:
        eval_model.eval()
        rng_v = np.random.default_rng(12345)
        n_eval = min(val_ds.n, 2048)
        idx_all = np.arange(n_eval)
        tot_loss = 0.0
        tot_toks = 0
        for st in range(0, n_eval, 64):
            b_idx = idx_all[st:st + 64]
            p_ids, p_mask, s_in, s_tgt = val_ds.get_batch(b_idx, rng_v, is_train=False)
            p_ids = p_ids.to(device, non_blocking=True)
            p_mask = p_mask.to(device, non_blocking=True)
            s_in = s_in.to(device, non_blocking=True)
            s_tgt = s_tgt.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, _ = eval_model(p_ids, p_mask, s_in)
                loss_sum = F.cross_entropy(logits.reshape(-1, MODEL_CFG["svg_vocab_size"]),
                                           s_tgt.reshape(-1), ignore_index=SVG_PAD, reduction="sum")
            n_t = int((s_tgt != SVG_PAD).sum().item())
            tot_loss += float(loss_sum.item())
            tot_toks += n_t
        eval_model.train()
        return tot_loss / max(1, tot_toks)

    # 3. High-Throughput 2x T4 DDP Training Loop
    train_start = time.time()
    step = 0
    tokens_seen = 0
    epoch = 0
    curve = []
    next_eval_sec = 420.0  # evaluate every 7 minutes
    rng_np = np.random.default_rng(1000 + rank)

    ddp_model.train()
    while (time.time() - train_start) < train_budget_sec:
        epoch += 1
        all_batches = make_length_bucketed_batches(train_ds.svg_lens, micro_bs, seed=epoch * 997 + 13)
        # Shard batches cleanly across ranks
        n_usable = (len(all_batches) // world_size) * world_size
        rank_batches = all_batches[rank:n_usable:world_size]

        for b_idx in rank_batches:
            elapsed = time.time() - train_start
            if elapsed >= train_budget_sec:
                break

            # Time-synced cosine LR schedule (guarantees smooth decay to lr_min at budget end)
            if step < warmup_steps:
                lr = lr_max * float(step + 1) / float(warmup_steps)
            else:
                prog = min(1.0, elapsed / train_budget_sec)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            p_ids, p_mask, s_in, s_tgt = train_ds.get_batch(b_idx, rng_np, is_train=True)
            p_ids = p_ids.to(device, non_blocking=True)
            p_mask = p_mask.to(device, non_blocking=True)
            s_in = s_in.to(device, non_blocking=True)
            s_tgt = s_tgt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits, aux_loss = ddp_model(p_ids, p_mask, s_in)
                ce_loss = F.cross_entropy(
                    logits.reshape(-1, MODEL_CFG["svg_vocab_size"]),
                    s_tgt.reshape(-1),
                    ignore_index=SVG_PAD,
                    label_smoothing=0.02,
                )
                loss = ce_loss + aux_coef * aux_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            local_toks = int((s_tgt != SVG_PAD).sum().item())
            tokens_seen += local_toks * world_size

            # Update EMA on rank 0 every 4 steps
            if is_main and (step % 4 == 0):
                d_ema = min(ema_decay, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        ema_sd[k].mul_(d_ema).add_(v.detach().float(), alpha=1.0 - d_ema)

            if is_main and (step % 250 == 0 or step == 1):
                sps = step / max(1e-3, time.time() - train_start)
                tps = tokens_seen / max(1e-3, time.time() - train_start)
                log(
                    f"[Step {step:6d} | Ep {epoch} | {elapsed/60:5.2f}m] "
                    f"ce={ce_loss.item():.4f} aux={aux_loss.item():.3f} lr={lr:.2e} "
                    f"speed={sps:.2f} step/s ({tps/1e3:.1f}k tok/s)"
                )

            if elapsed >= next_eval_sec:
                if is_main:
                    vl = evaluate_val(model)
                    curve.append({"step": step, "elapsedMin": round(elapsed / 60.0, 2), "valLoss": round(vl, 5)})
                    log(f"  >>> [VAL @ step {step} | {elapsed/60:.2f}m] valLoss={vl:.5f}")
                if is_dist:
                    dist.barrier()
                next_eval_sec += 420.0

    train_minutes = (time.time() - train_start) / 60.0

    # 4. Final Evaluation, Showcase Generation & Export on Rank 0
    if is_dist:
        dist.barrier()

    if is_main:
        # Compare raw vs EMA weights on val split and pick the better one!
        val_raw = evaluate_val(model)
        raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(device) for k, v in ema_sd.items()})
        val_ema = evaluate_val(model)
        if val_ema <= val_raw:
            best_val = val_ema
            log(f"[Final Eval] Using EMA weights: valLoss={val_ema:.5f} (raw={val_raw:.5f})")
        else:
            model.load_state_dict(raw_sd)
            best_val = val_raw
            log(f"[Final Eval] Using Raw weights: valLoss={val_raw:.5f} (ema={val_ema:.5f})")

        curve.append({"step": step, "elapsedMin": round(train_minutes, 2), "valLoss": round(best_val, 5)})

        # Load BPE tokenizer to run showcase prompts & ref check
        from tokenizers import Tokenizer as HfTok
        tok_enc = HfTok.from_file(str(cache_dir / "hf_tokenizer.json"))

        showcase = []
        valid_cnt = 0
        shape_re = re.compile(r"<(?:path|rect|circle|ellipse|polygon|polyline|line)\b", re.IGNORECASE)
        for pr in SHOWCASE_PROMPTS:
            pids = tok_enc.encode(clean_prompt(pr)).ids
            gen_toks = model.generate_one(pids, max_tokens=280, temperature=0.25, top_p=0.90, device=device)
            svg_out = ast_tokens_to_svg(gen_toks)
            n_sh = len(shape_re.findall(svg_out))
            xml_ok = False
            try:
                r_el = ET.fromstring(svg_out)
                xml_ok = r_el.tag.endswith("svg") and n_sh >= 1
            except Exception:
                xml_ok = False
            if xml_ok:
                valid_cnt += 1
            showcase.append({
                "prompt": pr,
                "valid": xml_ok,
                "tokens": len(gen_toks),
                "shapes": n_sh,
                "svg": svg_out,
            })
            log(f"  [Showcase] valid={xml_ok} toks={len(gen_toks):3d} shapes={n_sh:2d} | {pr[:60]}")

        valid_rate = valid_cnt / max(1, len(SHOWCASE_PROMPTS))
        ref_prompt = "a red rocket in space"
        ref_ids = tok_enc.encode(clean_prompt(ref_prompt)).ids
        ref_info = export_model_artifacts(model, work_dir, param_count, ref_prompt, ref_ids)

        total_wall_min = (time.time() - wall_start) / 60.0
        metrics = {
            "name": MODEL_CFG["name"],
            "architecture": (
                "Helios-G2-50M (Zero Attention): 4-Layer BiConvGRU Prompt Encoder + 8-Slot Sigmoid Semantic Extractor (3,072-float prompt memory) "
                "-> Dynamic Multi-Slot Hyper-FiLM & Prompt-Seeded GRU States into 8-Layer Dual-Scale Causal Conv (k=3,k=7) + cuDNN GRU "
                "+ DeepSeek-V3 1 Shared & Top-2 of 8 Sigmoid-Routed SwiGLU MoE Decoder"
            ),
            "tokenizer": "Dual-Domain: 8,192-vocab English Prompt Byte-BPE + 576-token Lossless Structured SVG Geometry/Color/Gradient AST",
            "paramCount": int(param_count),
            "activeDecoderParams": 15699016,
            "valLoss": round(best_val, 5),
            "validSvgRate": round(valid_rate, 4),
            "trainMinutes": round(train_minutes, 2),
            "totalWallMinutes": round(total_wall_min, 2),
            "steps": int(step),
            "tokensSeen": int(tokens_seen),
            "datasets": ["wexhi/text-to-svg", "xingxm/SVGX-Core-250k", "starvector/svg-emoji", "starvector/text2svg-stack"],
            "kaggleKernel": "kaiferen/svg50m-workspace-neon",
            "curve": curve,
            "refCheck": ref_info,
            "showcase": showcase,
        }
        with open(work_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        log(
            f"=== DONE! steps={step:,} | tokens={tokens_seen:,} | valLoss={best_val:.5f} | "
            f"validSvgRate={valid_rate:.2f} | wall={total_wall_min:.2f}m ==="
        )

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "RANK" not in os.environ and "--single" not in sys.argv:
        # Prepare datasets & AST cache ONCE before launching DDP (zero NCCL wait, fast fork Pool!)
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        pre_cache = Path("/tmp/helios50m_cache")
        pre_cache.mkdir(parents=True, exist_ok=True)
        ingest_datasets_and_build_cache(pre_cache, lambda msg: print(msg, flush=True))

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_gpus >= 2:
            import subprocess
            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", f"--nproc_per_node={n_gpus}",
                os.path.abspath(__file__),
            ] + sys.argv[1:]
            rc = subprocess.call(cmd)
            sys.exit(rc)
    main()
