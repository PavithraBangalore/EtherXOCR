import os
import hashlib
import multiprocessing

from paddleocr import PaddleOCR
import cv2
import numpy as np

# ── Configurable via environment variables ──────────────────────────────────
MAX_DIM         = int(os.getenv("OCR_MAX_DIM",       "640"))   # lower = faster
MIN_DIM         = int(os.getenv("OCR_MIN_DIM",       "600"))   # below this we upscale
HIGH_RES_MAX_DIM = int(os.getenv("OCR_HIGH_RES_MAX_DIM", "1400"))  # retry pass
OCR_DEBUG       = os.getenv("OCR_DEBUG", "0") == "1"
# Number of CPU threads for PaddleOCR inference — defaults to all logical cores
_CPU_THREADS    = int(os.getenv("OCR_CPU_THREADS", str(multiprocessing.cpu_count())))
# Detection limit side — smaller = faster, 480 is sufficient for ID cards at MAX_DIM=640
_DET_LIMIT      = int(os.getenv("OCR_DET_LIMIT", "480"))

# ── Singleton OCR instance ──────────────────────────────────────────────────
_ocr_instance = None

def is_ocr_ready() -> bool:
    return _ocr_instance is not None

def get_ocr() -> PaddleOCR:
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = PaddleOCR(
            use_angle_cls=False,        # skip angle classifier — saves ~100ms per call
            lang="en",
            device="cpu",
            enable_mkldnn=True,         # Intel MKL-DNN acceleration
            cpu_threads=_CPU_THREADS,   # use ALL logical CPU cores
            det_limit_side_len=_DET_LIMIT,  # 480 vs 640 — ~30% faster detection
            det_db_score_mode="fast",   # approximate polygon score (faster, nearly same accuracy)
            rec_batch_num=6,            # batch recognition — helps when many text regions found
            show_log=False,             # suppress verbose paddle logs
        )
    return _ocr_instance

# ── In-process OCR result cache (keyed on fast structural hash) ────────────
_ocr_cache: dict = {}
_cache_hits: int = 0
_CACHE_MAX = 500

def get_cache_stats() -> dict:
    return {"size": len(_ocr_cache), "hits": _cache_hits}

def _fast_img_key(image: np.ndarray, max_dim: int):
    """Fast cache key: shape + sampled pixel values at 9 strategic locations.
    Far faster than md5(image.tobytes()) on large images.
    max_dim is included so low-res and high-res passes never collide."""
    h, w = image.shape[:2]
    try:
        # Sample 9 points: 4 corners + 4 mid-edges + center
        samples = (
            image[0,        0       ].tobytes(),
            image[0,        w // 2  ].tobytes(),
            image[0,        w - 1   ].tobytes(),
            image[h // 2,   0       ].tobytes(),
            image[h // 2,   w // 2  ].tobytes(),  # center
            image[h // 2,   w - 1   ].tobytes(),
            image[h - 1,    0       ].tobytes(),
            image[h - 1,    w // 2  ].tobytes(),
            image[h - 1,    w - 1   ].tobytes(),
        )
        return (h, w, image.dtype.str, max_dim, *samples)
    except Exception:
        return None

def run_ocr(image: np.ndarray, max_dim: int = None):
    """Run OCR on an image.

    max_dim: optional override for the downscale ceiling. Pass a larger
    value (e.g. HIGH_RES_MAX_DIM) for a targeted, higher-accuracy retry
    on documents where the default fast pass missed small print — the
    default stays at MAX_DIM so the common case remains fast.
    """
    import time

    total_start = time.time()
    global _cache_hits

    if image is None:
        return [], []

    effective_max_dim = max_dim if max_dim else MAX_DIM

    # ── Cache lookup ─────────────────────────────────────────────────────────
    img_key = _fast_img_key(image, effective_max_dim)
    if img_key is not None and img_key in _ocr_cache:
        _cache_hits += 1
        return _ocr_cache[img_key]

    # ── Resolution normalisation ─────────────────────────────────────────────
    h, w = image.shape[:2]
    if OCR_DEBUG:
        print("========== IMAGE DEBUG ==========")
        print(f"IMAGE SIZE = {w} x {h} (max_dim={effective_max_dim})")
    upscale_factor = 1.0

    if h < MIN_DIM or w < MIN_DIM:
        upscale_factor = 800.0 / h if h < w else 800.0 / w
        if upscale_factor > 1.0:
            image = cv2.resize(image, None, fx=upscale_factor, fy=upscale_factor,
                               interpolation=cv2.INTER_CUBIC)
    elif h > effective_max_dim or w > effective_max_dim:
        downscale_factor = effective_max_dim / h if h > w else effective_max_dim / w
        if downscale_factor < 1.0:
            image = cv2.resize(image, None, fx=downscale_factor, fy=downscale_factor,
                               interpolation=cv2.INTER_AREA)
            upscale_factor = downscale_factor   # reuse to scale boxes back

    # ── Run OCR ──────────────────────────────────────────────────────────────
    ocr = get_ocr()
    result = ocr.ocr(image, cls=False)

    if not result or result[0] is None:
        return [], []

    texts = []
    raw_data = []

    for line in result[0]:
        if len(line) < 2:
            continue

        box = line[0]
        text_info = line[1]

        if upscale_factor != 1.0:
            new_box = []
            if isinstance(box, (list, tuple)):
                for pt in box:
                    try:
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            new_box.append([float(pt[0]) / upscale_factor,
                                            float(pt[1]) / upscale_factor])
                        else:
                            new_box.append([0.0, 0.0])
                    except (ValueError, TypeError, IndexError):
                        new_box.append([0.0, 0.0])
                box = new_box
            else:
                box = [[0, 0], [0, 0], [0, 0], [0, 0]]

        if not isinstance(text_info, (list, tuple)) or len(text_info) < 1:
            continue

        text = str(text_info[0])
        if OCR_DEBUG:
            print(f"{text} ---> {box}")
        conf = 0.5
        if len(text_info) > 1:
            try:
                conf = float(text_info[1])
            except (ValueError, TypeError):
                pass

        texts.append(text)
        raw_data.append({"text": text, "box": box, "conf": conf})

    output = (texts, raw_data)

    # ── Store in cache ────────────────────────────────────────────────────────
    if img_key is not None:
        if len(_ocr_cache) >= _CACHE_MAX:
            # Evict oldest half when limit reached
            keys = list(_ocr_cache.keys())
            for k in keys[:len(keys) // 2]:
                del _ocr_cache[k]
        _ocr_cache[img_key] = output

    return output