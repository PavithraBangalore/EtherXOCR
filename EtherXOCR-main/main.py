import os
import io
import uuid
import time
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
load_dotenv()

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from image_preprocessing import load_image, preprocess_for_ocr
from ocr_engine import run_ocr, is_ocr_ready, get_cache_stats, HIGH_RES_MAX_DIM
from doc_classifier import classify_document

from image_assets import (
    extract_aadhaar_face,
    extract_pan_face,
    extract_pan_signature,
    extract_dl_face,
    extract_dl_signature,
    extract_marksheet_face,
)
from field_extractors import aadhaar, pan, dl, marksheet
from schemas import OCRResponse

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ocr_api")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Real-Time OCR Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For debugging, allow all while testing connectivity
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "90"))   # seconds

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# ── Simple in-process metrics ─────────────────────────────────────────────────
_metrics = {
    "requests_total": 0,
    "requests_error": 0,
    "total_latency_ms": 0.0,
}


# ── Startup warm-up ───────────────────────────────────────────────────────────
async def startup_event():
    """Warm up OCR engine. Called by FastAPI handler and directly by tests."""
    from ocr_engine import get_ocr
    import multiprocessing
    loop = asyncio.get_event_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=multiprocessing.cpu_count()))
    await loop.run_in_executor(None, get_ocr)
    logger.info("OCR Engine warmed up and ready.")


@app.on_event("startup")
async def _startup_handler():
    await startup_event()


# ── Thread-pool helper ────────────────────────────────────────────────────────
def run_in_thread(func, *args):
    loop = asyncio.get_event_loop()
    return loop.run_in_executor(None, func, *args)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)


@app.get("/health")
def health():
    ready = is_ocr_ready()
    cache = get_cache_stats()
    return {
        "status": "ok",
        "ocr_ready": ready,
        "message": "OCR system is ready" if ready else "OCR system is warming up...",
        "version": os.getenv("APP_VERSION", "1.0.0"),
        "cache": cache,
    }


@app.get("/metrics")
def metrics():
    total = _metrics["requests_total"]
    avg_ms = (_metrics["total_latency_ms"] / total) if total > 0 else 0.0
    return {
        "requests_total": total,
        "requests_error": _metrics["requests_error"],
        "avg_latency_ms": round(avg_ms, 1),
        "cache": get_cache_stats(),
    }


@app.get("/")
def root():
    return {"message": "OCR API is running"}


async def _recover_missing_marksheet_marks(result: dict, image) -> dict:
    """Recover missing subject marks with two escalating strategies.

    Strategy 1 (free): Arithmetic fallback — if exactly one subject is
    missing and we know the total, derive the missing mark instantly.

    Strategy 2 (expensive): High-res OCR retry — only triggered when
    Strategy 1 cannot resolve all missing marks AND ≥2 subjects are
    still unresolved. This avoids the costly second OCR pass in the
    most common single-missing-mark case.
    """
    if not isinstance(result, dict):
        return result

    subjects = result.get("subjects") or []
    missing = [s for s in subjects if s.get("marks") is None]
    if not missing:
        return result

    # ── Strategy 1: Arithmetic fallback (ZERO cost) ───────────────────────────
    # If exactly one subject is missing and total_marks is known, derive it.
    total = result.get("total_marks")
    if len(missing) == 1 and total is not None:
        known_sum = sum(s["marks"] for s in subjects if s.get("marks") is not None)
        diff = total - known_sum
        if 0 <= diff <= 200:
            missing[0]["marks"] = diff
            logger.info(f"Marksheet arithmetic recovery: {missing[0]['subject']} = {diff}")
            return result

    # Recompute after arithmetic pass
    still_missing = [s for s in subjects if s.get("marks") is None]

    # ── Strategy 2: High-res OCR retry (only when ≥2 marks still missing) ─────
    # Skipping this when only 1 mark is unresolved eliminates the most
    # common cause of double-OCR latency (~800–2000 ms saved).
    MARKSHEET_RETRY = os.getenv("MARKSHEET_HIGH_RES_RETRY", "true").lower() == "true"
    if not still_missing or not MARKSHEET_RETRY or len(still_missing) < 2:
        return result

    try:
        retry_start = time.perf_counter()
        texts2, raw2 = await run_in_thread(run_ocr, image, HIGH_RES_MAX_DIM)
        retry_result = await run_in_thread(marksheet.extract, texts2, image, raw2)
        print(f"High-res retry OCR Time: {(time.perf_counter() - retry_start):.2f} sec "
              f"(recovering {[s['subject'] for s in still_missing]})")

        retry_subjects = {
            s["subject"].upper(): s.get("marks")
            for s in (retry_result.get("subjects") or [])
        }

        recovered_any = False
        for s in subjects:
            if s.get("marks") is None:
                candidate = retry_subjects.get(s["subject"].upper())
                if candidate is not None:
                    s["marks"] = candidate
                    recovered_any = True

        if recovered_any:
            still_missing2 = [s for s in subjects if s.get("marks") is None]
            if not still_missing2 and result.get("total_marks") is None:
                result["total_marks"] = sum(s["marks"] for s in subjects)

        # ── Final arithmetic pass after high-res retry ────────────────────────
        still_missing2 = [s for s in subjects if s.get("marks") is None]
        total2 = result.get("total_marks")
        if len(still_missing2) == 1 and total2 is not None:
            known_sum = sum(s["marks"] for s in subjects if s.get("marks") is not None)
            diff = total2 - known_sum
            if 0 <= diff <= 200:
                still_missing2[0]["marks"] = diff
    except Exception as e:
        logger.warning(f"High-res marksheet retry skipped: {e}")

    return result


# ── Core processing (inner function, wrapped with timeout) ────────────────────
async def _process_upload(file: UploadFile) -> dict:
    t_start = time.perf_counter()
    # ── Read file into memory (no disk I/O) ──────────────────────────────────
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        return {"detail": "Invalid image format or unsupported file type"}

    # ── Preprocess for OCR: CLAHE contrast enhancement ───────────────────────
    # Keep original image for asset extraction (face/signature crop) since
    # CLAHE grayscale conversion strips colour info needed for those detectors.
    ocr_image = preprocess_for_ocr(image)

    # ── OCR (CPU-bound → thread) ──────────────────────────────────────────────
    ocr_start = time.perf_counter()

    texts, raw_ocr_data = await run_in_thread(run_ocr, ocr_image)
    print("OCR TEXTS:")
    print(texts)
    print(
    f"OCR Time: {(time.perf_counter() - ocr_start):.2f} sec"
    )
    # ── Classify ──────────────────────────────────────────────────────────────
    #doc_type = classify_document(texts)
    cls_start = time.perf_counter()

    doc_type = classify_document(texts)
    print("DOCUMENT TYPE =", doc_type)
    print(
    f"Classification Time: {(time.perf_counter() - cls_start):.2f} sec"
    )
    job_id = uuid.uuid4().hex

    # ── Parallel: field extraction + asset extraction ─────────────────────────
    async def extract_fields_task():
        try:
            #if doc_type == "Aadhaar":
             #   return await run_in_thread(aadhaar.extract_aadhaar_fields, texts)
            if doc_type == "Aadhaar":

             field_start = time.perf_counter()

             result = await run_in_thread(
              aadhaar.extract_aadhaar_fields,
              texts
             )

             print(
             f"Aadhaar Field Extraction Time = {time.perf_counter() - field_start:.2f} sec"
             )

             return result
            elif doc_type == "PAN":
                return await run_in_thread(pan.extract, texts, raw_ocr_data)
            elif doc_type == "Driving License":
                return await run_in_thread(dl.extract, texts, image)
            elif doc_type == "Marksheet":
                result = await run_in_thread(marksheet.extract, texts, image, raw_ocr_data)
                return await _recover_missing_marksheet_marks(result, image)
        except Exception as e:
            logger.error(f"Field extraction failed for doc_type={doc_type}: {e}", exc_info=True)
        return {}

    async def extract_assets_task():
        async def run_asset(func, *args):
            try:
                return await run_in_thread(func, *args)
            except Exception as e:
                logger.warning(f"Asset extraction skipped ({func.__name__}): {e}")
                return None

        face_out = os.path.join(OUTPUT_DIR, f"face_{job_id}.jpg")
        sig_out  = os.path.join(OUTPUT_DIR, f"signature_{job_id}.jpg")

        #if doc_type == "Aadhaar":
         #   results = await asyncio.gather(run_asset(extract_aadhaar_face, image, face_out))
         #   return results[0], None
        if doc_type == "Aadhaar":

         face_start = time.perf_counter()

         results = await asyncio.gather(
         run_asset(extract_aadhaar_face, image, face_out)
         )

         print(
         f"Aadhaar Face Extraction Time = {time.perf_counter() - face_start:.2f} sec"
         )

         return results[0], None
        elif doc_type == "PAN":
            results = await asyncio.gather(
                run_asset(extract_pan_face, image, face_out, raw_ocr_data),
                run_asset(extract_pan_signature, image, sig_out, raw_ocr_data),
            )
            return results[0], results[1]
        elif doc_type == "Driving License":
            results = await asyncio.gather(
                run_asset(extract_dl_face, image, face_out),
                run_asset(extract_dl_signature, image, sig_out),
            )
            return results[0], results[1]
        elif doc_type == "Marksheet":
            results = await asyncio.gather(run_asset(extract_marksheet_face, image, face_out))
            return results[0], None
        return None, None

    #data, (face_path, signature_path) = await asyncio.gather(
        extract_fields_task(),
        extract_assets_task(),
    #)
    extract_start = time.perf_counter()

    data, (face_path, signature_path) = await asyncio.gather(
    extract_fields_task(),
    extract_assets_task(),
    )

    print(
    f"Extraction Time: {(time.perf_counter() - extract_start):.2f} sec"
    )
    # ── VTU marksheet: ────────────────────────────────────────────────
    if doc_type == "Marksheet" and isinstance(data, dict):
        if data.get("university") == "VISVESVARAYA TECHNOLOGICAL UNIVERSITY":
            if face_path and os.path.exists(face_path):
                try:
                    os.remove(face_path)
                except Exception:
                    pass
                face_path = None
    print(f"TOTAL TIME = {time.perf_counter() - t_start:.2f} sec")
    return {
        "document_type": doc_type,
        "extracted_fields": data,
        "face_image": face_path,
        "signature_image": signature_path,
        "job_id": job_id,
    }


@app.post("/upload", response_model=OCRResponse, response_model_exclude_none=True)
async def upload_document(file: UploadFile = File(...)):
    _metrics["requests_total"] += 1
    t0 = time.perf_counter()

    try:
        result = await asyncio.wait_for(_process_upload(file), timeout=REQUEST_TIMEOUT)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _metrics["total_latency_ms"] += elapsed_ms
        logger.info(
            f"doc_type={result.get('document_type')} "
            f"job_id={result.get('job_id')} "
            f"latency_ms={elapsed_ms:.0f}"
        )
        return result

    except asyncio.TimeoutError:
        _metrics["requests_error"] += 1
        msg = f"Request timed out after {REQUEST_TIMEOUT}s"
        logger.error(msg)
        return JSONResponse(
            {"detail": msg},
            status_code=408,
        )
    except Exception as exc:
        _metrics["requests_error"] += 1
        logger.exception(f"Unhandled error during /upload: {exc}")
        return JSONResponse({"detail": "Internal server error"}, status_code=500)
