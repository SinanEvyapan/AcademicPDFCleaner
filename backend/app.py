"""FastAPI backend for the native macOS AcademicPDFCleaner desktop application."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.engine import (
    analyze_pdf_for_auto_settings,
    check_environment,
    generate_preview,
    inspect_pdf,
    process_pdf,
    render_thumbnail_png,
)
from backend.navigation import export_clean_markdown
from backend.profiles import CleaningSettings, get_default_settings_payload

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = BASE_DIR / "temp"
UPLOADS_DIR = TEMP_DIR / "uploads"
PREVIEWS_DIR = TEMP_DIR / "previews"

for _d in (OUTPUT_DIR, TEMP_DIR, UPLOADS_DIR, PREVIEWS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


app = FastAPI(title="AcademicPDFCleaner", version="2.0.0")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# In-memory registries (local single-user macOS desktop app)
FILES_LOCK = threading.Lock()
UPLOADED_FILES: Dict[str, Dict[str, Any]] = {}

JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict[str, Any]] = {}


def _sanitize_filename(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-.() ]+", "_", stem).strip(" ._")
    return stem or "document"


def _unique_output_path(original_name: str) -> Path:
    stem = _sanitize_filename(original_name)
    candidate = OUTPUT_DIR / f"{stem}_cleaned.pdf"
    idx = 2
    while candidate.exists():
        candidate = OUTPUT_DIR / f"{stem}_cleaned_{idx}.pdf"
        idx += 1
    return candidate


def send_macos_notification(title: str, subtitle: str, message: str) -> None:
    """Send a native macOS Notification Center banner via osascript."""
    if os.environ.get("APC_DISABLE_NOTIFICATIONS") == "1":
        return

    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace('"', '\\"')

    script = (
        f'display notification "{_esc(message)}" '
        f'with title "{_esc(title)}" '
        f'subtitle "{_esc(subtitle)}"'
    )
    try:
        subprocess.run(
            ["/usr/bin/osascript", "-e", script],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
    except Exception:
        pass


def ingest_local_pdf_sync(src_pdf: Path) -> Dict[str, Any]:
    """Ingest a local PDF path (e.g. dropped onto AcademicPDFCleaner.app icon) and run Auto-Detect."""
    src_pdf = Path(src_pdf).resolve()
    if not src_pdf.exists() or src_pdf.suffix.lower() != ".pdf":
        raise ValueError(f"Not a valid PDF file: {src_pdf}")

    file_id = uuid.uuid4().hex[:12]
    file_dir = UPLOADS_DIR / file_id
    file_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{_sanitize_filename(src_pdf.name)}.pdf"
    dest_path = file_dir / safe_name
    shutil.copy2(str(src_pdf), str(dest_path))

    try:
        meta = inspect_pdf(dest_path)
        auto_result = analyze_pdf_for_auto_settings(dest_path)
    except Exception:
        shutil.rmtree(file_dir, ignore_errors=True)
        raise

    record = {
        "id": file_id,
        "filename": src_pdf.name,
        "stored_path": str(dest_path),
        "uploaded_at": time.time(),
        "auto_settings": auto_result["settings"],
        "auto_analysis": auto_result["analysis"],
        **meta,
    }
    with FILES_LOCK:
        UPLOADED_FILES[file_id] = record
    return {k: v for k, v in record.items() if k != "stored_path"}


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------


class IngestPathsRequest(BaseModel):
    paths: List[str] = Field(..., min_length=1)


class PreviewRequest(BaseModel):
    pages: List[int] = Field(default_factory=lambda: [1], max_length=3)
    settings: CleaningSettings = Field(default_factory=CleaningSettings)


class JobCreateRequest(BaseModel):
    file_ids: List[str] = Field(..., min_length=1)
    default_settings: CleaningSettings = Field(default_factory=CleaningSettings)
    settings_by_file: Dict[str, CleaningSettings] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core UI, Defaults & Health Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def api_health() -> Dict[str, Any]:
    env_info = await asyncio.to_thread(check_environment)
    return {
        "status": "ok",
        "app": "AcademicPDFCleaner",
        "version": "2.0.0",
        "output_dir": str(OUTPUT_DIR),
        **env_info,
    }


def _margin_limits() -> Dict[str, float]:
    """Tight content-box margin limits straight from the CleaningSettings schema (single source of truth)."""
    field = CleaningSettings.model_fields["padding_mm"]
    lo, hi = 2.0, 15.0
    for meta in field.metadata:
        lo = float(getattr(meta, "ge", lo) if getattr(meta, "ge", None) is not None else lo)
        hi = float(getattr(meta, "le", hi) if getattr(meta, "le", None) is not None else hi)
    return {"min": lo, "max": hi, "step": 0.5, "default": float(field.default)}


@app.get("/api/defaults")
async def api_defaults() -> Dict[str, Any]:
    return {
        "default_settings": get_default_settings_payload(),
        "ui_limits": {"padding_mm": _margin_limits()},
    }


# ---------------------------------------------------------------------------
# File Upload, Finder Drop Ingestion, Diagnosis & Thumbnails
# ---------------------------------------------------------------------------


@app.post("/api/upload")
async def api_upload(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    uploaded_records: List[Dict[str, Any]] = []

    for uf in files:
        filename = uf.filename or "document.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files are supported: {filename}")

        file_id = uuid.uuid4().hex[:12]
        file_dir = UPLOADS_DIR / file_id
        file_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{_sanitize_filename(filename)}.pdf"
        dest_path = file_dir / safe_name

        content = await uf.read()
        dest_path.write_bytes(content)

        try:
            meta = await asyncio.to_thread(inspect_pdf, dest_path)
            auto_result = await asyncio.to_thread(analyze_pdf_for_auto_settings, dest_path)
        except Exception as exc:
            shutil.rmtree(file_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"Could not read PDF '{filename}': {exc}") from exc

        record = {
            "id": file_id,
            "filename": filename,
            "stored_path": str(dest_path),
            "uploaded_at": time.time(),
            "auto_settings": auto_result["settings"],
            "auto_analysis": auto_result["analysis"],
            **meta,
        }
        with FILES_LOCK:
            UPLOADED_FILES[file_id] = record
        uploaded_records.append({k: v for k, v in record.items() if k != "stored_path"})

    return {"files": uploaded_records}


@app.post("/api/ingest-paths")
async def api_ingest_paths(req: IngestPathsRequest) -> Dict[str, Any]:
    added = []
    for raw_p in req.paths:
        p = Path(raw_p)
        if p.exists() and p.suffix.lower() == ".pdf":
            rec = await asyncio.to_thread(ingest_local_pdf_sync, p)
            added.append(rec)
    return {"files": added}


@app.post("/api/files/{file_id}/auto-detect")
async def api_auto_detect_file(file_id: str, refresh: bool = False) -> Dict[str, Any]:
    """Return (or re-compute) per-file Smart Auto-Detect settings and diagnosis."""
    with FILES_LOCK:
        rec = UPLOADED_FILES.get(file_id)
    if not rec:
        raise HTTPException(status_code=404, detail="File not found")

    if refresh or "auto_settings" not in rec or "auto_analysis" not in rec:
        auto_result = await asyncio.to_thread(analyze_pdf_for_auto_settings, Path(rec["stored_path"]))
        with FILES_LOCK:
            if file_id in UPLOADED_FILES:
                UPLOADED_FILES[file_id]["auto_settings"] = auto_result["settings"]
                UPLOADED_FILES[file_id]["auto_analysis"] = auto_result["analysis"]
        return auto_result

    return {
        "settings": rec["auto_settings"],
        "analysis": rec["auto_analysis"],
    }


@app.get("/api/files")
async def api_list_files() -> Dict[str, Any]:
    with FILES_LOCK:
        items = [
            {k: v for k, v in rec.items() if k != "stored_path"}
            for rec in sorted(UPLOADED_FILES.values(), key=lambda r: r["uploaded_at"])
        ]
    return {"files": items}


@app.delete("/api/files/{file_id}")
async def api_delete_file(file_id: str) -> Dict[str, Any]:
    with FILES_LOCK:
        rec = UPLOADED_FILES.pop(file_id, None)
    if not rec:
        raise HTTPException(status_code=404, detail="File not found")
    shutil.rmtree(UPLOADS_DIR / file_id, ignore_errors=True)
    return {"deleted": file_id}


@app.get("/api/files/{file_id}/thumbnail/{page_num}")
async def api_thumbnail(file_id: str, page_num: int) -> Response:
    with FILES_LOCK:
        rec = UPLOADED_FILES.get(file_id)
    if not rec:
        raise HTTPException(status_code=404, detail="File not found")
    if page_num < 1 or page_num > rec["page_count"]:
        raise HTTPException(status_code=400, detail="Page number out of range")

    thumb_dir = UPLOADS_DIR / file_id / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumb_dir / f"p{page_num:05d}.png"

    if not thumb_path.exists():
        png_bytes = await asyncio.to_thread(render_thumbnail_png, Path(rec["stored_path"]), page_num)
        thumb_path.write_bytes(png_bytes)
    else:
        png_bytes = thumb_path.read_bytes()

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


# ---------------------------------------------------------------------------
# Live Before / After Preview
# ---------------------------------------------------------------------------


@app.post("/api/files/{file_id}/preview")
async def api_preview(file_id: str, req: PreviewRequest) -> Dict[str, Any]:
    with FILES_LOCK:
        rec = UPLOADED_FILES.get(file_id)
    if not rec:
        raise HTTPException(status_code=404, detail="File not found")

    preview_id = f"{file_id}_{uuid.uuid4().hex[:8]}"
    preview_dir = PREVIEWS_DIR / preview_id
    preview_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = await asyncio.to_thread(
            generate_preview,
            Path(rec["stored_path"]),
            req.pages,
            req.settings,
            preview_dir,
        )
    except Exception as exc:
        shutil.rmtree(preview_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Preview failed: {exc}") from exc

    for item in result["items"]:
        item["before_url"] = f"/api/previews/{preview_id}/{item['before_filename']}"
        item["after_url"] = f"/api/previews/{preview_id}/{item['after_filename']}"
    result["preview_id"] = preview_id
    return result


@app.get("/api/previews/{preview_id}/{filename}")
async def api_preview_asset(preview_id: str, filename: str) -> FileResponse:
    if "/" in preview_id or "\\" in preview_id or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid preview path")
    target = (PREVIEWS_DIR / preview_id / filename).resolve()
    if not str(target).startswith(str(PREVIEWS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Preview image not found")
    return FileResponse(path=str(target), media_type="image/png")


# ---------------------------------------------------------------------------
# Processing Jobs (Single & Batch Queue), Markdown Export & SSE Stream
# ---------------------------------------------------------------------------


def _run_batch_job(job_id: str, file_entries: List[Dict[str, Any]], settings_map: Dict[str, CleaningSettings]) -> None:
    t_start = time.monotonic()

    def update_job(**fields: Any) -> None:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job.update(fields)
                job["elapsed_seconds"] = round(time.monotonic() - t_start, 1)
                job["updated_at"] = time.time()

    total_files = len(file_entries)
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    update_job(status="running", total_files=total_files, completed_files=0)

    for idx, rec in enumerate(file_entries):
        fid = rec["id"]
        fname = rec["filename"]
        in_path = Path(rec["stored_path"])
        out_path = _unique_output_path(fname)
        settings = settings_map[fid]

        update_job(
            current_file_index=idx + 1,
            current_filename=fname,
            step="cleaning",
            step_label="Restoring & Cleaning",
            current_page=0,
            total_pages=rec["page_count"],
            message=f"Starting {fname} ({idx + 1}/{total_files})...",
            overall_progress=round((idx / total_files) * 100.0, 1),
        )

        def on_progress(evt: Dict[str, Any]) -> None:
            step = evt["step"]
            cur = max(0, int(evt["current"]))
            tot = max(1, int(evt["total"]))
            step_frac = cur / tot
            if step == "cleaning":
                file_pct = step_frac * 0.45
                label = "Conditional Restoration"
            elif step == "aligning":
                file_pct = 0.45 + step_frac * 0.15
                label = "Uniform Scale & Alignment"
            elif step == "ocr":
                file_pct = 0.60 + step_frac * 0.32
                label = "Lossless OCR & Compression"
            else:
                file_pct = 0.92 + step_frac * 0.08
                label = "Auto-TOC, Labels & Linearize"

            overall = ((idx + file_pct) / total_files) * 100.0
            update_job(
                step=step,
                step_label=label,
                current_page=cur,
                total_pages=tot,
                message=evt["message"],
                overall_progress=round(min(99.5, overall), 1),
            )

        try:
            proc_res = process_pdf(
                input_pdf=in_path,
                output_pdf=out_path,
                settings=settings,
                temp_root=TEMP_DIR / "jobs",
                progress_callback=on_progress,
            )
            res_dict = proc_res.to_dict()
            result_index = len(results)
            res_dict["file_id"] = fid
            res_dict["input_filename"] = fname
            res_dict["output_filename"] = out_path.name
            res_dict["result_index"] = result_index
            res_dict["download_url"] = f"/api/jobs/{job_id}/results/{result_index}/download"
            if res_dict.get("markdown_path"):
                res_dict["markdown_filename"] = Path(res_dict["markdown_path"]).name
                res_dict["markdown_download_url"] = f"/api/jobs/{job_id}/results/{result_index}/markdown"
            else:
                res_dict["markdown_filename"] = ""
                res_dict["markdown_download_url"] = ""
            results.append(res_dict)

            update_job(completed_files=len(results), results=list(results))
        except Exception as exc:
            errors.append({"file_id": fid, "filename": fname, "error": str(exc)})
            update_job(errors=list(errors))

    final_status = "completed" if not errors else ("partial" if results else "failed")
    final_msg = (
        f"Finished {len(results)}/{total_files} PDF(s)"
        if not errors
        else f"Finished with {len(errors)} error(s)"
    )
    update_job(
        status=final_status,
        step="done",
        step_label="Complete" if final_status != "failed" else "Failed",
        message=final_msg,
        overall_progress=100.0,
    )

    # Native macOS Notification Center alert on completion
    if results and not errors:
        if len(results) == 1:
            r0 = results[0]
            send_macos_notification(
                title="AcademicPDFCleaner",
                subtitle=r0["output_filename"],
                message=f"Ready ({r0['output_pages']} pages, {r0['bookmarks_count']} bookmarks, {r0['compression_ratio_pct']}% smaller).",
            )
        else:
            send_macos_notification(
                title="AcademicPDFCleaner",
                subtitle=f"Batch Complete ({len(results)} PDFs)",
                message="All cleaned PDFs have been saved to the output folder.",
            )
    elif errors:
        send_macos_notification(
            title="AcademicPDFCleaner",
            subtitle="Processing Finished with Warnings",
            message=final_msg,
        )


@app.post("/api/jobs")
async def api_create_job(req: JobCreateRequest) -> Dict[str, Any]:
    file_entries: List[Dict[str, Any]] = []
    settings_map: Dict[str, CleaningSettings] = {}

    with FILES_LOCK:
        for fid in req.file_ids:
            rec = UPLOADED_FILES.get(fid)
            if not rec:
                raise HTTPException(status_code=404, detail=f"File not found in queue: {fid}")
            file_entries.append(dict(rec))
            if fid in req.settings_by_file:
                settings_map[fid] = req.settings_by_file[fid]
            elif rec.get("auto_settings"):
                settings_map[fid] = CleaningSettings(**rec["auto_settings"])
            else:
                settings_map[fid] = req.default_settings

    job_id = uuid.uuid4().hex[:12]
    initial_state = {
        "job_id": job_id,
        "status": "queued",
        "total_files": len(file_entries),
        "completed_files": 0,
        "current_file_index": 0,
        "current_filename": file_entries[0]["filename"],
        "step": "queued",
        "step_label": "Queued",
        "current_page": 0,
        "total_pages": file_entries[0]["page_count"],
        "message": "Queued for processing...",
        "overall_progress": 0.0,
        "elapsed_seconds": 0.0,
        "results": [],
        "errors": [],
        "created_at": time.time(),
        "updated_at": time.time(),
    }

    with JOBS_LOCK:
        JOBS[job_id] = initial_state

    worker = threading.Thread(
        target=_run_batch_job,
        args=(job_id, file_entries, settings_map),
        name="apc-job",
        daemon=True,
    )
    worker.start()

    return {"job_id": job_id, "job": initial_state}


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str) -> StreamingResponse:
    with JOBS_LOCK:
        if job_id not in JOBS:
            raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        last_payload = ""
        while True:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if not job:
                    break
                snapshot = dict(job)

            payload = json.dumps(snapshot)
            if payload != last_payload:
                yield f"data: {payload}\n\n"
                last_payload = payload

            if snapshot["status"] in ("completed", "partial", "failed"):
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/jobs/{job_id}/results/{result_index}/download")
async def api_download_result(job_id: str, result_index: int) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        results = job.get("results", [])
        if result_index < 0 or result_index >= len(results):
            raise HTTPException(status_code=404, detail="Result index out of range")
        res = results[result_index]

    out_path = Path(res["output_path"])
    if not out_path.exists():
        raise HTTPException(status_code=404, detail="Output PDF file no longer exists on disk")

    return FileResponse(
        path=str(out_path),
        media_type="application/pdf",
        filename=out_path.name,
    )


@app.post("/api/jobs/{job_id}/results/{result_index}/export-markdown")
async def api_generate_markdown_for_result(job_id: str, result_index: int) -> Dict[str, Any]:
    """Generate clean column-aware Markdown on demand for an already processed PDF result."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        results = job.get("results", [])
        if result_index < 0 or result_index >= len(results):
            raise HTTPException(status_code=404, detail="Result index out of range")
        res = results[result_index]

    pdf_path = Path(res["output_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Output PDF not found")

    md_path = pdf_path.with_suffix(".md")
    if not md_path.exists():
        await asyncio.to_thread(export_clean_markdown, pdf_path, md_path)

    dl_url = f"/api/jobs/{job_id}/results/{result_index}/markdown"
    with JOBS_LOCK:
        res["markdown_path"] = str(md_path)
        res["markdown_filename"] = md_path.name
        res["markdown_download_url"] = dl_url

    return {
        "markdown_filename": md_path.name,
        "markdown_download_url": dl_url,
    }


@app.get("/api/jobs/{job_id}/results/{result_index}/markdown")
async def api_download_markdown(job_id: str, result_index: int) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        results = job.get("results", [])
        if result_index < 0 or result_index >= len(results):
            raise HTTPException(status_code=404, detail="Result index out of range")
        res = results[result_index]

    md_str = res.get("markdown_path") or ""
    md_path = Path(md_str) if md_str else Path(res["output_path"]).with_suffix(".md")
    if not md_path.exists():
        await asyncio.to_thread(export_clean_markdown, Path(res["output_path"]), md_path)

    return FileResponse(
        path=str(md_path),
        media_type="text/markdown; charset=utf-8",
        filename=md_path.name,
    )


@app.get("/api/jobs/{job_id}/zip")
async def api_download_batch_zip(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        results = list(job.get("results", []))

    if not results:
        raise HTTPException(status_code=400, detail="No completed files available to zip")

    zip_path = TEMP_DIR / f"AcademicPDFCleaner_batch_{job_id}.zip"
    if not zip_path.exists():
        def _build_zip() -> None:
            with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for r in results:
                    p = Path(r["output_path"])
                    if p.exists():
                        zf.write(str(p), arcname=p.name)
                    md_s = r.get("markdown_path")
                    if md_s and Path(md_s).exists():
                        mp = Path(md_s)
                        zf.write(str(mp), arcname=mp.name)

        await asyncio.to_thread(_build_zip)

    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename=f"AcademicPDFCleaner_Batch_{job_id}.zip",
    )


@app.post("/api/open-output-folder")
async def api_open_output_folder() -> Dict[str, Any]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.Popen(["open", str(OUTPUT_DIR)])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open Finder: {exc}") from exc
    return {"opened": str(OUTPUT_DIR)}
