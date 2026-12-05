"""FastAPI application exposing REST, MJPEG stream, WebSocket telemetry, and Web UI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import AdItemSchema, RuntimeConfigPatch, RuntimeConfigView, VideoControlRequest
from src.config import AppConfig
from src.pipeline.ingestion import FrameSourceError
from src.pipeline.runner import AnalyticsPipeline
from src.storage.db import AnalyticsDB


def create_app(
    cfg: AppConfig | None = None,
    pipeline: AnalyticsPipeline | None = None,
    start_pipeline: bool = True,
    max_upload_bytes: int = 500 * 1024 * 1024,
) -> FastAPI:
    app_cfg = cfg or AppConfig()
    db = AnalyticsDB(app_cfg.storage.db_path)
    pipe = pipeline or AnalyticsPipeline(app_cfg, db=db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_pipeline:
            pipe.start()
        try:
            yield
        finally:
            if start_pipeline:
                pipe.flush_rollup(force=True)
                pipe.stop()

    app = FastAPI(title="Low-Light Smart DOOH & People Analytics", lifespan=lifespan)
    app.state.pipeline = pipe
    app.state.db = db

    assets_dir = Path("assets")
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    web_dir = Path("web")
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        index_file = Path("web/index.html")
        if index_file.exists():
            html = index_file.read_text(encoding="utf-8")
            for asset in ("styles.css", "i18n.js", "app.js"):
                asset_path = Path("web") / asset
                if asset_path.exists():
                    ver = int(asset_path.stat().st_mtime)
                    html = html.replace(f"/static/{asset}", f"/static/{asset}?v={ver}")
            return HTMLResponse(html, headers={"Cache-Control": "no-store"})
        return HTMLResponse("<h1>Smart Billboard &amp; Operator Dashboard</h1>")

    @app.get("/api/health")
    def health():
        snap = pipe.get_snapshot()
        return {"ok": True, "status": snap.telemetry.status}

    @app.get("/api/stats")
    def stats():
        snap = pipe.get_snapshot()
        return {
            "live": snap.telemetry.model_dump(),
            "totals": db.get_totals(),
            "recent_rollups": [
                {
                    "timestamp_iso": r.timestamp_iso,
                    "active_count": r.active_count,
                    "unique_visitors_delta": r.unique_visitors_delta,
                    "avg_dwell_sec": r.avg_dwell_sec,
                    "attention_rate": r.attention_rate,
                    "current_ad_id": r.current_ad_id,
                    "low_light_ratio": r.low_light_ratio,
                }
                for r in db.get_recent_rollups(limit=30)
            ],
        }

    @app.get("/api/ads", response_model=list[AdItemSchema])
    def list_ads():
        return [
            AdItemSchema(
                ad_id=a.ad_id,
                title=a.title,
                segment=a.segment,
                media_url=a.media_url,
                media_type=a.media_type,
                tagline=a.tagline,
            )
            for a in pipe.catalog
        ]

    @app.get("/api/config", response_model=RuntimeConfigView)
    def get_config():
        return pipe.get_runtime_config()

    @app.patch("/api/config", response_model=RuntimeConfigView)
    def patch_config(patch: RuntimeConfigPatch):
        try:
            return pipe.update_config(patch)
        except FrameSourceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/upload-video")
    async def upload_video(file: UploadFile = File(...)):
        allowed_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
        raw_name = Path(file.filename or "upload.mp4").name
        ext = Path(raw_name).suffix.lower()
        if ext not in allowed_exts:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported video format '{ext}'. Allowed: {sorted(allowed_exts)}",
            )

        upload_dir = Path("data/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        # A fresh name each time: rewriting the file the running capture has open corrupts its frames, and an unchanged
        # path would not even make update_config reopen the source.
        dest_path = upload_dir / f"active_demo_{uuid.uuid4().hex[:8]}{ext}"
        total_bytes = 0
        try:
            with dest_path.open("wb") as out_f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded video exceeds max allowed size ({max_upload_bytes} bytes)",
                        )
                    await asyncio.to_thread(out_f.write, chunk)
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        try:
            cfg_view = await asyncio.to_thread(
                pipe.update_config, RuntimeConfigPatch(source=str(dest_path))
            )
        except FrameSourceError as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        for old in upload_dir.glob("active_demo*"):  # the old capture is released now; keep only the new demo file
            if old != dest_path:
                try:
                    old.unlink(missing_ok=True)
                except OSError:  # still locked by something else: leave it, the upload itself succeeded
                    pass

        return {
            "ok": True,
            "filename": raw_name,
            "source": str(dest_path),
            "config": cfg_view.model_dump(),
        }

    @app.post("/api/source/stop")
    def stop_source():
        telemetry = pipe.pause_source()
        return {"ok": True, "status": telemetry.status}

    @app.post("/api/video/control")
    def video_control(req: VideoControlRequest):
        return pipe.control_video(req).model_dump()

    @app.get("/api/stream.mjpeg")
    async def stream_mjpeg():
        async def frame_generator():
            last_seq = -1
            while True:
                snap = pipe.get_snapshot()
                if snap.jpeg_bytes is not None and snap.frame_seq != last_seq:
                    last_seq = snap.frame_seq
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + snap.jpeg_bytes + b"\r\n"
                    )
                await asyncio.sleep(0.03)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket):
        await websocket.accept()
        loop = asyncio.get_running_loop()
        last_seq = -1
        last_status = None
        last_sent = 0.0
        try:
            while True:
                snap = pipe.get_snapshot()
                now = loop.time()
                if (
                    snap.frame_seq != last_seq
                    or snap.telemetry.status != last_status
                    or (now - last_sent) >= 0.25
                ):
                    last_seq = snap.frame_seq
                    last_status = snap.telemetry.status
                    last_sent = now
                    await websocket.send_json(snap.telemetry.model_dump())
                await asyncio.sleep(0.025)
        except WebSocketDisconnect:
            return

    return app
