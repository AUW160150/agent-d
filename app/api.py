from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from app.pipeline import run_diligence, run_diligence_from_json_bytes
from app.schema import Packet
from app.writer import llm_status
from app.json_source import build_source_from_json_bytes



app = FastAPI(title="Agent D (MVP)", version="0.1.0")

from fastapi.responses import JSONResponse
from fastapi import Request

@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    # Surface the real error to the log and response while you iterate
    import traceback
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print("----- INTERNAL ERROR -----")
    print(tb)
    print("--------------------------")
    return JSONResponse(status_code=500, content={"error": str(exc), "traceback": tb[-1200:]})


class RunReq(BaseModel):
    asset_url: str  # e.g., https://example.edu/tech/123

@app.get("/health")
async def health():
    return {"status": "ok"}


# add this route under /health (before the other routes is fine)
@app.post("/debug/json_source")
async def debug_json_source(
    file: UploadFile = File(...),
    record_index: int = Form(0),
):
    data = await file.read()
    source = build_source_from_json_bytes(data, record_index=record_index)
    # Don't return the whole long text; show useful bits
    return {
        "title": source.get("title"),
        "url": source.get("url"),
        "fields": source.get("fields"),
        "text_len": len(source.get("text", "")),
        "snippet": source.get("snippet", "")[:200],
    }

@app.get("/debug/llm")
async def debug_llm():
    return llm_status()

# URL-based route
@app.post("/diligence/run", response_model=Packet)
async def diligence_run(req: RunReq) -> Packet:
    return await run_diligence(req.asset_url)

# JSON upload route (local/offline)
@app.post("/diligence/run_json", response_model=Packet)
async def diligence_run_json(
    file: UploadFile = File(...),
    record_index: int = Form(0),
) -> Packet:
    data = await file.read()
    return await run_diligence_from_json_bytes(data, record_index=record_index)
