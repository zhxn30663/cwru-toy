from __future__ import annotations

import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from core.executor import ToyExecutor
from core.models import DemoConfig

app = FastAPI(title="CWRU Toy Diagnosis (FastAPI + SSE)")

executor = ToyExecutor()


@app.post("/plans")
async def create_and_run_plan(cfg: DemoConfig):
    """
    Create a plan and immediately start running it.
    Returns plan_id and stream url.
    """
    user_query = f"CWRU demo fault diagnosis with rpm={cfg.rpm}, labels={[l.value for l in cfg.labels]}"
    plan = executor.create_plan(user_query=user_query, cfg=cfg)

    # run in background
    asyncio.create_task(executor.run_plan(plan, cfg))

    return {
        "plan_id": plan.plan_id,
        "status": plan.status,
        "stream": f"/plans/{plan.plan_id}/stream",
    }


@app.get("/plans/{plan_id}/stream")
async def stream_plan(plan_id: str):
    try:
        generator = executor.stream(plan_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="plan_id not found")

    return StreamingResponse(generator, media_type="text/event-stream")


@app.get("/plans/{plan_id}")
async def get_plan(plan_id: str):
    try:
        rt = executor.get_runtime(plan_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="plan_id not found")
    return rt.plan.model_dump()
