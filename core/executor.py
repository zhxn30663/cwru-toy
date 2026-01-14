from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from .dataset import ensure_dataset, discover_npz_files, pick_samples
from .agents import FeatureAgent, DiagnoseAgent
from .models import DemoConfig, ExecutionPlan, PlanStatus, Step, StepStatus
from .validators import validate_confidence


def sse_event(event: str, data: dict) -> str:
    # SSE 格式：event + data(JSON) + 空行
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


class PlanRuntime:
    """
    In-memory runtime state for SSE streaming.
    Lightweight: keep queue and final plan snapshot.
    """
    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.done = asyncio.Event()


class ToyExecutor:
    def __init__(self):
        self.runtimes: Dict[str, PlanRuntime] = {}

    def create_plan(self, user_query: str, cfg: DemoConfig) -> ExecutionPlan:
        plan_id = uuid.uuid4().hex[:12]
        steps = [
            Step(seq_no=0, agent_name=FeatureAgent.name, requirement="Load CWRU npz, windowing, extract time-domain features."),
            Step(seq_no=1, agent_name=DiagnoseAgent.name, requirement="Train SVM, evaluate, output one diagnosis result."),
        ]
        plan = ExecutionPlan(plan_id=plan_id, user_query=user_query, steps=steps)
        plan.context["cfg"] = cfg.model_dump()
        return plan

    def get_runtime(self, plan_id: str) -> PlanRuntime:
        rt = self.runtimes.get(plan_id)
        if not rt:
            raise KeyError(f"plan_id not found: {plan_id}")
        return rt

    async def run_plan(self, plan: ExecutionPlan, cfg: DemoConfig) -> None:
        rt = PlanRuntime(plan)
        self.runtimes[plan.plan_id] = rt

        try:
            plan.status = PlanStatus.running
            await rt.queue.put(sse_event("plan_started", {"plan_id": plan.plan_id, "status": plan.status}))

            # Step 0: FeatureAgent
            plan.steps[0].status = StepStatus.in_progress
            await rt.queue.put(sse_event("step_started", {"plan_id": plan.plan_id, "seq_no": 0, "agent": plan.steps[0].agent_name}))

            await rt.queue.put(sse_event("step_progress", {"plan_id": plan.plan_id, "seq_no": 0, "msg": "Downloading/ensuring dataset..."}))
            repo_root = ensure_dataset("./cwru_npz_cache")
            files = discover_npz_files(repo_root, cfg.rpm)
            samples = pick_samples(files, cfg.labels)
            if not samples:
                raise RuntimeError("No files matched labels/rpm. Try rpm=1797/1772/1750 etc.")

            await rt.queue.put(sse_event("step_progress", {"plan_id": plan.plan_id, "seq_no": 0, "msg": f"Matched files={len(samples)}. Extracting features..."}))
            batch = FeatureAgent().run(samples, cfg)

            plan.steps[0].status = StepStatus.completed
            plan.steps[0].result = {
                "n_samples": int(batch.X.shape[0]),
                "n_features": int(batch.X.shape[1]),
                "label_hist": batch.label_hist,
            }
            await rt.queue.put(sse_event("step_result", {"plan_id": plan.plan_id, "seq_no": 0, "result": plan.steps[0].result}))

            # Step 1: DiagnoseAgent
            plan.steps[1].status = StepStatus.in_progress
            await rt.queue.put(sse_event("step_started", {"plan_id": plan.plan_id, "seq_no": 1, "agent": plan.steps[1].agent_name}))

            await rt.queue.put(sse_event("step_progress", {"plan_id": plan.plan_id, "seq_no": 1, "msg": "Training SVM & evaluating..."}))
            output = DiagnoseAgent().run(batch, cfg)

            plan.steps[1].status = StepStatus.completed
            plan.steps[1].result = output.model_dump()
            await rt.queue.put(sse_event("step_result", {"plan_id": plan.plan_id, "seq_no": 1, "result": plan.steps[1].result}))

            # Validation
            v = validate_confidence(output, cfg)
            plan.steps[1].validation = v
            await rt.queue.put(sse_event("validation_result", {"plan_id": plan.plan_id, "seq_no": 1, "validation": v.model_dump()}))

            if v.status == "fail":
                plan.status = PlanStatus.interrupted
                await rt.queue.put(sse_event("plan_interrupted", {
                    "plan_id": plan.plan_id,
                    "status": plan.status,
                    "reason": v.reason,
                    "action": v.action
                }))
            else:
                plan.status = PlanStatus.completed
                await rt.queue.put(sse_event("plan_done", {"plan_id": plan.plan_id, "status": plan.status}))

        except Exception as e:
            import traceback
            print(f"[ERROR] Plan {plan.plan_id} failed:\n{traceback.format_exc()}")
            
            plan.status = PlanStatus.failed
            # 标记当前 step failed（如果存在 in_progress）
            for st in plan.steps:
                if st.status == StepStatus.in_progress:
                    st.status = StepStatus.failed
            await rt.queue.put(sse_event("plan_failed", {"plan_id": plan.plan_id, "status": plan.status, "error": str(e)}))
        finally:
            rt.done.set()
            await rt.queue.put("")  # sentinel: end stream

    async def stream(self, plan_id: str) -> AsyncGenerator[str, None]:
        rt = self.get_runtime(plan_id)
        # 启动时先发一个快照
        yield sse_event("plan_snapshot", {"plan": rt.plan.model_dump()})
        while True:
            msg = await rt.queue.get()
            if msg == "":
                break
            yield msg
