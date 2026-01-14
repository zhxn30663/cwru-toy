from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class FaultLabel(str, Enum):
    normal = "normal"
    ir = "ir"
    or_ = "or"
    ball = "ball"


class PlanStatus(str, Enum):
    created = "created"
    running = "running"
    interrupted = "interrupted"
    failed = "failed"
    completed = "completed"


class StepStatus(str, Enum):
    not_started = "not_started"
    in_progress = "in_progress"
    completed = "completed"
    failed = "failed"


class SignalRef(BaseModel):
    file_path: str
    channel: Literal["DE", "FE", "BA"] = "DE"
    rpm: int
    label: FaultLabel


class WindowConfig(BaseModel):
    window_size: int = 2048
    stride: int = 1024
    max_windows_per_file: int = 200


class SvmConfig(BaseModel):
    kernel: Literal["rbf", "linear"] = "rbf"
    C: float = 5.0
    gamma: str = "scale"


class DemoConfig(BaseModel):
    rpm: int = 1797
    labels: List[FaultLabel] = [FaultLabel.normal, FaultLabel.ir, FaultLabel.or_, FaultLabel.ball]
    window: WindowConfig = WindowConfig()
    svm: SvmConfig = SvmConfig()
    test_size: float = 0.25
    random_seed: int = 42
    confidence_threshold: float = Field(0.55, ge=0.0, le=1.0)


class ValidationResult(BaseModel):
    status: Literal["pass", "warn", "fail"]
    reason: Optional[str] = None
    action: Optional[Literal["retry", "request_more_info", "fallback", "human_review"]] = None


class Step(BaseModel):
    seq_no: int
    agent_name: str
    requirement: str
    status: StepStatus = StepStatus.not_started
    result: Optional[dict] = None
    validation: Optional[ValidationResult] = None


class ExecutionPlan(BaseModel):
    plan_id: str
    user_query: str
    status: PlanStatus = PlanStatus.created
    steps: List[Step]
    context: Dict[str, object] = Field(default_factory=dict)


class FeatureSummary(BaseModel):
    n_samples: int
    n_features: int
    label_hist: Dict[str, int]


class TrainEvalReport(BaseModel):
    accuracy: float = Field(..., ge=0.0, le=1.0)
    macro_f1: float = Field(..., ge=0.0, le=1.0)
    labels: List[str]
    confusion_matrix: List[List[int]]
    classification_report: str


class DiagnosisResult(BaseModel):
    label: FaultLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    probs: Dict[str, float]


class CwruDiagnosisOutput(BaseModel):
    feature_summary: FeatureSummary
    eval_report: TrainEvalReport
    one_result: DiagnosisResult
