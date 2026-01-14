from __future__ import annotations

from .models import DemoConfig, ValidationResult, CwruDiagnosisOutput


def validate_confidence(output: CwruDiagnosisOutput, cfg: DemoConfig) -> ValidationResult:
    if output.one_result.confidence < cfg.confidence_threshold:
        return ValidationResult(
            status="fail",
            reason=f"confidence {output.one_result.confidence:.3f} < threshold {cfg.confidence_threshold:.3f}",
            action="request_more_info",
        )
    return ValidationResult(status="pass")
