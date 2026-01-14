# CWRU Bearing Fault Diagnosis - Simple Demo
# ============================================

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  CWRU Bearing Diagnosis Demo" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# Create diagnosis request
Write-Host "[1/4] Creating diagnosis request..." -ForegroundColor Yellow
$config = @{
    rpm = 1730
    labels = @("normal","ir","or","ball")
    window = @{
        window_size = 512
        stride = 256
        max_windows_per_file = 100
    }
    svm = @{
        kernel = "rbf"
        C = 5.0
        gamma = "scale"
    }
    test_size = 0.3
    random_seed = 42
    confidence_threshold = 0.45
} | ConvertTo-Json -Depth 10

$response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/plans" `
    -ContentType "application/json" -Body $config

$planId = $response.plan_id
Write-Host "Plan ID: $planId" -ForegroundColor Green

# Wait for execution
Write-Host "`n[2/4] Executing diagnosis..." -ForegroundColor Yellow
Start-Sleep -Seconds 12

# Fetch results
Write-Host "`n[3/4] Fetching results..." -ForegroundColor Yellow
$result = Invoke-RestMethod -Uri "http://127.0.0.1:8000/plans/$planId"

# Display results
Write-Host "`n[4/4] Results:" -ForegroundColor Yellow
Write-Host "========================================" -ForegroundColor Cyan

$statusColor = if($result.status -eq 'completed'){'Green'}else{'Yellow'}
Write-Host "Status:      " -NoNewline
Write-Host $result.status -ForegroundColor $statusColor

$summary = $result.steps[1].result.feature_summary
Write-Host "`nDataset:" -ForegroundColor Gray
Write-Host "  Samples:   $($summary.n_samples)"
Write-Host "  Features:  $($summary.n_features)"
Write-Host "  Normal:    $($summary.label_hist.normal)"
Write-Host "  IR:        $($summary.label_hist.ir)"
Write-Host "  OR:        $($summary.label_hist.or)"
Write-Host "  Ball:      $($summary.label_hist.ball)"

$eval = $result.steps[1].result.eval_report
Write-Host "`nPerformance:" -ForegroundColor Gray
$acc = [math]::Round($eval.accuracy * 100, 2)
$f1 = [math]::Round($eval.macro_f1 * 100, 2)
Write-Host "  Accuracy:  $acc%"
Write-Host "  Macro F1:  $f1%"

$diag = $result.steps[1].result.one_result
Write-Host "`nDiagnosis:" -ForegroundColor Gray
Write-Host "  Label:     " -NoNewline
Write-Host $diag.label -ForegroundColor Magenta
$conf = [math]::Round($diag.confidence * 100, 2)
Write-Host "  Confidence: $conf%"

$val = $result.steps[1].validation
Write-Host "`nValidation:" -ForegroundColor Gray
$valColor = if($val.status -eq 'pass'){'Green'}else{'Yellow'}
Write-Host "  Status:    " -NoNewline
Write-Host $val.status -ForegroundColor $valColor

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Complete!" -ForegroundColor Green
