# CWRU 轴承故障诊断 - SSE 流测试脚本

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  CWRU Bearing Fault Diagnosis Test" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# 1. 发起诊断请求
Write-Host "[Step 1] Creating diagnosis plan..." -ForegroundColor Yellow
$response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/plans" `
    -ContentType "application/json" `
    -Body (Get-Content test_request.json -Raw)

$planId = $response.plan_id
Write-Host "Plan ID: $planId" -ForegroundColor Green
Write-Host "Stream URL: http://127.0.0.1:8000/plans/$planId/stream`n" -ForegroundColor Gray

# 2. 监听 SSE 流（后台）
Write-Host "[Step 2] Listening to SSE stream..." -ForegroundColor Yellow
Write-Host "Events received:" -ForegroundColor Gray

$job = Start-Job -ScriptBlock {
    param($url)
    $events = @()
    try {
        $response = Invoke-WebRequest -Uri $url -Method Get -TimeoutSec 30
        $lines = $response.Content -split "`n"
        foreach($line in $lines) {
            if($line -match '^event: (.+)') {
                $events += $matches[1]
            }
        }
    } catch {}
    return $events
} -ArgumentList "http://127.0.0.1:8000/plans/$planId/stream"

# 3. 等待执行完成
Start-Sleep -Seconds 12

# 4. 获取最终结果
Write-Host "`n[Step 3] Fetching final results..." -ForegroundColor Yellow
$result = Invoke-RestMethod -Uri "http://127.0.0.1:8000/plans/$planId"

# 5. 显示结果
Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "           DIAGNOSIS RESULTS" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

Write-Host "Status:       " -NoNewline; Write-Host $result.status -ForegroundColor $(if($result.status -eq 'completed'){'Green'}else{'Red'})
Write-Host "Samples:      $($result.steps[1].result.feature_summary.n_samples)"
Write-Host "Features:     $($result.steps[1].result.feature_summary.n_features)"
Write-Host "Accuracy:     $([math]::Round($result.steps[1].result.eval_report.accuracy * 100, 2))%"
Write-Host "Macro F1:     $([math]::Round($result.steps[1].result.eval_report.macro_f1 * 100, 2))%"
Write-Host "`nPrediction:   " -NoNewline; Write-Host $result.steps[1].result.one_result.label -ForegroundColor Magenta
Write-Host "Confidence:   $([math]::Round($result.steps[1].result.one_result.confidence * 100, 2))%"
Write-Host "`nValidation:   " -NoNewline; Write-Host $result.steps[1].validation.status -ForegroundColor $(if($result.steps[1].validation.status -eq 'pass'){'Green'}else{'Yellow'})

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "Label Distribution:" -ForegroundColor Yellow
$result.steps[1].result.feature_summary.label_hist | Format-Table

Write-Host "========================================`n" -ForegroundColor Cyan

# 等待 SSE job 完成
$sseEvents = Receive-Job -Job $job -Wait
Remove-Job -Job $job
if($sseEvents) {
    Write-Host "SSE Events captured: $($sseEvents -join ', ')" -ForegroundColor Gray
}
