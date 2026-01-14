========================================
CWRU 轴承故障诊断系统
FastAPI + SSE + Multi-Agent 工作流
========================================

【系统架构】

1. 数据层 (core/dataset.py)
   - 自动下载 CWRU Bearing NumPy 数据集
   - 支持 1730/1750/1772/1797 RPM
   - 自动标注：normal/ir/or/ball

2. 特征层 (core/features.py)
   - 滑动窗口切分
   - 11维时域统计特征（均值/标准差/RMS/峰值/峭度/偏度等）
   - 自适应窗口（防止数据过短）

3. Agent 层 (core/agents.py)
   - FeatureAgent: 特征提取
   - DiagnoseAgent: SVM训练与诊断

4. 验证层 (core/validators.py)
   - 置信度阈值校验

5. 执行层 (core/executor.py)
   - 异步执行计划
   - SSE 实时事件推送

6. API 层 (app.py)
   - POST /plans: 创建并执行诊断计划
   - GET /plans/{id}: 查询计划状态
   - GET /plans/{id}/stream: SSE 事件流


【快速开始】

1. 安装依赖：
   uv pip install -r requirements.txt

2. 启动服务：
   cd E:\Operation\agenttry\cwru-toy
   uv run uvicorn app:app --reload --host 0.0.0.0 --port 8000

3. 测试（新窗口）：
   cd E:\Operation\agenttry\cwru-toy
   .\test_sse_stream.ps1


【性能指标】

数据集：CWRU 1730 RPM
样本数：4000 (normal:100, ir:1000, or:1900, ball:1000)
特征数：11 维时域特征
模型：   SVM (RBF kernel, C=5.0)
准确率：~66%
F1分数：~71%


【配置参数】(test_request.json)

{
  "rpm": 1730,                    // 转速
  "labels": ["normal","ir","or","ball"],  // 故障类型
  "window": {
    "window_size": 512,           // 窗口大小（采样点）
    "stride": 256,                // 滑动步长
    "max_windows_per_file": 100   // 每文件最大窗口数
  },
  "svm": {
    "kernel": "rbf",              // 核函数
    "C": 5.0,                     // 正则化参数
    "gamma": "scale"              // 核系数
  },
  "test_size": 0.3,               // 测试集比例
  "random_seed": 42,              // 随机种子
  "confidence_threshold": 0.45    // 置信度阈值
}


【SSE 事件流】

事件序列：
  plan_snapshot    -> 计划快照
  plan_started     -> 计划启动
  step_started     -> 步骤开始
  step_progress    -> 步骤进度
  step_result      -> 步骤结果
  validation_result-> 验证结果
  plan_done        -> 计划完成
  plan_interrupted -> 计划中断（验证失败）
  plan_failed      -> 计划失败（异常）


【PowerShell 测试命令】

# 创建计划
$response = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/plans" `
    -ContentType "application/json" `
    -Body (Get-Content test_request.json -Raw)

# 查询结果
Invoke-RestMethod -Uri "http://127.0.0.1:8000/plans/$($response.plan_id)"

# 监听 SSE（需要 curl.exe）
curl.exe -N "http://127.0.0.1:8000/plans/$($response.plan_id)/stream"


【故障类型说明】

- normal: 正常轴承
- ir:     内圈故障 (Inner Race)
- or:     外圈故障 (Outer Race)
- ball:   滚动体故障 (Ball/Rolling Element)


【后续扩展方向】

1. Agent Registry: 动态注册/发现 Agent
2. 持久化: 将 ExecutionPlan 存入数据库
3. 大结果外置: classification_report 存文件，返回 recordId
4. 更复杂验证: 机理一致性、限幅检测、多轮校验
5. 可视化: 实时波形/频谱/混淆矩阵展示
6. 多模型: 添加 CNN/Transformer 等深度学习诊断


【文件结构】

cwru-toy/
  ├── app.py                   # FastAPI 入口
  ├── requirements.txt         # 依赖清单
  ├── test_request.json        # 测试配置
  ├── test_sse_stream.ps1      # PowerShell 测试脚本
  ├── README_ZH.txt            # 本文档
  ├── core/
  │   ├── __init__.py
  │   ├── models.py            # Pydantic 数据模型
  │   ├── dataset.py           # 数据集下载与加载
  │   ├── features.py          # 特征提取
  │   ├── agents.py            # Agent 实现
  │   ├── validators.py        # 验证器
  │   └── executor.py          # 执行引擎
  └── cwru_npz_cache/          # 数据集缓存（自动创建）


========================================
作者：轴承故障诊断专家 AI
日期：2026-01-14
版本：v1.0
========================================
