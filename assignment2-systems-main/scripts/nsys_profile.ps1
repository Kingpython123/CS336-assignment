# 用法：在 PowerShell 里，cd 到项目根目录后执行：
#   powershell -ExecutionPolicy Bypass -File .\scripts\nsys_profile.ps1
#
# 抓 small 模型 forward+backward 的完整 profile（含 warmup）。代码里用
# nvtx_range("warmup", ...) / nvtx_range("measure", ...) 打了标签，事后用
#   nsys stats --report nvtx_sum results/nsys/small_fwd_bwd.nsys-rep
# 就能看到 warmup / forward / backward / measure 各自的耗时占比，
# 不需要在采集阶段就把 warmup 数据丢掉。

$nsys = "D:\Program File\Nsys202641\target-windows-x64\nsys.exe"
$py = ".venv\Scripts\python.exe"

New-Item -ItemType Directory -Force -Path "results\nsys" | Out-Null

& $nsys profile `
    --trace=cuda,nvtx `
    --output=results/nsys/small_fwd_bwd `
    --force-overwrite=true `
    -- $py -m cs336_systems.benchmark_model --sizes small --modes forward_backward --nvtx
