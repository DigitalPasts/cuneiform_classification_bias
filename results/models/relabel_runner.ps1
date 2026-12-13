# Retrains genre and provenience after the label fixes of 2026-12-13 (worklog §12): the
# 10-epoch grid protocol at the LRs the original sweep selected (fixed_lrs.csv, no new
# sweep), seeds 42-44: 5 models x 2 tasks x 4 levels x 3 seeds = 120 runs. Period is not
# rerun. The old genre/provenience runs are in archive\grid_e10_p3_labels_2026-12-12\.
# Resumable: rerunning skips finished runs (runs\<tag>.json). Detached from any terminal.
# Status: logs\relabel_status.log; output: logs\relabel_<model>.log. Started 2026-12-13.
$repo = 'C:\Users\aromach\Documents\GitHub\cuneiform_classification_bias'
$envs = 'C:\Users\aromach\anaconda3\envs'
$logs = "$repo\results\models\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
Set-Location $repo
$env:PYTHONUTF8 = '1'
$env:TQDM_DISABLE = '1'
$env:HF_DATASETS_DISABLE_PROGRESS_BARS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'

function Write-Status($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Add-Content -Encoding utf8 "$logs\relabel_status.log"
}

# non-ByT5 first (~25 h), ByT5 last (~46 h); mDeBERTa needs transformers 4 (oracc_models_t4)
$plan = @(
    @('oracc_models',    'mmbert'),
    @('oracc_models',    'camelbert'),
    @('oracc_models_t4', 'mdeberta'),
    @('oracc_models',    'canine'),
    @('oracc_models',    'byt5')
)
$grid = '--fixed-lrs results\models\fixed_lrs.csv --tasks genre provenance --seeds 42 43 44'
Write-Status "RELABEL START (pid $PID)"
foreach ($p in $plan) {
    $py = "$envs\$($p[0])\python.exe"
    $m = $p[1]
    Write-Status "START $m ($($p[0]))"
    cmd /c "`"$py`" -u scripts\models\run_grid.py $grid --models $m >> `"$logs\relabel_$m.log`" 2>&1"
    Write-Status "END $m (exit $LASTEXITCODE)"
}
cmd /c "`"$envs\oracc_models\python.exe`" scripts\models\run_grid.py --summary-only >> `"$logs\relabel_summary.log`" 2>&1"
Write-Status "RELABEL DONE"
