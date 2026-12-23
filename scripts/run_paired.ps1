# Optional launcher for systems that allow PowerShell scripts.
# Otherwise use .venv-cuda\Scripts\python.exe -B -m scripts.run_paired directly.
& .\.venv-cuda\Scripts\python.exe -B -m scripts.run_paired
if ($LASTEXITCODE -ne 0) { throw "Paired experiment failed with exit code $LASTEXITCODE" }
