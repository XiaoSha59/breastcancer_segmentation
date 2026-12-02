$ErrorActionPreference = "Stop"

# Stage a clean copy of scripts/ without __pycache__ or *.pyc so a single scp uploads everything cleanly
$StageRoot = Join-Path $env:TEMP ("bcs_sync_" + [guid]::NewGuid().ToString("N"))
$StageScripts = Join-Path $StageRoot "scripts"
New-Item -ItemType Directory -Path $StageScripts -Force | Out-Null

try {
    Copy-Item -Path "scripts\*" -Destination $StageScripts -Recurse -Force
    Get-ChildItem -Path $StageScripts -Directory -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path $StageScripts -File -Recurse -Include "*.pyc","*.pyo" | Remove-Item -Force -ErrorAction SilentlyContinue

    Write-Host "Uploading scripts/ to dung@node1:~/breastcancer_segmentation/ ..."
    scp -r "$StageScripts" "dung@node1:~/breastcancer_segmentation/"
    Write-Host "Sync completed! On node1, run: chmod +x ~/breastcancer_segmentation/scripts/*.sh"
}
finally {
    if (Test-Path $StageRoot) {
        Remove-Item -Path $StageRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
