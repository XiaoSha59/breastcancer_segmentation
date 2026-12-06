param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet(
        "primus", "primus_1000ep", "swin", "mednext", "segmamba", "umamba", "standard", "resenc", "resenc192", "vanilla",
        "primus_3p", "swin_3p", "mednext_3p", "segmamba_3p", "umamba_3p", "standard_3p", "resenc_3p"
    )]
    [string]$Model,

    [Parameter(Mandatory = $false, Position = 1)]
    [ValidateSet("node1", "vm2")]
    [string]$Source = "node1",

    [switch]$IncludeCheckpoints
)

$ErrorActionPreference = "Stop"

$ModelMap = @{
    primus        = @{ Trainer = "nnUNet_PrimusV2S_Trainer_200epochs";               Plans = "nnUNetPlans" }
    primus_1000ep = @{ Trainer = "nnUNet_PrimusV2S_Trainer_1000epochs";              Plans = "nnUNetPlans" }
    swin        = @{ Trainer = "nnUNetTrainer_SwinUNETR_V2_200epochs";             Plans = "nnUNetPlans" }
    mednext     = @{ Trainer = "nnUNetTrainer_MedNeXt_L_k3_200epochs";             Plans = "nnUNetPlans" }
    segmamba    = @{ Trainer = "nnUNetTrainer_SegMamba_200epochs";                 Plans = "nnUNetPlans" }
    umamba      = @{ Trainer = "nnUNetTrainerUMambaBot_200epochs";                 Plans = "nnUNetPlans" }
    standard    = @{ Trainer = "nnUNetTrainer_200epochs";                          Plans = "nnUNetPlans" }
    resenc      = @{ Trainer = "nnUNetTrainer_200epochs";                          Plans = "nnUNetResEncUNetLPlans" }
    resenc192   = @{ Trainer = "nnUNetTrainer_ResEncL192_200epochs";               Plans = "nnUNetResEncUNetLPlans" }
    vanilla     = @{ Trainer = "nnUNetTrainer_Vanilla3DUNet_200epochs";            Plans = "nnUNetPlans" }
    primus_3p   = @{ Trainer = "nnUNet_PrimusV2S_Trainer_3phases_200epochs";       Plans = "nnUNetPlans" }
    swin_3p     = @{ Trainer = "nnUNetTrainer_SwinUNETR_V2_3phases_200epochs";     Plans = "nnUNetPlans" }
    mednext_3p  = @{ Trainer = "nnUNetTrainer_MedNeXt_L_k3_3phases_200epochs";     Plans = "nnUNetPlans" }
    segmamba_3p = @{ Trainer = "nnUNetTrainer_SegMamba_3phases_200epochs";         Plans = "nnUNetPlans" }
    umamba_3p   = @{ Trainer = "nnUNetTrainerUMambaBot_3phases_200epochs";         Plans = "nnUNetPlans" }
    standard_3p = @{ Trainer = "nnUNetTrainer_3phases_200epochs";                  Plans = "nnUNetPlans" }
    resenc_3p   = @{ Trainer = "nnUNetTrainer_3phases_200epochs";                  Plans = "nnUNetResEncUNetLPlans" }
}

$Entry = $ModelMap[$Model]
$FolderName = "$($Entry.Trainer)__$($Entry.Plans)__3d_fullres"
$BaseDir = "results\${Source}_${Model}_nnunet"
$LocalDir = $BaseDir
if ((Test-Path $LocalDir) -and ((Get-ChildItem $LocalDir -Force | Measure-Object).Count -gt 0)) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $LocalDir = "${BaseDir}_${Stamp}"
}
New-Item -ItemType Directory -Path $LocalDir -Force | Out-Null

$RemoteFold = "~/nnUNet_results/Dataset501_BreastDCE_ISPY2/$FolderName/fold_0"
$BundleLocal = Join-Path $LocalDir "metrics_bundle.tar.gz"

Write-Host "Pulling $Model ($FolderName) from $Source -> $LocalDir ..."

function Pull-Remote($remotePath, $localPath) {
    if ($Source -eq "node1") {
        scp "dung@node1:$remotePath" "$localPath"
    }
    else {
        $VmArgs = @("--configuration=vm2", "--project=project-f0d8b927-ad13-4250-b16", "--zone=asia-southeast1-c")
        gcloud compute scp "instance-20261129-145919:$remotePath" "$localPath" @VmArgs
    }
}

$ErrorActionPreference = "Continue"
Pull-Remote "${RemoteFold}/metrics_bundle.tar.gz" "$BundleLocal" 2>$null
$bundleExit = $LASTEXITCODE
$ErrorActionPreference = "Stop"

if ($bundleExit -eq 0 -and (Test-Path $BundleLocal)) {
    tar -xzf "$BundleLocal" -C "$LocalDir"
}
else {
    Write-Host "metrics_bundle.tar.gz not found on $Source (older run); pulling individual files..."
    $ValDir = Join-Path $LocalDir "validation"
    New-Item -ItemType Directory -Path $ValDir -Force | Out-Null
    $ErrorActionPreference = "Continue"
    Pull-Remote "${RemoteFold}/paper_metrics_summary.txt" "$LocalDir\"
    Pull-Remote "${RemoteFold}/progress.png" "$LocalDir\"
    Pull-Remote "${RemoteFold}/training_log*.txt" "$LocalDir\"
    Pull-Remote "${RemoteFold}/validation/summary.json" "$ValDir\"
    $ErrorActionPreference = "Stop"
}

if ($IncludeCheckpoints) {
    Pull-Remote "${RemoteFold}/checkpoint_*.pth" "$LocalDir\"
}

Write-Host "Done! Extracted results in: $LocalDir"
Get-ChildItem $LocalDir
