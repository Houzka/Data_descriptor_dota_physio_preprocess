param(
    [Parameter(Mandatory = $true)]
    [string]$Xdf,

    [Parameter(Mandatory = $true)]
    [string]$OutputRoot,

    [string]$RecordingId = "",

    [string]$WorkDir = "",

    [switch]$Overwrite,

    [switch]$NoQc
)

$ErrorActionPreference = "Stop"
$Arguments = @(
    "-m", "eeg_preprocessing", "preprocess",
    "--xdf", $Xdf,
    "--output-root", $OutputRoot
)
if ($RecordingId) {
    $Arguments += @("--recording-id", $RecordingId)
}
if ($WorkDir) {
    $Arguments += @("--work-dir", $WorkDir)
}
if ($Overwrite) {
    $Arguments += "--overwrite"
}
if ($NoQc) {
    $Arguments += "--no-qc"
}

python @Arguments
exit $LASTEXITCODE
