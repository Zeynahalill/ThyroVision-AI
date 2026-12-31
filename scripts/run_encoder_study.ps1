# Trains the baseline and the four encoder U-Nets with one shared budget, then compares them.
# Run from the repository root:  .\scripts\run_encoder_study.ps1
param(
    [int]$Epochs = 50,
    [int]$BatchSize = 8,
    [int]$ImageSize = 256,
    [string]$LearningRate = "1e-4",
    [int]$Seed = 42,
    [string]$DecoderType = "transpose",
    [string]$SkipType = "none",
    [ValidateSet("none", "frozen", "warmup")] [string]$FreezeStrategy = "none",
    [int]$FreezeEpochs = 5
)

$ErrorActionPreference = "Stop"

function Invoke-Python {
    python @args
    if ($LASTEXITCODE -ne 0) { throw "python $args failed with exit code $LASTEXITCODE" }
}

$common = @(
    "--epochs", $Epochs, "--batch-size", $BatchSize, "--image-size", $ImageSize,
    "--learning-rate", $LearningRate, "--seed", $Seed, "--deterministic"
)
$suffix = "s$Seed"

# Fail early if a pretrained weight file cannot be obtained
Invoke-Python -m training.check_pretrained

# The baseline is retrained so that it shares seed, budget, software and GPU
$runs = @("enc_baseline_unet_$suffix")
Invoke-Python -m training.train --model unet --run-name $runs[0] @common

foreach ($encoder in "vgg19", "mobilenetv2", "mobilenetv3", "mobilenetv4") {
    $run = "enc_${encoder}_${DecoderType}_${SkipType}_${FreezeStrategy}_$suffix"
    $runs += $run
    Invoke-Python -m training.train --model unet_encoder --encoder $encoder `
        --decoder-type $DecoderType --skip-type $SkipType `
        --freeze-strategy $FreezeStrategy --freeze-epochs $FreezeEpochs `
        --run-name $run @common
}

$out = "experiments/encoder_study/${DecoderType}_${SkipType}_${FreezeStrategy}_$suffix"
Invoke-Python -m evaluation.compare_encoders --runs @runs --precision fp32 fp16 --out $out
