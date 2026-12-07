param(
    [string]$OutDir = (Join-Path $PSScriptRoot "D3D12"),
    [string]$Version = "1.614.1"
)

$ErrorActionPreference = "Stop"

$pkgUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$Version/microsoft.direct3d.d3d12.$Version.nupkg"
$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("boxon-agility-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

try {
    $nupkgPath = Join-Path $tmpDir "d3d12.zip"
    Write-Host "Downloading Microsoft.Direct3D.D3D12 $Version from NuGet..."
    Invoke-WebRequest -Uri $pkgUrl -OutFile $nupkgPath -UseBasicParsing

    $extractDir = Join-Path $tmpDir "pkg"
    Expand-Archive -Path $nupkgPath -DestinationPath $extractDir -Force

    $binDir = Join-Path $extractDir "build\native\bin\x64"
    foreach ($dll in @("D3D12Core.dll", "d3d12SDKLayers.dll")) {
        $src = Join-Path $binDir $dll
        if (Test-Path $src) {
            Copy-Item -Path $src -Destination (Join-Path $OutDir $dll) -Force
            Write-Host "Installed $dll -> $OutDir"
        } else {
            Write-Warning "$dll not found in $binDir"
        }
    }
} finally {
    Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
