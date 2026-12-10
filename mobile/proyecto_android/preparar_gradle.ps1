$ErrorActionPreference = "Stop"
$jar = Join-Path $PSScriptRoot "gradle\wrapper\gradle-wrapper.jar"
$sha = "498495120a03b9a6ab5d155f5de3c8f0d986a449153702fb80fc80e134484f17"
if ((Test-Path $jar) -and ((Get-FileHash $jar -Algorithm SHA256).Hash.ToLower() -eq $sha)) {
    Write-Host "Gradle Wrapper 8.9 verificado." -ForegroundColor Green
    exit 0
}
$tmp = "$jar.download"
try {
    Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/gradle/gradle/v8.9.0/gradle/wrapper/gradle-wrapper.jar" -OutFile $tmp
    if ((Get-FileHash $tmp -Algorithm SHA256).Hash.ToLower() -ne $sha) {
        throw "SHA-256 del wrapper no coincide. No se ejecutara el archivo."
    }
    Move-Item -Force $tmp $jar
    Write-Host "Gradle Wrapper 8.9 verificado. Abre la carpeta en Android Studio." -ForegroundColor Green
} finally {
    if (Test-Path $tmp) { Remove-Item $tmp }
}
