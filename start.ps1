# DocuMind — Start Server
# Run this script to start the backend server
# Double-click or run: .\start.ps1

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   DocuMind - RAG Chatbot Server" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host " Starting server at http://127.0.0.1:8000" -ForegroundColor Green
Write-Host " Press Ctrl+C to stop" -ForegroundColor Yellow
Write-Host ""

$env:PYTHONIOENCODING = 'utf-8'
$env:USE_TF = '0'
$env:TRANSFORMERS_NO_TF = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '3'

Set-Location "$PSScriptRoot\backend"
python main.py
