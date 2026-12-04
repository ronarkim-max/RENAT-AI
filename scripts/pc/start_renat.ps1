# RENAT AI on Windows + GTX 1660 SUPER (6 GB). Edit the three paths, then:  powershell -ExecutionPolicy Bypass -File start_renat.ps1
$LLAMA = "C:\renat\llama.cpp\llama-server.exe"          # llama.cpp CUDA build (release zip or self-built)
$GGUF  = "C:\renat\models\Qwen3.5-4B-Q4_K_M.gguf"        # downloaded after approval; record its SHA-256
$REPO  = "C:\renat\renat-ai"                            # this repository (branch genesis/g2-lowend or later)

# 1) model server: fully on GPU, 16K context, q8 KV cache (values from: python -m genesis pc-plan --model qwen3.5-4b)
Start-Process -FilePath $LLAMA -ArgumentList "-m `"$GGUF`" -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080 --jinja" -WindowStyle Minimized
Start-Sleep -Seconds 8
# 2) studio (127.0.0.1 only); choose "local-llm" in the model menu
Set-Location $REPO
python -m genesis studio --workspace "$env:USERPROFILE\.renat\studio" --open
