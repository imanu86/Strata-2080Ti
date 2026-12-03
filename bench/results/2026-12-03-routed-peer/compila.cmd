@echo off
rem lab/routed-peer (STRATA_HC_FAST, STRATA_PREFILL_ROUTED_STREAM=2): opzioni del Daily 4c, cartella nuova su D:
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set SRC=C:\Users\imanu\source\repos\Strata-wt\routed-peer
set BLD=D:\ds4_work\strata\routed-peer\build
set PY=C:\Users\imanu\AppData\Local\Programs\Python\Python312\python.exe
cmake -S %SRC% -B %BLD% -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=75;86" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe" -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DPython3_EXECUTABLE=%PY% -DBUILD_SHARED_LIBS=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_GGML_DIR=D:/ds4_work/strata/Strata/third_party/llama.cpp -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_MMQ_TQ_OVERLAY=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_DSV41=OFF -DSTRATA_BUILD_SPLIT=OFF -DGGML_CUDA=OFF
if errorlevel 1 (echo CONFIGURA FALLITA & exit /b 1)
echo == bersagli di prova disponibili
cmake --build %BLD% --target help | findstr /I "routed_stream hc_fast fused_gr_bench fused_gr_parity"
%PY% C:\Users\imanu\source\repos\moe-aggressive-commit\docs\porto\strata_adattivo\corse_2080ti\20261006_due_schede\bench_lock.py COMPILA-ROUTED-PEER -- cmake --build %BLD% --target strata routed_stream_test hc_fast_parity fused_gr_bench -j 6
echo uscita compilazione %errorlevel%
