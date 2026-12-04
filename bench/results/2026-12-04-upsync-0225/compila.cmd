@echo off
rem lab/upsync-v0.2.25: opzioni del Daily 4c rimaste in upstream, cartella nuova su D:   uso: compila.cmd [bersagli]
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set SRC=C:\Users\imanu\source\repos\Strata-wt\upsync-v0.2.25\engine
set BLD=D:\ds4_work\strata\upsync-0225\build
set PY=C:\Users\imanu\AppData\Local\Programs\Python\Python312\python.exe
set T=%*
if "%T%"=="" set T=strata
cmake -S %SRC% -B %BLD% -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=75;86" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/nvcc.exe" -DPython3_EXECUTABLE=%PY% -DBUILD_SHARED_LIBS=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_LING32=OFF -DSTRATA_BUILD_HY4=OFF
if errorlevel 1 (echo CONFIGURA FALLITA & exit /b 1)
%PY% C:\Users\imanu\source\repos\moe-aggressive-commit\docs\porto\strata_adattivo\corse_2080ti\20261006_due_schede\bench_lock.py COMPILA-UPSYNC-0225 -- cmake --build %BLD% --target %T% -j 6 -- -k 0
echo uscita compilazione %errorlevel%
