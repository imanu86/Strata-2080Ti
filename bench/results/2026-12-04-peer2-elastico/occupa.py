"""Occupa N MiB sulla 3060 (CUDA_VISIBLE_DEVICES=1, ordine PCI) finche' non arriva una riga su stdin.  uso: occupa.py MiB"""
import ctypes as C, os, sys
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'; os.environ['CUDA_VISIBLE_DEVICES'] = '1'
n = C.WinDLL('nvcuda.dll'); ck = lambda r, w: r == 0 or sys.exit(f'{w}: {r}')
ck(n.cuInit(0), 'init'); d = C.c_int(); ck(n.cuDeviceGet(C.byref(d), 0), 'dev')
ctx = C.c_void_p(); ck(n.cuCtxCreate_v2(C.byref(ctx), 0, d), 'ctx')
tot = int(sys.argv[1]); got = 0
while got < tot:
    p = C.c_uint64(); s = 256 << 20
    if n.cuMemAlloc_v2(C.byref(p), C.c_size_t(s)) != 0: break
    ck(n.cuMemsetD8_v2(p, C.c_ubyte(1), C.c_size_t(s)), 'memset'); got += 256
n.cuCtxSynchronize(); print('presi', got, 'MiB', flush=True); sys.stdin.readline()
