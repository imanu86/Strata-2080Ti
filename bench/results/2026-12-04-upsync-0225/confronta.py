"""Daily attuale (eseguibile e server suoi) contro lab/upsync-v0.2.25, stessa configurazione, in ordine a specchio.
Riusa le prove di routed-peer/confronta.py (chat a 10 turni, poi benchmark.py a 4K e 32K).
    python confronta.py daily1,nuovo1,nuovo2,daily2        'nuovo' = STRATA_HC_FAST e ROUTED_STREAM spenti, 'due' = accesi"""
import importlib.util, os, sys, subprocess
from pathlib import Path
QUI = Path(__file__).resolve().parent
bracci = sys.argv[1].split(',')
sys.argv = [sys.argv[0], '', *sys.argv[2:]]
import types
src = (QUI.parent / 'routed-peer' / 'confronta.py').read_text(encoding='utf-8')
src = src[:src.index('\nfor b in BRACCI:')]
m = types.ModuleType('c'); m.__file__ = str(QUI / 'confronta.py')
DAILY = Path(r'D:\ds4_work\strata\Strata')
NUOVO = Path(r'C:\Users\imanu\source\repos\Strata-wt\upsync-v0.2.25')
src = src.replace("str(QUI / 'build' / 'strata.exe')", 'str(EXE)').replace("str(SRC / 'serve/server.py')", 'str(SERVER)')
# riserva della 3060 piu' alta, uguale per tutti: con i programmi aperti sullo schermo il secondo server altrimenti non si apre
src = src.replace("c['port'] = 8105", "c['port'] = 8105; c['args'] = ['1000,4500' if a == '1000,3000' else a for a in c['args']]; c['args'] = [{'1,2': '1', '1000,4500': '1000'}.get(a, a) if leva.endswith('B') else a for a in c['args']]; c['args'] += ['--adapt-swaps', '1', '--peer-adapt-swaps', '96'] if leva == 'blocca' else []")
exec(compile(src, 'confronta', 'exec'), m.__dict__)
m.LEVE.update({'dailyB': {'CUDA_VISIBLE_DEVICES': '0,2', 'STRATA_PEER2_FUSED': '0', 'STRATA_PEER2_PREFILL': '0'}, 'dueB': {**m.LEVE['due'], **{'CUDA_VISIBLE_DEVICES': '0,2', 'STRATA_PEER2_FUSED': '0', 'STRATA_PEER2_PREFILL': '0'}}, 'daily': {}, 'nuovo': {}, 'due': m.LEVE['due'],
               'sw': {'STRATA_SWITCH_POINT': '0'}, 'swdue': {'STRATA_SWITCH_POINT': '0', **m.LEVE['due']},
               'blocca': m.LEVE['due'],   # 3080 Ti quasi ferma: un solo scambio per giro, la 2080 Ti ruota come prima
               'swbig': {'STRATA_SWITCH_POINT': '0', 'STRATA_PF_SMALL': '0', **m.LEVE['due']}})
for b in bracci:
    d = b.startswith('daily')
    m.EXE = DAILY / 'build-02131-4c-daily' / 'strata.exe' if d else QUI / 'build' / 'strata.exe'
    m.SERVER = DAILY / 'build-02131-4c-daily/source/serve/server.py' if d else NUOVO / 'terminal/serve/server.py'
    m.braccio(b)
m.log('== coda finita')
