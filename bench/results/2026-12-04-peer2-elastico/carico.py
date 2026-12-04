"""Il secondo server elastico sotto carico: Daily allineato, STRATA_PEER2_ELASTIC=1, configurazione vera (riserva 3000 sulla 3060)."""
import hashlib, json, os, subprocess, sys, threading, time, types, urllib.request
from pathlib import Path
QUI = Path(__file__).resolve().parent
src = (QUI.parent / 'routed-peer' / 'confronta.py').read_text(encoding='utf-8'); src = src[:src.index('\nfor b in BRACCI:')]
m = types.ModuleType('c'); m.__file__ = str(QUI / 'carico.py'); sys.argv = ['x', '']; exec(compile(src, 'confronta', 'exec'), m.__dict__)
log = m.log; PY = str(m.PY); NUOVO = Path(r'C:\Users\imanu\source\repos\Strata-wt\upsync-v0.2.25')
out = QUI / 'corse' / 'carico'; out.mkdir(parents=True, exist_ok=True)
c = json.loads(m.CFG.read_text(encoding='utf-8-sig')); c['exe'] = str(QUI / 'build' / 'strata.exe'); c['log'] = str(out / 'engine.log'); c['port'] = 8105
c['env'].update({**m.LEVE['due'], 'STRATA_PEER2_ELASTIC': '1'})
(out / 'config.json').write_text(json.dumps(c, indent=1), encoding='utf-8'); (out / 'engine.log').unlink(missing_ok=True)
fd = os.open(m.LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, b'CARICO-3060'); os.close(fd)
def libera():
    r = subprocess.run(['nvidia-smi', '-i', '1', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True); return r.stdout.strip()
def el(n=6):
    L = [x for x in (out / 'engine.log').read_text(encoding='utf-8', errors='replace').splitlines() if 'peer2 elastic' in x]; return L
visti = 0
def nuovi(tag):
    global visti
    L = el(); log(f'[{tag}] libera {libera()} MiB')
    for x in L[visti:]: log('   ' + x[:190])
    visti = len(L)
def occupa(mib):
    p = subprocess.Popen([PY, str(QUI / 'occupa.py'), str(mib)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True); log('   occupante: ' + p.stdout.readline().strip()); return p
def molla(p): p.stdin.write('\n'); p.stdin.close(); p.wait(20)
S = [{'role': 'user', 'content': 'Write a detailed story about a lighthouse keeper and a storm.'}]
def scrivi(tag, n=400):
    r = m.chiedi(S, n); log(f"{tag}: primo {r['ttft']:.2f}s scrive {r['dec']:.1f} t/s, {r['out']} token, testo {hashlib.sha1(r['testo'].encode()).hexdigest()[:8]}"); return r
slog = open(out / 'server.log', 'w', encoding='utf-8')
p = subprocess.Popen([PY, str(NUOVO / 'terminal/serve/server.py'), '--engine', 'strata', '--config', str(out / 'config.json'), '--host', '127.0.0.1', '--port', '8105'],
                     stdout=slog, stderr=subprocess.STDOUT, env=dict(os.environ, STRATA_PROMPT_ENCODER='1'))
try:
    log(f'prima: libera {libera()} MiB'); t0 = time.time()
    while True:
        try: urllib.request.urlopen(m.URL + '/v1/models', timeout=5); break
        except Exception:
            if p.poll() is not None or time.time() - t0 > 900: raise RuntimeError('server non partito')
            time.sleep(3)
    nuovi('avvio'); scrivi('riscalda', 200); a = scrivi('riposo 1'); time.sleep(45); nuovi('dopo 45 s fermo'); scrivi('piena')
    log('== 1. carico mentre SCRIVE (3 GiB)')
    r = []; t = threading.Thread(target=lambda: r.append(scrivi('sotto carico', 1500))); t.start(); time.sleep(3); o = occupa(3072); t.join(); nuovi('scrittura'); scrivi('col carico')
    log('== 2. altro carico mentre LEGGE un prompt lungo (2 GiB)')
    lungo = [{'role': 'user', 'content': ''.join(m.testo())[:100000] + '\n\nSummarise the text.'}]
    t = threading.Thread(target=lambda: r.append(m.chiedi(lungo, 100))); t.start(); time.sleep(4); o2 = occupa(2048); time.sleep(3); nuovi('lettura'); t.join(); log(f"prompt lungo: {r[-1]['prompt']} token, primo {r[-1]['ttft']:.1f}s, {r[-1]['out']} token: {r[-1]['testo'][:80]!r}")
    log('== 3. carico a riposo (1,5 GiB)'); o3 = occupa(1536); time.sleep(3); nuovi('riposo'); scrivi('tutto occupato')
    log('== 4. i programmi si chiudono'); [molla(x) for x in (o, o2, o3)]
    for _ in range(4): time.sleep(20); nuovi('ricresce')
    scrivi('alla fine')
    log('esito: ' + ('OK' if p.poll() is None else 'SERVER USCITO'))
except Exception as e: log(f'FALLITO {e!r}')
finally:
    subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True); time.sleep(6); slog.close(); m.LOCK.unlink(missing_ok=True); log('== coda finita')
