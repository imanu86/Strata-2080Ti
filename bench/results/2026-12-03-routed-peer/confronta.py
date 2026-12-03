"""lab/routed-peer: spento / STRATA_HC_FAST=1 / STRATA_PREFILL_ROUTED_STREAM=2 sullo stesso binario, in ordine a specchio.
Per ogni braccio: motore caricato da capo, una chat che continua a turni da 1000-2000 token (codice e documenti veri, il caso
degli agenti), poi benchmark.py della comunita' a 4K e 32K.  Temperatura 0, ragionamento spento; i testi si confrontano tra bracci.

    python confronta.py [bracci]      es. off1,hc1,rs1,rs2,hc2,off2,rstrace
"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

QUI = Path(__file__).resolve().parent
SRC = Path(r'C:\Users\imanu\source\repos\Strata-wt\routed-peer')
CFG = Path(r'D:\ds4_work\strata\Strata\strata-02131-4c-daily-schermo3060.json')
LOCK = Path(r'D:\ds4_work\strata\lab_locks\bench.lock')
PY = Path(r'D:\ds4_work\strata\Strata\.venv\Scripts\python.exe')
BENCH = Path(r'C:\Users\imanu\source\repos\Strata-wt\upsync-main\bench\results\2026-09-30-community-rtx-5090\benchmark.py')
URL = 'http://127.0.0.1:8105'
LEVE = {'off': {}, 'hc': {'STRATA_HC_FAST': '1'}, 'rs': {'STRATA_PREFILL_ROUTED_STREAM': '2'},
        'due': {'STRATA_HC_FAST': '1', 'STRATA_PREFILL_ROUTED_STREAM': '2'},
        'rstrace': {'STRATA_PREFILL_ROUTED_STREAM': '2', 'STRATA_TRACE': '1'}}
TURNI = [8000, 1100, 1500, 2000, 1100, 1500, 2000, 1100, 1500, 2000]   # token nuovi a turno, circa
FONTI = ['serve/server.py', 'docs/DETAILS.md', 'src/program/generate.cpp', 'src/core/verify.cpp']
SOLO4K = len(sys.argv) > 2 and sys.argv[2] == 'solo4k'   # solo benchmark.py a 4K, 10 corse
BRACCI = (sys.argv[1] if len(sys.argv) > 1 else 'off1,hc1,rs1,rs2,hc2,off2,rstrace').split(',')


def log(m):
    print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)


def testo():
    pezzi = []
    for i, f in enumerate(FONTI):
        pezzi.append((SRC / f).read_text(encoding='utf-8', errors='replace')[40000:40000 + 60000])
    s, out, pos = ''.join(pezzi), [], 0
    for t in TURNI:
        n = int(t * 3.3)
        out.append(s[pos:pos + n])
        pos += n
    return out


def chiedi(msgs, n):
    body = {'model': 'strata', 'messages': msgs, 'max_tokens': n, 'temperature': 0, 'stream': True,
            'stream_options': {'include_usage': True}, 'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(URL + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0, first, last, txt, u, tim = time.perf_counter(), None, None, [], {}, None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                continue
            j = json.loads(line[5:])
            if j.get('error'):
                raise RuntimeError(str(j['error'])[:300])
            for ch in j.get('choices', []):
                d = ch.get('delta', {})
                a = (d.get('content') or '') + (d.get('reasoning_content') or '')
                if a:
                    last = time.perf_counter()
                    first = first or last
                    txt.append(a)
            u = j.get('usage') or u
            tim = j.get('timings') or tim
    out = u.get('completion_tokens') or 0
    cached = (u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0
    return {'prompt': u.get('prompt_tokens'), 'cached': cached, 'nuovi': (u.get('prompt_tokens') or 0) - cached, 'out': out,
            'ttft': first - t0 if first else None, 'dec': (out - 1) / (last - first) if first and last > first else None,
            'testo': ''.join(txt), 'timings': tim}


def chat(tag):
    msgs, ris = [], []
    for i, t in enumerate(testo()):
        msgs.append({'role': 'user', 'content': f'{t}\n\nExplain in detail what the text above does.'})
        r = chiedi(msgs, 200)
        msgs.append({'role': 'assistant', 'content': r['testo']})
        ris.append(r)
        log(f"{tag} turno {i}: nuovi {r['nuovi']} cache {r['cached']} primo {r['ttft']:.2f}s scrive {r['dec'] or 0:.1f} "
            f"testo {hashlib.sha1(r['testo'].encode()).hexdigest()[:8]}")
    return ris


def braccio(nome):
    leva = nome.rstrip('0123456789').removeprefix('k_')
    out = QUI / 'corse' / nome
    out.mkdir(parents=True, exist_ok=True)
    c = json.loads(CFG.read_text(encoding='utf-8-sig'))
    c['exe'] = str(QUI / 'build' / 'strata.exe')
    c['log'] = str(out / 'engine.log')
    c['port'] = 8105
    c['env'].update(LEVE[leva])
    (out / 'config.json').write_text(json.dumps(c, indent=1), encoding='utf-8')
    while True:
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'ROUTED-PEER-{nome}'.encode())
            os.close(fd)
            break
        except FileExistsError:
            time.sleep(2)
    slog = open(out / 'server.log', 'w', encoding='utf-8')
    p = subprocess.Popen([str(PY), str(SRC / 'serve/server.py'), '--engine', 'strata', '--config', str(out / 'config.json'),
                          '--host', '127.0.0.1', '--port', '8105'], stdout=slog, stderr=subprocess.STDOUT,
                         env=dict(os.environ, STRATA_PROMPT_ENCODER='1'))
    try:
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(URL + '/v1/models', timeout=5)
                break
            except Exception:
                if p.poll() is not None:
                    raise RuntimeError('server uscito')
                if time.time() - t0 > 900:
                    raise RuntimeError('avvio oltre 15 min')
                time.sleep(3)
        log(f'{nome}: pronto in {time.time() - t0:.0f} s')
        chiedi([{'role': 'user', 'content': 'Write a short story about a lighthouse keeper.'}], 300)   # scalda
        chiedi([{'role': 'user', 'content': testo()[1] + '\nSummarise.'}], 100)
        res = {'braccio': nome, 'env': LEVE[leva], 'chat': [] if SOLO4K else chat(nome)}
        (out / 'chat.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        if leva != 'rstrace':
            r = subprocess.run([str(PY), str(BENCH), '--root', str(SRC), '--pack', r'D:\ds4_work\strata\Strata-data\packs\iq3_xxs',
                                '--url', URL, '--out', str(out), '--targets', '4096' if SOLO4K else '4096,32768', '--runs', '10' if SOLO4K else '3'],
                               capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=3600)
            (out / 'benchmark.txt').write_text(r.stdout + r.stderr, encoding='utf-8')
            log(f'{nome}: benchmark rc={r.returncode}')
        log(f'{nome}: finito')
    except Exception as e:
        log(f'{nome}: FALLITO {e!r}')
    finally:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(p.pid)], capture_output=True)   # solo il nostro albero
        time.sleep(8)
        slog.close()
        LOCK.unlink(missing_ok=True)


for b in BRACCI:
    braccio(b)
log('== coda finita')
