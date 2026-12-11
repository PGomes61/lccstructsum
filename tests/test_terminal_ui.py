#!/usr/bin/env python3
"""UI-only tests: no Podman, neural models or scientific recomputation required."""
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from terminal_ui import Monitor, parse, render, resolve_theme, PALETTES

ROOT = Path(__file__).resolve().parents[1]
STUB = '''import pathlib,sys,time
p=pathlib.Path("persisted.txt")
old=set(p.read_text().splitlines()) if p.exists() else set()
print("Integrity OK: 6/6 valid inference jobs; 0 recorded failures.",flush=True)
for i in range(1,7):
    cached=str(i) in old
    if not cached:
        time.sleep(.25)
        with p.open("a") as f: f.write(str(i)+"\\n")
    print(f"[bertscore {i}/6] ('arxiv', {i}, 'vanilla') {'cached' if cached else 'ok'} | elapsed {i/4:.1f}s",flush=True)
    if "--simulate-error" in sys.argv and i==2:
        print("[bertscore 3/6] ('arxiv', 3, 'vanilla') ERROR: simulated failure",flush=True)
        sys.exit(7)
print(f"bertscore: 6 complete ({len(old)} reused)",flush=True)
'''


class MonitorTests(unittest.TestCase):
    def test_theme_resolution_and_arguments(self):
        for env, expected in [({}, 'terminal'), ({'COLORFGBG':'15;0'}, 'dark'),
                              ({'COLORFGBG':'0;15'}, 'light'), ({'COLORFGBG':'0;default;7'}, 'light'),
                              ({'COLORFGBG':'0;255'}, 'light'), ({'COLORFGBG':'15;232'}, 'dark'),
                              ({'COLORFGBG':'15;16'}, 'dark'), ({'COLORFGBG':'0;231'}, 'light'),
                              ({'COLORFGBG':'0;999'}, 'terminal'), ({'COLORFGBG':'garbage'}, 'terminal')]:
            with self.subTest(env=env):
                self.assertEqual(resolve_theme('auto',env),expected)
                self.assertEqual(resolve_theme('dark',env),'dark')
                self.assertEqual(resolve_theme('light',env),'light')
        for choice in ('dark','light','auto'):
            ui,rest,args=parse(['--theme',choice,'--run-dir','abc','--metrics','rouge'])
            self.assertEqual(ui.theme,choice)
            self.assertEqual(rest,['--run-dir','abc','--metrics','rouge'])
        self.assertEqual(parse([])[0].theme,'auto')
        with self.assertRaises(SystemExit):
            parse(['--theme','invalid'])

    def test_theme_colors_and_viewports(self):
        from rich.console import Console
        from rich.cells import cell_len
        import re
        _,_,args=parse(['--run-dir','unused','--metrics','rouge','bertscore','bertscore_full'])
        m=Monitor(args,Path('test.log'))
        m.feed('Integrity OK: 99/100 valid inference jobs; 1 recorded failures.')
        m.feed("[rouge 1/99] ('arxiv', 6, 'nap_antes') ok | elapsed 0.1s")
        m.note('warn','warning'); m.note('error','error'); m.note('ok','ok')
        m.cpu,m.ram,m.ram_used,m.ram_total=33,86,13,15.2
        def ansi(hexcolor):
            return '38;2;'+';'.join(str(int(hexcolor[i:i+2],16)) for i in (1,3,5))
        for theme in PALETTES:
            for w,h in [(140,45),(80,27),(40,10)]:
                for rc in (None,0,1):
                    with self.subTest(theme=theme,w=w,h=h,rc=rc):
                        m.returncode=rc
                        buf=io.StringIO()
                        Console(file=buf,width=w,height=h,force_terminal=True,color_system='truecolor',no_color=False).print(render(m,w,h,theme=theme,snapshot=rc is not None),soft_wrap=True)
                        out=buf.getvalue(); plain=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',out)
                        self.assertLessEqual(len(plain.splitlines()),h)
                        self.assertLessEqual(max(map(cell_len,plain.splitlines())),min(w-2,100 if rc is not None else 120))
                        self.assertIn('STRUCSUM',plain)
                        if theme!='terminal':
                            palette=PALETTES[theme]
                            status=palette.title if rc is None else palette.success if rc==0 else palette.error
                            self.assertIn(ansi(status),out)
                            if w>=100:
                                for color in (palette.title,palette.border,palette.progress,palette.warning):
                                    self.assertIn(ansi(color),out)
                        self.assertNotIn('\x1b[48;2;',out) # don't paint the background

    def test_counts_and_duplicate(self):
        _, _, args = parse(['--ui','plain','--run-dir','nonexistent','--metrics','rouge','bertscore','--limit','2'])
        m = Monitor(args,Path('test.log'))
        m.feed('Integrity OK: 99/100 valid inference jobs; 1 recorded failures.')
        self.assertEqual(m.total,4)
        line="[rouge 1/2] ('arxiv', 6, 'nap_antes') cached | elapsed 0.0s"
        m.feed(line); m.feed(line)
        m.feed("[rouge 2/2] ('pubmed', 6, 'nap_fixo') ok | elapsed 0.1s")
        m.feed('rouge: 2 complete (1 reused)')
        self.assertEqual((m.done,m.cached,m.by_dataset['arxiv'],m.by_method['nap_fixo']),(2,1,1,1))
        m.feed("[bertscore 1/2] ('arxiv', 6, 'nap_antes') ERROR: example")
        self.assertEqual((m.done,m.errors),(2,1))
        m.returncode=1
        self.assertTrue(m.status.startswith('FALHA'))
        from rich.console import Console
        for width,height in [(100,36),(80,24),(55,18)]:
            buf=io.StringIO(); console=Console(file=buf,width=width,height=height,color_system=None)
            console.print(render(m,width,height))
            self.assertIn('STRUCSUM',buf.getvalue())

    def test_scope_and_wide_layout(self):
        from rich.console import Console
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run/'run_manifest.json').write_text(json.dumps({'config':{'model':'test','conditions':['vanilla','nap_fixo']},'cohort':[['arxiv',1],['pubmed',2]]}))
            for ds,doc in [('arxiv',1),('pubmed',2)]:
                for cond in ['vanilla','nap_fixo']:
                    p=run/'jobs'/f'{ds}_{doc}_{cond}'
                    p.mkdir(parents=True)
                    (p/'result.json').write_text(json.dumps(dict(dataset=ds,doc_id=doc,condition=cond,status='ok')))
            _,_,args=parse(['--run-dir',str(run),'--metrics','rouge','bertscore','--limit','2'])
            m=Monitor(args,Path('test.log'))
            m.feed('Integrity OK: 4/4 valid inference jobs; 0 recorded failures.')
            self.assertEqual(m.selected_documents,1)
            self.assertEqual(m.target_dataset,{'arxiv':4})
            self.assertEqual(m.target_method,{'vanilla':2,'nap_fixo':2})
            m.feed("[rouge 1/2] ('arxiv', 1, 'nap_fixo') ok | elapsed 0.1s")
            m.cpu,m.ram,m.ram_used,m.ram_total=33,73,11.2,15.2
            buf=io.StringIO()
            Console(file=buf,width=200,height=60,color_system=None).print(render(m,200,60))
            result=buf.getvalue()
            self.assertIn('1/4 · 25%',result)
            self.assertIn('fora do recorte',result)
            self.assertIn('Selecionados: 2 resumos · 1 docs (teste)',result)
            self.assertIn('11.2/15.2 GiB (73%)',result)
            self.assertLessEqual(max(map(len,result.splitlines())),120)

    def test_viewport_bounds(self):
        from rich.console import Console
        from rich.cells import cell_len
        _,_,args=parse(['--run-dir','unused','--metrics',*('rouge','bertscore','bertscore_full'),'--limit','10'])
        m=Monitor(args,Path('test.log'))
        m.feed('Integrity OK: 99/100 valid inference jobs; 1 recorded failures.')
        m.cpu,m.ram,m.ram_used,m.ram_total=33,73,11.2,15.2
        m.gpu=[('0','55','800','1000'),('1','55','800','1000')]
        m.active='bertscore'; m.metrics['bertscore'].timings.extend([4,5])
        m.recent.extend([('warn','test')]*3)
        for width,height in [(240,55),(132,42),(100,30),(80,27),(60,19),(40,10),(20,5)]:
            for snapshot in (False,True):
                with self.subTest(width=width,height=height,snapshot=snapshot):
                    buf=io.StringIO()
                    Console(file=buf,width=width,height=height,color_system=None).print(render(m,width,height,snapshot=snapshot),soft_wrap=True)
                    lines=buf.getvalue().splitlines()
                    self.assertLessEqual(len(lines),height)
                    self.assertLessEqual(max(map(cell_len,lines)),min(width-2,100 if snapshot else 120))
                    self.assertIn('STRUCSUM',buf.getvalue())

    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux pseudo-TTY')
    def test_live_resize_and_static_snapshot(self):
        import errno, fcntl, pty, re, select, struct, termios
        from rich.cells import cell_len
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            shutil.copy(ROOT/'terminal_ui.py',r)
            (r/'stub.py').write_text(STUB.replace('time.sleep(.25)','time.sleep(.60)'))
            (r/'evaluate_v2.sh').write_text('#!/bin/bash\nexec python3 stub.py "$@"\n')
            master,slave=pty.openpty()
            def size(w,h):
                fcntl.ioctl(master,termios.TIOCSWINSZ,struct.pack('HHHH',h,w,0,0))
            size(200,50)
            env=os.environ.copy();env['TERM']='xterm-256color'
            for k in ('COLUMNS','LINES','NO_COLOR','FORCE_COLOR'):
                env.pop(k,None)
            proc=subprocess.Popen([sys.executable,str(r/'terminal_ui.py'),'--ui','rich','--theme','dark','--ui-no-gpu','--ui-log',str(r/'resize.log'),'--run-dir','unused','--metrics','bertscore'],stdin=slave,stdout=slave,stderr=slave,env=env)
            os.close(slave)
            data=bytearray(); start=time.monotonic(); resized=set()
            try:
                while time.monotonic()-start<15:
                    elapsed=time.monotonic()-start
                    for i,(at,w,h) in enumerate([(0.8,78,23),(1.7,48,12),(2.6,130,40)]):
                        if elapsed>=at and i not in resized:
                            size(w,h);resized.add(i)
                    if select.select([master],[],[],.08)[0]:
                        try: chunk=os.read(master,65536)
                        except OSError as exc:
                            if exc.errno==errno.EIO: break
                            raise
                        if not chunk: break
                        data.extend(chunk)
                    elif proc.poll() is not None: break
                self.assertEqual(proc.wait(timeout=3),0,data[-1000:])
                self.assertEqual(len(resized),3)
                self.assertIn(b'\x1b[?1049h',data)
                self.assertIn(b'\x1b[?1049l',data)
                final=data.split(b'\x1b[?1049l')[-1].decode('utf-8',errors='replace')
                plain=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',final).replace('\r','')
                self.assertEqual(plain.count('STRUCSUM / EVALUATOR V2'),1)
                self.assertIn('6/6',plain)
                self.assertIn('StrucSum: CONCLUÍDO',plain)
                dashboard=plain.split('StrucSum: CONCLUÍDO')[0]
                self.assertLessEqual(max(map(cell_len,dashboard.splitlines())),100)
                records=(r/'resize.log.jsonl').read_text().splitlines()
                self.assertEqual(json.loads(records[0])['theme_resolved'],'dark')
                event=json.loads(records[-1])
                self.assertEqual((event['returncode'],event['completed'],event['cached']),(0,6,0))
            finally:
                if proc.poll() is None: proc.kill();proc.wait()
                os.close(master)

    def test_flags_preserved(self):
        ui, rest, args=parse(['--run-dir','abc','--ui','quiet','--metrics','bertscore_full','--embedding-cache','0','--limit','2','--output-dir','another'])
        self.assertEqual(ui.ui,'quiet')
        self.assertEqual(rest,['--run-dir','abc','--metrics','bertscore_full','--embedding-cache','0','--limit','2','--output-dir','another'])
        self.assertEqual(args.metrics,['bertscore_full'])

    def test_subprocess_interrupt_resume_error_and_no_tty(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            shutil.copy(ROOT/'terminal_ui.py',r)
            (r/'stub.py').write_text(STUB)
            (r/'evaluate_v2.sh').write_text('#!/bin/bash\nexec python3 stub.py "$@"\n')
            def command(mode,name,*extra):
                return [sys.executable,str(r/'terminal_ui.py'),'--ui',mode,'--ui-log',str(r/name),'--run-dir','unused','--metrics','bertscore',*extra]
            def events(name):
                return [json.loads(line) for line in (r/(name+'.jsonl')).read_text().splitlines()]
            proc=subprocess.Popen(command('plain','first.log'),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                deadline=time.monotonic()+10
                while time.monotonic()<deadline:
                    p=r/'first.log'
                    if p.exists() and '[bertscore 2/6]' in p.read_text(): break
                    time.sleep(.02)
                else: self.fail('No progress before interruption')
                proc.send_signal(signal.SIGINT)
                stdout,stderr=proc.communicate(timeout=10)
                self.assertEqual(proc.returncode,130,stdout+stderr)
                before=len((r/'persisted.txt').read_text().splitlines())
                self.assertTrue(2<=before<6)
                self.assertTrue(events('first.log')[-1]['interrupted'])
            finally:
                if proc.poll() is None: proc.kill(); proc.communicate()
            res=subprocess.run(command('rich','second.log','--theme','light'),capture_output=True,text=True,timeout=15)
            self.assertEqual(res.returncode,0,res.stdout+res.stderr)
            self.assertIn('Sem TTY',res.stderr)
            self.assertIn(f'6 complete ({before} reused)',res.stdout)
            self.assertIsNone(events('second.log')[0]['theme_resolved'])
            self.assertEqual(events('second.log')[0]['theme_requested'],'light')
            self.assertNotIn('--theme',events('second.log')[0]['command'])
            end=events('second.log')[-1]
            self.assertEqual((end['completed'],end['cached']),(6,before))
            self.assertEqual(len((r/'persisted.txt').read_text().splitlines()),6)
            res=subprocess.run(command('quiet','failure.log','--simulate-error'),capture_output=True,text=True,timeout=10)
            self.assertEqual(res.returncode,7)
            self.assertIn('ERROR: simulated failure',res.stdout)
            self.assertTrue(any(e.get('event_type')=='metric_error' for e in events('failure.log')))
            self.assertEqual(events('failure.log')[-1]['returncode'],7)
            old=(r/'failure.log').read_bytes()
            res=subprocess.run(command('quiet','failure.log'),capture_output=True,text=True,timeout=10)
            self.assertEqual(res.returncode,2)
            self.assertEqual((r/'failure.log').read_bytes(),old)


if __name__=='__main__': unittest.main(verbosity=2)
