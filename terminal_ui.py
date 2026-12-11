#!/usr/bin/env python3
"""Read-only terminal monitor for the validated StrucSum evaluator (Linux)."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

METRICS = ('rouge', 'bertscore', 'bertscore_full')
LABELS = dict(rouge='ROUGE', bertscore='BERTScore', bertscore_full='BERTScore integral')
METHODS = ('vanilla', 'nap_fixo', 'nap_antes', 'nap_depois', 'nap_chi')
METHOD_LABELS = dict(vanilla='Vanilla', nap_fixo='NAP fixo', nap_antes='NAP antes', nap_depois='NAP depois', nap_chi='NAP χ')
INTEGRITY = re.compile(r'^Integrity OK: (\d+)/(\d+) valid inference jobs; (\d+) recorded failures\.$')
PROGRESS = re.compile(r'^\[(rouge|bertscore|bertscore_full) (\d+)/(\d+)\] (\(.*?\)) (ok|cached) \| elapsed (\d+(?:\.\d+)?)s$')
FINISHED = re.compile(r'^(rouge|bertscore|bertscore_full): (\d+) complete \((\d+) reused\)$')
ERROR = re.compile(r'^\[(rouge|bertscore|bertscore_full) (\d+)/(\d+)\].* ERROR: (.*)$')
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')



# No hard-coded background: preserve the user's terminal background and font.
# Explicit themes use RGB colors; the auto fallback uses the terminal's palette.
@dataclass(frozen=True)
class Palette:
    title: str
    border: str
    progress: str
    success: str
    warning: str
    error: str
    secondary: str
    track: str


PALETTES = {
    'dark': Palette('#67e8f9', '#64748b', '#38bdf8', '#4ade80', '#fbbf24', '#f87171', '#cbd5e1', '#475569'),
    'light': Palette('#0e7490', '#64748b', '#0369a1', '#15803d', '#a16207', '#b91c1c', '#475569', '#94a3b8'),
    'terminal': Palette('default', 'default', 'cyan', 'green', 'yellow', 'red', 'default', 'default'),
}


def resolve_theme(requested='auto', environ=None):
    """Use COLORFGBG when available; otherwise respect the terminal palette.

    COLORFGBG is optional and is only a heuristic, not a background RGB query.
    Never read stdin, issue OSC queries or change the user's terminal theme.
    """
    if requested in ('dark', 'light'):
        return requested
    env = os.environ if environ is None else environ
    value = env.get('COLORFGBG', '')
    try:
        bg = int(value.split(';')[-1])
    except (ValueError, TypeError, AttributeError):
        return 'terminal'
    if bg in (0, 1, 2, 3, 4, 5, 6, 8):
        return 'dark'
    if bg in (7, 9, 10, 11, 12, 13, 14, 15):
        return 'light'
    # xterm's 256-color cube / grayscale ramp; custom ANSI palettes may differ.
    if 16 <= bg <= 231:
        levels = (0, 95, 135, 175, 215, 255)
        i = bg - 16
        rgb = (levels[i // 36], levels[(i // 6) % 6], levels[i % 6])
    elif 232 <= bg <= 255:
        rgb = (8 + 10 * (bg - 232),) * 3
    else:
        return 'terminal'
    return 'light' if sum(c*w for c,w in zip(rgb,(.2126,.7152,.0722))) >= 128 else 'dark'


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def duration(seconds):
    if seconds is None:
        return '—'
    seconds = max(0, int(seconds + .5))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def clean(line):
    # Never interpret text emitted by a child as Rich markup or terminal controls.
    return ''.join(c for c in ANSI.sub('', line) if c.isprintable() or c == '\t')


@dataclass
class Metric:
    total: int | None = None
    done: int = 0
    cached: int = 0
    complete: bool = False
    last_elapsed: float = 0.0
    timings: deque = field(default_factory=lambda: deque(maxlen=30))
    seen: set = field(default_factory=set)

    @property
    def new(self):
        return self.done - self.cached

    @property
    def rate(self):
        return sum(self.timings) / len(self.timings) if len(self.timings) >= 2 and sum(self.timings) > 0 else None

    @property
    def eta(self):
        if self.total is None or self.rate is None or self.complete:
            return None
        return max(0, self.total - self.done) * self.rate


class Monitor:
    def __init__(self, args, log_path):
        self.args, self.log_path = args, log_path
        selected = [] if args.validate_only or args.report_only else list(dict.fromkeys(args.metrics))
        self.metrics = {m: Metric() for m in selected}
        self.start = time.monotonic()
        self.valid = self.expected = self.failed = None
        self.by_dataset, self.by_method = Counter(), Counter()
        self.target_dataset, self.target_method = None, None
        self.selected = None
        self.selected_documents = None
        self.active = None
        self.current = 'Verificando entradas / preparando execução'
        self.recent = deque(maxlen=5)
        self.errors = 0
        self.returncode = None
        self.interrupted = False
        self.loading = False
        self.warnings = 0
        self.cpu = self.ram = self.ram_used = self.ram_total = None
        self.gpu = []
        self.model = '—'
        self.documents = None
        try:
            info = json.loads((Path(args.run_dir)/'run_manifest.json').read_text(encoding='utf-8'))
            self.model = clean(str(info['config']['model']))
            self.documents = len(info['cohort'])
        except (OSError, ValueError, KeyError, TypeError):
            pass  # optional preview; the evaluator performs actual validation

    def load_targets(self, n):
        # Optional read-only preview of the validated evaluator's sorted job scope.
        # Do not supply denominators unless the manifest and job counts agree.
        try:
            run = Path(self.args.run_dir)
            manifest = json.loads((run/'run_manifest.json').read_text(encoding='utf-8'))
            expected = {(ds,int(doc),c) for ds,doc in manifest['cohort'] for c in manifest['config']['conditions']}
            seen, valid = set(), []
            for p in (run/'jobs').glob('*/result.json'):
                r = json.loads(p.read_text(encoding='utf-8'))
                k = (r['dataset'], int(r['doc_id']), r['condition'])
                if k in seen or k not in expected:
                    return
                seen.add(k)
                if r['status'] == 'ok':
                    valid.append(k)
            if len(valid) != self.valid or len(expected) != self.expected:
                return
            keys = sorted(valid)[:n]
            if len(keys) != n:
                return
            count = len(self.metrics)
            self.selected_documents = len({k[:2] for k in keys})
            self.target_dataset = Counter(k[0] for k in keys)
            self.target_method = Counter(k[2] for k in keys)
            self.target_dataset = Counter({k:v*count for k,v in self.target_dataset.items()})
            self.target_method = Counter({k:v*count for k,v in self.target_method.items()})
        except (OSError, ValueError, TypeError, KeyError):
            pass  # evaluator is authoritative; counts only if scope is unknown

    def note(self, kind, text):
        self.recent.append((kind, clean(text)))

    def feed(self, line):
        """Update only the monitor state. The evaluator remains the authority."""
        line = clean(line.strip())
        event = {'event': 'output', 'line': line}
        if m := INTEGRITY.fullmatch(line):
            self.valid, self.expected, self.failed = map(int, m.groups())
            n = min(self.valid, self.args.limit) if self.args.limit and self.args.limit > 0 else self.valid
            for met in self.metrics.values():
                met.total = n
            self.selected = n
            if self.metrics:
                self.load_targets(n)
            self.current = 'Integridade verificada'
            self.note('ok', line)
            return dict(event, event_type='integrity', valid=self.valid, expected=self.expected, failed=self.failed, selected=n)
        if m := PROGRESS.fullmatch(line):
            name, i, n, raw_key, state, elapsed = m.groups()
            i, n, elapsed = int(i), int(n), float(elapsed)
            try:
                ds, doc, condition = ast.literal_eval(raw_key)
                if not isinstance(ds, str) or type(doc) is not int or not isinstance(condition, str):
                    raise ValueError('Invalid job key')
            except (ValueError, TypeError, SyntaxError):
                self.note('warn', 'Linha de progresso não reconhecida: ' + line)
                return event
            key = (ds, doc, condition)
            met = self.metrics.setdefault(name, Metric())
            if key in met.seen:
                self.note('warn', 'Evento de progresso duplicado: ' + line)
                return dict(event, event_type='duplicate_progress', metric=name, key=list(key))
            met.seen.add(key)
            met.total = n
            # Count actual unique persisted results, not the ordinal in the log.
            met.done += 1
            if state == 'cached':
                met.cached += 1
            elif met.new > 1 and elapsed >= met.last_elapsed:
                # Ignore the first new record (may include model initialization).
                met.timings.append(elapsed - met.last_elapsed)
            met.last_elapsed = elapsed
            self.by_dataset[ds] += 1
            self.by_method[condition] += 1
            self.active = name
            self.loading = False
            self.current = f'Último: {LABELS[name]} · {ds} {doc:03d} · {METHOD_LABELS.get(condition, condition)}'
            return dict(event, event_type='progress', metric=name, index=i, total=n, key=list(key), state=state, elapsed=elapsed)
        if m := FINISHED.fullmatch(line):
            name, n, hits = m.groups()
            met = self.metrics.setdefault(name, Metric())
            # Completion summary is authoritative if any individual line was lost.
            met.total = met.done = int(n)
            met.cached = int(hits)
            met.complete = True
            self.active = None
            self.current = 'Consolidando resultados / preparando próxima métrica'
            self.note('ok', f'{LABELS[name]}: {n} completos ({hits} reutilizados)')
            return dict(event, event_type='metric_complete', metric=name, completed=int(n), cached=int(hits))
        if m := ERROR.fullmatch(line):
            self.errors += 1
            self.active = m[1]
            self.current = 'Falha de avaliação'
            self.note('error', line)
            return dict(event, event_type='metric_error', metric=m[1], index=int(m[2]), total=int(m[3]), error=m[4])
        if line.startswith('Loading RoBERTa-large'):
            self.loading = True
            self.current = 'Carregando RoBERTa-large · camada 17'
            self.note('info', line)
            return dict(event, event_type='model_loading')
        if 'Warning:' in line or 'not initialized from the model checkpoint' in line:
            self.warnings += 1
            self.note('warn', line)
            return dict(event, event_type='warning')
        if line.startswith(('Traceback (', 'Error:', 'ValueError:', 'RuntimeError:', 'KeyboardInterrupt')) or line == 'Pasta data/ ausente.':
            self.note('error', line)
        elif line and not line.startswith(('"', '{', '}', ']', '[')):
            self.note('info', line)
        return event

    @property
    def total(self):
        if not self.metrics or any(m.total is None for m in self.metrics.values()):
            return None
        return sum(m.total for m in self.metrics.values())

    @property
    def done(self):
        return sum(m.done for m in self.metrics.values())

    @property
    def cached(self):
        return sum(m.cached for m in self.metrics.values())

    @property
    def status(self):
        if self.interrupted:
            return 'INTERROMPIDO' if self.returncode is not None else 'INTERROMPENDO'
        if self.returncode is None:
            return 'EXECUTANDO'
        if self.returncode != 0:
            return f'FALHA (código {self.returncode})'
        if self.total is not None and self.done != self.total:
            return 'ENCERRADO · cobertura parcial'
        return 'CONCLUÍDO'


class Resources:
    """Host totals, not container quotas; sampling never blocks evaluation."""
    def __init__(self, monitor, use_gpu=True):
        self.monitor = monitor
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        try:
            import psutil
            self.psutil = psutil
        except ImportError:
            self.psutil = None
        self.nvidia = shutil.which('nvidia-smi') if use_gpu else None

    def run(self):
        p = self.psutil
        if p:
            p.cpu_percent(interval=None)
        last_gpu = 0.0
        while not self.stop.wait(1.0):
            if p:
                try:
                    vm = p.virtual_memory()
                    self.monitor.cpu = p.cpu_percent(interval=None)
                    self.monitor.ram_used = (vm.total - vm.available) / 2**30
                    self.monitor.ram_total = vm.total / 2**30
                    self.monitor.ram = vm.percent
                except Exception:
                    pass  # optional host telemetry, never a scientific failure
            if self.nvidia and time.monotonic() - last_gpu >= 3:
                last_gpu = time.monotonic()
                try:
                    q = subprocess.run([self.nvidia, '--query-gpu=index,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2, check=True)
                    self.monitor.gpu = [tuple(x.strip() for x in row.split(',')) for row in q.stdout.splitlines() if len(row.split(',')) == 4]
                except (OSError, subprocess.SubprocessError):
                    self.monitor.gpu = []

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        # The only potential slow call is an optional NVIDIA query (2 s timeout).
        self.thread.join(timeout=2.5)


def render(m, width=100, height=32, *, snapshot=False, theme="terminal"):
    """Bound the frame to the current viewport, reserving a column for autowrap.

    Snapshots go to scrollback and are deliberately narrower than live frames.
    Only the live frame uses the alternate screen; no evaluator state changes.
    """
    from rich import box
    from rich.console import Group
    from rich.constrain import Constrain
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text

    palette = PALETTES[theme]
    status_color = (palette.warning if m.interrupted else
                    palette.title if m.returncode is None else
                    palette.success if m.returncode == 0 else palette.error)
    event_styles = {'ok': palette.success, 'warn': palette.warning,
                    'error': palette.error, 'info': palette.secondary}

    def text(s, style=''):
        return Text(str(s), style=style, overflow='ellipsis', no_wrap=True)

    def panel(content, title, **kwargs):
        return Panel(content, title=text(title, palette.title),
                     border_style=palette.border, box=box.ROUNDED, **kwargs)

    def number(x):
        return '—' if x is None else str(x)

    width = max(1, min(width - 2, 100 if snapshot else 120))
    height = max(1, height)

    # A very short/narrow window needs a summary instead of clipped panels.
    # Keep the aggregate and status first; expose individual metrics as space permits.
    if width < 58 or height < 19:
        pending = '—' if m.total is None else str(max(0, m.total - m.done))
        pct = f' · {m.done/m.total:.0%}' if m.total else ''
        lines = [text(f'STRUCSUM · {m.status}', 'bold '+status_color)]
        if m.metrics:
            lines.append(text(f'{m.done}/{number(m.total)} registros{pct} · cache {m.cached}', 'bold'))
            for name, metric in m.metrics.items():
                lines.append(text(f'{LABELS[name]}: {metric.done}/{number(metric.total)}' + (f' · ETA {duration(metric.eta)}' if metric.eta is not None else '')))
            lines.append(text(f'Novos: {m.done-m.cached} · Pendentes: {pending}'))
        lines.append(text(f'Tempo: {duration(time.monotonic()-m.start)} · {m.args.device}'))
        lines.append(text(m.current, palette.title))
        if m.cpu is not None or m.ram is not None:
            cpu = f'{m.cpu:.0f}%' if m.cpu is not None else '—'
            ram = f'{m.ram:.0f}%' if m.ram is not None else '—'
            lines.append(text(f'CPU: {cpu} · RAM: {ram}'))
        lines.append(text(f'Avisos: {m.warnings} · Erros: {m.errors}'))
        if m.recent:
            kind, msg = m.recent[-1]
            lines.append(text(f'[{kind.upper()}] {msg}', event_styles[kind]))
        lines.append(text('Ctrl+C: interromper' if m.returncode is None else 'Detalhes no log.'))
        return Constrain(Group(*lines[:max(1,height-1)]), width=width)

    def bar(done, total, color=None, resource=False):
        color = color or palette.progress
        return ProgressBar(total=max(1, total or 1), completed=done, width=None,
                           pulse=total is None and m.returncode is None and not m.interrupted,
                           complete_style=color, finished_style=color if resource else palette.success, style=palette.track,
                           pulse_style=palette.progress)

    def count_text(done, targets, key):
        if targets is None:
            return str(done)
        total = targets[key]
        if total == 0:
            return '— (fora do recorte)' if done == 0 else str(done)
        if done > total:
            return str(done)  # optional preview inconsistent; avoid misleading percent
        return f'{done}/{total} · {done/total:.0%}'

    tight = width < 86 or height < 36 + min(2, len(m.gpu))
    summary = Table.grid(expand=True)
    summary.add_column(ratio=1); summary.add_column(justify='right')
    summary.add_row(text(f'Execução: {m.args.run_dir or "—"}', 'bold'), text(m.status, 'bold '+status_color))
    summary.add_row(text(f'Dispositivo: {m.args.device} · {m.args.threads} threads'), text(f'Tempo: {duration(time.monotonic()-m.start)}'))
    summary.add_row(text(f'Inferências válidas: {number(m.valid)}/{number(m.expected)}'), text(f'Falhas de inferência: {number(m.failed)}', palette.warning if m.failed else ''))
    if not tight:
        summary.add_row(text(f'Modelo gerador: {m.model}'), text(f'Documentos: {number(m.documents)}'))
    if m.selected is not None and m.metrics:
        scope = f'Selecionados: {m.selected} resumos'
        if m.selected_documents is not None:
            scope += f' · {m.selected_documents} docs'
        if m.args.limit is not None:
            scope += ' (teste)'
        summary.add_row(text(scope, 'bold'), text(''))
    summary.add_row(text(m.current, palette.title), text(''))

    table = Table(box=None, expand=True, padding=(0,1))
    table.add_column('Métrica', no_wrap=True)
    table.add_column('Progresso', ratio=1)
    table.add_column('Concluídos', justify='right', no_wrap=True)
    if not tight:
        table.add_column('Novos', justify='right'); table.add_column('Cache', justify='right'); table.add_column('ETA*', justify='right')
    for name, metric in m.metrics.items():
        row = [text(LABELS[name], 'bold' if m.active == name else ''), bar(metric.done, metric.total), text(f'{metric.done}/{number(metric.total)}')]
        if not tight:
            row.extend([text(metric.new), text(metric.cached, palette.title), text(duration(metric.eta) if metric.done < (metric.total or 0) else '—')])
        table.add_row(*row)
    if not m.metrics:
        table.add_row(text('Somente validação/relatório'), text('—'), text('—'), *([text('—')]*3 if not tight else []))
    total_row = Table.grid(expand=True); total_row.add_column(ratio=1); total_row.add_column(justify='right')
    pct = f' · {m.done/m.total*100:5.1f}%' if m.total else ''
    pending = '—' if m.total is None else str(max(0,m.total-m.done))
    if m.metrics:
        total_row.add_row(bar(m.done, m.total), text(f'{m.done}/{number(m.total)}{pct}'))
        total_row.add_row(text(f'Novos: {m.done-m.cached}  ·  Reutilizados: {m.cached}'), text(f'Pendentes: {pending}'))
        if not tight and m.active and m.metrics[m.active].rate:
            total_row.add_row(text(f'Ritmo recente: {60/m.metrics[m.active].rate:.1f} registros novos/min · {LABELS[m.active]}'), text(''))
    else:
        total_row.add_row(text('Nenhum cálculo solicitado'), text(''))

    panels = [panel(summary, 'STRUCSUM / EVALUATOR V2'),
              panel(Group(table, total_row), 'AVALIAÇÃO · registros por família')]
    if not tight:
        counts = Table.grid(expand=True)
        counts.add_column(ratio=1); counts.add_column(ratio=1)
        corpus = Table(box=None, show_header=False, padding=(0,1), expand=True)
        corpus.add_column(); corpus.add_column(justify='right')
        for ds in sorted(set(m.by_dataset)|{'arxiv','pubmed'}):
            corpus.add_row(text({'arxiv':'ArXiv','pubmed':'PubMed'}.get(ds,ds)),text(count_text(m.by_dataset[ds], m.target_dataset, ds)))
        methods = Table(box=None, show_header=False, padding=(0,1), expand=True)
        methods.add_column(); methods.add_column(justify='right')
        for method in METHODS:
            methods.add_row(text(METHOD_LABELS[method]), text(count_text(m.by_method[method], m.target_method, method)))
        counts.add_row(panel(corpus, 'Registros por corpus', height=7), panel(methods, 'Registros por método', height=7))
        panels.append(counts)
    res = Table.grid(expand=True)
    res.add_column(no_wrap=True); res.add_column(ratio=1); res.add_column(justify='right', no_wrap=True)
    for label, value, detail in [('CPU', m.cpu, f'{m.cpu:.0f}%' if m.cpu is not None else 'indisponível'),
                                 ('RAM', m.ram, f'{m.ram_used:.1f}/{m.ram_total:.1f} GiB ({m.ram:.0f}%)' if m.ram is not None else 'indisponível')]:
        if value is None:
            res.add_row(text(label), text('—'), text(detail))
        else:
            res.add_row(text(label), bar(value,100,palette.warning if value>=85 else palette.progress, resource=True), text(detail))
    for idx, util, used, total in m.gpu[:2]:
        res.add_row(text(f'GPU {idx}'), text(f'{util}%'), text(f'VRAM: {used}/{total} MiB'))
    if height >= 27:
        panels.append(panel(res, 'RECURSOS · host'))
    events = []
    for kind, msg in list(m.recent)[-2 if tight else -3:]:
        style = event_styles[kind]
        events.append(text(f'[{kind.upper()}] {msg}',style))
    if not events:
        events = [text('Aguardando saída do avaliador…','')]
    if height >= 27:
        panels.append(panel(Group(*events), f'EVENTOS · avisos: {m.warnings} · erros de avaliação: {m.errors}'))
    if not tight:
        panels.append(text('* ETA da fase atual, baseada em novos registros recentes; cache futuro desconhecido.', palette.secondary))
    panels.append(text(('Ctrl+C: interromper com segurança · log: ' if m.returncode is None else 'Log: ') + str(m.log_path), palette.secondary))
    return Constrain(Group(*panels), width=width)


def parse(argv):
    # Consume only the UI flags. All evaluator flags stay with the original wrapper.
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument('--ui', choices=('auto','rich','plain','quiet'), default='auto')
    p.add_argument('--theme', choices=('auto','dark','light'), default='auto')
    p.add_argument('--ui-log', type=Path)
    p.add_argument('--ui-no-gpu', action='store_true')
    p.add_argument('--ui-help', action='store_true')
    ui, rest = p.parse_known_args(argv)
    if ui.ui_help:
        print('Uso: ./evaluate_v2_ui.sh [--ui auto|rich|plain|quiet] [--theme auto|dark|light] [--ui-log ARQUIVO] [--ui-no-gpu] <opções do avaliador>\n--help: ajuda original do avaliador; --ui-help: esta ajuda.')
        return ui, rest, None
    q = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    q.add_argument('--run-dir'); q.add_argument('--device',default='cpu'); q.add_argument('--threads',type=int,default=4)
    q.add_argument('--metrics',nargs='+',choices=METRICS,default=['rouge']); q.add_argument('--limit',type=int)
    q.add_argument('--validate-only',action='store_true'); q.add_argument('--report-only',action='store_true')
    q.add_argument('--output-dir')
    args, _ = q.parse_known_args(rest)
    return ui, rest, args


def reader(pipe, messages):
    try:
        for line in pipe:
            messages.put(('line',line))
    except Exception as exc:
        messages.put(('reader_error',repr(exc)))
    finally:
        messages.put(('eof',None))


def run_monitor(command, ui, args, log_path):
    log_path = log_path.absolute()
    log_path.parent.mkdir(parents=True,exist_ok=True)
    event_path = log_path.with_suffix(log_path.suffix+'.jsonl')
    mode = ui.ui
    theme = resolve_theme(ui.theme)
    if mode in ('auto','rich'):
        interactive = sys.stdout.isatty() and os.environ.get('TERM','') != 'dumb'
        if not interactive:
            if mode == 'rich':
                print('Sem TTY: usando modo plain.',file=sys.stderr,flush=True)
            mode = 'plain'
        else:
            try:
                from rich.console import Console
                from rich.live import Live
                from rich.screen import Screen
                mode = 'rich'
            except ImportError:
                print('Rich não instalado: usando modo plain.',file=sys.stderr,flush=True)
                mode = 'plain'
    m = Monitor(args,log_path)
    signals = deque()
    old_handlers = {}
    def remember(signum,frame):
        signals.append(signum)
    child = None
    live = None
    last_signal = None
    broken_output = False
    def output(line):
        nonlocal broken_output
        if not broken_output:
            try:
                print(line,end='',flush=True)
            except BrokenPipeError:
                broken_output = True
    def stop_live():
        nonlocal live
        if live is not None:
            try: live.stop()
            except Exception: pass
            live = None
    with ExitStack() as stack:
        # Exclusive filenames prevent clobbering logs from concurrent attempts.
        log = stack.enter_context(log_path.open('x',encoding='utf-8',buffering=1))
        events = stack.enter_context(event_path.open('x',encoding='utf-8',buffering=1))
        def record(e):
            events.write(json.dumps({'time':stamp(),**e},ensure_ascii=False,allow_nan=False)+'\n')
            events.flush()
        log.write(f'[{stamp()}] $ {shlex.join(command)}\n')
        record({'event':'start','command':command,'ui':mode, 'theme_requested':ui.theme, 'theme_resolved':theme if mode=='rich' else None})
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            old_handlers[sig]=signal.signal(sig,remember)
        try:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True, text=True, encoding='utf-8', errors='replace', bufsize=1)
            messages=queue.Queue()
            t=threading.Thread(target=reader,args=(child.stdout,messages),daemon=True); t.start()
            if mode=='rich':
                try:
                    console=Console()
                    # Alternate screen prevents animated frames from polluting
                    # scrollback. Screen overwrites stale cells after a resize.
                    live=Live(Screen(render(m,console.width,console.height,theme=theme), application_mode=True),
                              console=console,screen=True,auto_refresh=False,transient=True,
                              redirect_stdout=False,redirect_stderr=False,vertical_overflow='crop')
                    live.start(refresh=True)
                    stack.enter_context(Resources(m,not ui.ui_no_gpu))
                except Exception as exc:
                    stop_live()
                    mode='plain'
                    msg=f'Interface indisponível ({exc!r}); continuando em plain.'
                    log.write(msg+'\n'); output(msg+'\n'); record({'event':'ui_fallback','error':repr(exc)})
            elif mode=='quiet':
                output(f'StrucSum: executando. Log: {log_path}\n')
            eof=False; next_refresh=0.0
            while not eof or child.poll() is None:
                while signals:
                    sig=signals.popleft()
                    last_signal=sig
                    m.interrupted=True
                    m.current='Aguardando encerramento do avaliador'
                    m.note('warn', f'Sinal {signal.Signals(sig).name} encaminhado ao processo')
                    record({'event':'signal','signal':sig})
                    log.write(f'[{stamp()}] signal {signal.Signals(sig).name}\n')
                    if child.poll() is None:
                        # evaluate_v2.sh execs podman; Podman forwards signals by default.
                        try: child.send_signal(sig)
                        except ProcessLookupError: pass
                try:
                    typ, payload=messages.get(timeout=.15)
                except queue.Empty:
                    typ=None
                if typ=='line':
                    log.write(payload); log.flush()
                    e=m.feed(payload); record(e)
                    if mode=='plain': output(payload)
                    elif mode=='quiet' and e.get('event_type') in ('integrity','metric_complete','metric_error'): output(payload)
                elif typ=='eof':
                    eof=True
                elif typ=='reader_error':
                    raise RuntimeError('Falha ao ler a saída do avaliador: '+payload)
                now=time.monotonic()
                if live is not None and now>=next_refresh:
                    try:
                        live.update(Screen(render(m,console.width,console.height,theme=theme), application_mode=True),refresh=True)
                        next_refresh=now+.5
                    except Exception as exc:
                        stop_live(); mode='plain'
                        msg=f'Interface indisponível ({exc!r}); continuando em plain.'
                        log.write(msg+'\n'); output(msg+'\n'); record({'event':'ui_fallback','error':repr(exc)})
            raw_rc=child.wait()
            # Conventional shell exit status for termination by signal.
            m.returncode=128-raw_rc if raw_rc<0 else raw_rc
            if m.interrupted and m.returncode==0:
                m.returncode=128+(last_signal or signal.SIGINT)
            if m.returncode!=0 and not m.interrupted:
                m.current='Consulte o log para diagnosticar a falha'
            elif m.interrupted:
                m.current='Repita o mesmo comando para retomar'
            else:
                m.current='Processo encerrado · consulte o manifesto de avaliação'
            record({'event':'exit','returncode':m.returncode,'raw_returncode':raw_rc,'interrupted':m.interrupted,'completed':m.done,'cached':m.cached,'expected_records':m.total,'elapsed':time.monotonic()-m.start})
            log.write(f'[{stamp()}] exit={m.returncode} completed={m.done} cached={m.cached}\n')
            if live:
                # Restore the normal terminal before printing exactly one static
                # report. Do not leave a LiveRender frame in terminal history.
                stop_live()
                try:
                    console.print(render(m,console.width,console.height,snapshot=True,theme=theme), soft_wrap=True)
                except Exception as exc:
                    log.write(f'Falha ao renderizar relatório final: {exc!r}\n')
                    record({'event':'ui_snapshot_error','error':repr(exc)})
            detail = f'registros {m.done}/{m.total if m.total is not None else "—"} | cache {m.cached}' if m.metrics else 'sem cálculo de novas métricas'
            output(f'\nStrucSum: {m.status} | {detail} | {duration(time.monotonic()-m.start)}\nLog: {log_path}\nEventos: {event_path}\n')
            return m.returncode
        finally:
            stop_live()
            if child is not None and child.poll() is None:
                # A wrapper failure must not silently abandon an active evaluation.
                try:
                    child.send_signal(signal.SIGINT)
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.send_signal(signal.SIGTERM)
                    child.wait(timeout=10)
                finally:
                    if child.poll() is None:
                        print('ATENÇÃO: confira podman ps; o processo não confirmou encerramento.',file=sys.stderr)
            if child is not None and child.stdout is not None and child.poll() is not None:
                child.stdout.close()
            for sig,handler in old_handlers.items(): signal.signal(sig,handler)


def main(argv=None):
    ui, rest, args=parse(sys.argv[1:] if argv is None else argv)
    if args is None: return 0
    root=Path(__file__).resolve().parent
    os.chdir(root)
    # Do not modify evaluate_v2.sh, evaluator_v2.py, image or protocol files.
    if not (root/'evaluate_v2.sh').is_file():
        print('evaluate_v2.sh não encontrado na raiz do projeto.',file=sys.stderr); return 2
    if not rest or '--help' in rest or '-h' in rest:
        return subprocess.call(['bash',str(root/'evaluate_v2.sh'),*rest])
    if ui.ui_log:
        path=ui.ui_log
    else:
        name=Path(args.run_dir or 'evaluation').name or 'evaluation'
        name=re.sub(r'[^a-zA-Z0-9_.-]','_',name)
        path=Path('results/terminal_logs')/f'{name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}.log'
    try:
        return run_monitor(['bash',str(root/'evaluate_v2.sh'),*rest],ui,args,path)
    except FileExistsError as exc:
        print(f'Log já existe; escolha outro --ui-log: {exc}',file=sys.stderr); return 2
    except (OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print(f'Erro do monitor: {exc}. Consulte o log e podman ps.',file=sys.stderr); return 1


if __name__=='__main__':
    sys.exit(main())
