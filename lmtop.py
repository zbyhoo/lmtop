#!/usr/bin/env python3
"""lmtop — terminalowy panel do modeli LM Studio (nakładka na `lms`)."""

import curses
import json
import locale
import os
import plistlib
import re
import shutil
import subprocess
import sys
import threading
import textwrap
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from xml.parsers.expat import ExpatError

from cpu_usage import CpuSampler, CpuUsage, engine_processes
from terminal_ui import RGBScreen, SELECTION, blend, supports_rgb

LMS = shutil.which("lms") or os.path.expanduser("~/.lmstudio/bin/lms")
PARAMS_FILE = os.path.expanduser("~/.config/lmtop/params.json")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

STATUS_PL = {"idle": "bezczynny", "generating": "generuje", "loading": "ładuje",
             "processingPrompt": "czyta", "computingEmbedding": "embedding",
             "computingDecision": "decyzja"}
BASE_CONTEXT = 4096

# (klucz, etykieta, podpowiedź przy pustym polu)
FIELDS = [
    ("context", "Kontekst (tokeny)", "puste = wg LM Studio, bywa maksymalny"),
    ("gpu", "GPU", "auto | max | off | 0–1"),
    ("parallel", "Równoległość", "domyślna"),
    ("ttl", "TTL (sekundy)", "bez limitu"),
    ("identifier", "Identyfikator", "nazwa modelu"),
]


# ---------- lms i system ----------

def lms(*args, timeout=30):
    try:
        p = subprocess.run([LMS, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)
    return p.returncode, ANSI.sub("", p.stdout.decode("utf-8", "replace"))


def lms_json(*args):
    try:
        p = subprocess.run([LMS, *args, "--json"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, timeout=20)
        return json.loads(p.stdout.decode("utf-8", "replace"))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


@lru_cache(maxsize=1)
def total_ram():
    return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL))


def parse_vm_stat(out, total):
    """Użyta pamięć macOS, pojemność i fizyczny rozmiar kompresora w bajtach."""
    page = int(re.search(r"page size of (\d+)", out).group(1))
    counts = {key: int(n) for key, n in re.findall(r"^([^:\n]+):[ \t]+(\d+)", out, re.M)}
    # Strony anonimowe obejmują też nieaktywne dane aplikacji. Pomijamy
    # pamięć podręczną plików i strony, które system może od razu zwolnić.
    anonymous = counts.get("Anonymous pages")
    if anonymous is None:
        anonymous = (counts["Pages active"] + counts["Pages inactive"] +
                     counts["Pages speculative"] - counts["File-backed pages"])
    apps = max(0, anonymous - counts["Pages purgeable"])
    compressed = counts["Pages occupied by compressor"]
    used = (apps + counts["Pages wired down"] + compressed) * page
    return used, total, compressed * page


def memory():
    try:
        out = subprocess.check_output(["vm_stat"], stderr=subprocess.DEVNULL).decode()
        return parse_vm_stat(out, total_ram())
    except (OSError, ValueError, KeyError, AttributeError, subprocess.SubprocessError):
        return None


def gpu_usage():
    """Procent zajętości GPU całego Maca z jednym akceleratorem."""
    try:
        raw = subprocess.check_output(["ioreg", "-a", "-r", "-d", "1", "-c", "IOAccelerator"],
                                      stderr=subprocess.DEVNULL, timeout=1)
        devices = plistlib.loads(raw)
        if isinstance(devices, list) and len(devices) == 1:
            usage = devices[0]["PerformanceStatistics"]["Device Utilization %"]
            if type(usage) in (float, int) and 0 <= usage <= 100:
                return usage
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, ExpatError,
            ValueError, KeyError, TypeError):
        return None


def engine_rss(loaded, processes):
    if processes and len(processes) == len(loaded) and all(size for _, size in processes.values()):
        return sum(size for _, size in processes.values())


def gb(n):
    if not n:
        return "—"
    return "%.1f GB" % (n / 1e9) if n >= 1e9 else "%.0f MB" % (n / 1e6)


def num(n):
    return "—" if n is None else "{:,}".format(n).replace(",", " ")


def fit(s, width, right=False):
    s = str(s)
    if len(s) > width:
        s = s[:max(width - 1, 0)] + "…" if width > 0 else ""
    return s.rjust(width) if right else s.ljust(width)


def bar(frac, width):
    full = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * full + "░" * (width - full)


# ---------- stan odświeżany w tle ----------

def estimate_key(m):
    return m.get("modelKey"), m.get("contextLength"), m.get("parallel")


def context_cost(model, estimates):
    """Przyrost względem 4096 tokenów dla tej samej konfiguracji."""
    key, ctx, parallel = estimate_key(model)
    if not ctx:
        return None
    if ctx <= BASE_CONTEXT:
        return 0
    total = estimates.get((key, ctx, parallel))
    base = estimates.get((key, BASE_CONTEXT, parallel))
    return total - base if total and base and total >= base else None


def model_memory(loaded, estimates):
    """Wyznacz dwie części szacunku, o ile znamy obie dla każdej instancji."""
    models = context = 0
    for model in loaded:
        total = estimates.get(estimate_key(model))
        extra = context_cost(model, estimates)
        if not total or extra is None:
            return None
        models += total - extra
        context += extra
    return models, context


def memory_parts(used, forecast, rss, loaded):
    """Nie dopasowuj prognoz do pomiaru na siłę."""
    if rss:
        sizes = [m.get("sizeBytes") for m in loaded]
        if all(sizes) and sum(sizes) <= rss <= used:
            weights = sum(sizes)
            return used - rss, weights, rss - weights
        return None
    if forecast is not None and sum(forecast) <= used:
        return (used - sum(forecast), *forecast)


def estimate_bytes(key, context, parallel):
    args = ["load", key, "--estimate-only", "-c", str(context)]
    if parallel:
        args += ["--parallel", str(parallel)]
    rc, out = lms(*args, timeout=30)
    if rc:
        return None
    match = re.search(r"Estimated Total Memory:\s*(\d+(?:[.,]\d+)?)\s*([KMGT]i?B|Bytes)\b", out)
    if not match:
        return None
    value, unit = match.groups()
    base = 1024 if "i" in unit else 1000
    return round(float(value.replace(",", ".")) * base ** "BKMGT".index(unit[0])) or None


class Estimates(threading.Thread):
    """Szacunki dla bieżących konfiguracji. Wywołania lms nie blokują odczytu statusu."""

    def __init__(self):
        super().__init__(daemon=True)
        self.keys = set()
        self.values = {}
        self.wake = threading.Event()

    def update(self, loaded):
        keys = {estimate_key(m) for m in loaded if m.get("modelKey") and m.get("contextLength")
                and m.get("type") == "llm"}
        keys.update((k, BASE_CONTEXT, p) for k, c, p in list(keys) if c > BASE_CONTEXT)
        self.keys = keys
        self.wake.set()

    def run(self):
        retry = {}
        while True:
            self.wake.wait()
            self.wake.clear()
            keys = self.keys
            for key in self.values.keys() - keys:
                self.values.pop(key)
                retry.pop(key, None)
            for key in sorted(keys, key=lambda k: -k[1]):
                if key not in self.keys or retry.get(key, 0) > time.monotonic():
                    continue
                if self.values.get(key) is None:
                    self.values[key] = estimate_bytes(*key)
                    retry[key] = time.monotonic() + 60


# llama.cpp podaje stan pojedynczego zadania, także przy równoległych zapytaniach.
GENERATION = re.compile(r"\bn_gen\s*=\s*(\d+),\s*tg\s*=\s*(\d+(?:\.\d+)?) t/s"
                        r"(?:,\s*tg_3s\s*=\s*(\d+(?:\.\d+)?) t/s)?")
PROMPT_PROGRESS = re.compile(r"Prompt processing progress:\s*([0-9]+(?:\.[0-9]+)?)%")


@dataclass(eq=False)
class Response:
    stamp: str
    ident: str
    stats: dict
    text: str = field(repr=False)
    _width: int = field(default=0, init=False)
    _lines: list = field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        # Log jest niezaufanym tekstem, również przy wyświetlaniu przez curses.
        text = self.text if isinstance(self.text, str) else ""
        clipped = len(text) > 65536
        text = ANSI.sub("", text[:65536]).replace("\r\n", "\n").expandtabs(4)
        self.text = "".join(c if c.isprintable() or c == "\n" else " "
                            for c in unicodedata.normalize("NFC", text)).strip("\n")
        if clipped:
            self.text += "\n[… pominięto dalszą część odpowiedzi]"

    def snippet(self, width):
        text = self.text[:width + 1].replace("\n", " ").strip() or "Brak tekstu"
        cells = 0
        for i, char in enumerate(text):
            cells += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
            if cells >= width:
                return text[:i] + "…"
        return text

    def lines(self, width):
        if width != self._width:
            self._width = width
            self._lines = []
            wrapper = textwrap.TextWrapper(width, break_on_hyphens=False)
            for paragraph in self.text.split("\n"):
                for line in wrapper.wrap(paragraph) or [""]:
                    start = cells = 0
                    for i, char in enumerate(line):
                        size = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
                        if cells + size > width:
                            self._lines.append(line[start:i])
                            start, cells = i, 0
                        cells += size
                    self._lines.append(line[start:])
        return self._lines


class Activity:
    def __init__(self):
        self.live, self.last = {}, {}
        self.responses = deque(maxlen=12)
        self.events = deque(maxlen=64)
        self.only_model = None
        self.progress = {}
        self.totals = {}
        self.stop = threading.Event()
        self.processes = set()
        self.lock = threading.Lock()
        self.threads = []

    def start(self):
        for source in ("model", "runtime", "server"):
            thread = threading.Thread(target=self.stream, args=(source,), daemon=True)
            thread.start()
            self.threads.append(thread)

    def close(self):
        self.stop.set()
        with self.lock:
            for process in self.processes:
                process.terminate()
        for thread in self.threads:
            thread.join(timeout=1)

    def stream(self, source):
        args = [LMS, "log", "stream", "--json", "--source", source]
        if source == "model":
            args += ["--filter", "output", "--stats"]
        while not self.stop.is_set():
            try:
                with self.lock:
                    if self.stop.is_set():
                        return
                    process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                               stderr=subprocess.DEVNULL)
                    self.processes.add(process)
                try:
                    with process:
                        for line in process.stdout:
                            self.read_line(line)
                            del line
                finally:
                    with self.lock:
                        self.processes.discard(process)
            except OSError:
                pass
            self.stop.wait(10)

    def read_line(self, line):
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            return  # np. komunikat startowy CLI
        if isinstance(event, dict):
            self.record(event.get("data"))

    def event(self, ident, message):
        self.events.appendleft((time.strftime("%H:%M:%S"), ident, message))

    def record(self, data):
        if not isinstance(data, dict):
            return
        if data.get("type") == "server.log":
            # Te raporty nie zawierają identyfikatora. Nie zgaduj przy wielu modelach.
            ident = self.only_model
            content = data.get("content")
            if ident and isinstance(content, str):
                match = PROMPT_PROGRESS.search(content)
                if match:
                    percent = float(match[1])
                    previous = self.progress.get(ident)
                    if previous is None or percent < previous[1]:
                        self.event(ident, "Czytanie wejścia")
                    if percent == 100 and (not previous or previous[1] < 100):
                        self.event(ident, "Wejście przetworzone")
                    self.progress[ident] = (time.monotonic(), percent)
            return
        if not isinstance(data.get("modelIdentifier"), str):
            return
        ident = data["modelIdentifier"]
        if data.get("type") == "runtime.log" and isinstance(data.get("message"), str):
            match = GENERATION.search(data["message"])
            if match:
                count, avg, recent = match.groups()
                self.live[ident] = (time.monotonic(), int(count), float(recent or avg), bool(recent), float(avg))
                self.progress.pop(ident, None)
                self.event(ident, "%s tok.  ·  %.1f tok/s" % (num(int(count)), float(recent or avg)))
        elif data.get("type") == "llm.prediction.output":
            self.live.pop(ident, None)
            self.progress.pop(ident, None)
            stats = data.get("stats")
            if not isinstance(stats, dict):
                stats = {}
            # Treść trafia wyłącznie do ograniczonej historii w RAM.
            keys = ("predictedTokensCount", "promptTokensCount", "tokensPerSecond",
                    "timeToFirstTokenSec", "totalTimeSec")
            metrics = {k: stats[k] for k in keys if isinstance(stats.get(k), (int, float))}
            self.last[ident] = metrics
            output = data.get("output")
            if metrics or (isinstance(output, str) and output.strip()):
                count, prompts, tokens = self.totals.get(ident, (0, 0, 0))
                self.totals[ident] = (count + 1, prompts + metrics.get("promptTokensCount", 0),
                                     tokens + metrics.get("predictedTokensCount", 0))
                self.responses.appendleft(Response(time.strftime("%H:%M:%S"), ident, metrics, output))
                rate = metrics.get("tokensPerSecond")
                label = "Gotowe  ·  %s tok." % num(metrics.get("predictedTokensCount"))
                self.event(ident, label + ("  ·  %.1f tok/s" % rate if rate is not None else ""))

    def sync(self, loaded, previous):
        now = time.monotonic()
        starts = {(m["identifier"], m.get("status")): m.get("_since") for m in previous}
        ids = {m["identifier"] for m in loaded}
        self.only_model = loaded[0]["identifier"] if len(loaded) == 1 else None
        for cache in (self.live, self.last, self.progress):
            for ident in cache.keys() - ids:
                cache.pop(ident, None)
        for m in loaded:
            ident = m["identifier"]
            status = m.get("status")
            if (ident, status) not in starts and status:
                self.event(ident, STATUS_PL.get(status, status).capitalize())
            if status != "generating":
                self.live.pop(ident, None)
            if status and status != "idle":
                m["_since"] = starts.get((ident, status)) or now
            else:
                m.pop("_since", None)

    def current(self, model):
        sample = self.live.get(model["identifier"])
        if model.get("status") == "generating" and sample and time.monotonic() - sample[0] < 6:
            return sample


class Poller(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.disk, self.loaded = [], []
        self.server, self.mem, self.error = None, None, None
        self.rss = None
        self.cpu = CpuUsage()
        self.gpu = None
        self.estimates = Estimates()
        self.activity = Activity()
        self._wake, self._full = threading.Event(), threading.Event()

    def refresh(self):
        self._full.set()
        self._wake.set()

    def run(self):
        tick = 0
        self.estimates.start()
        cpu = CpuSampler()
        streaming = False
        while True:
            full = tick % 8 == 0 or self._full.is_set()
            self._full.clear()
            loaded = lms_json("ps")
            processes = engine_processes(loaded or [])
            self.cpu, self.gpu = cpu.sample(processes), gpu_usage()
            if loaded is None:
                self.error = "LM Studio nie odpowiada"
                self.rss = None
                self.loaded = []
                self.activity.sync([], [])
            else:
                if not streaming:
                    self.activity.start()
                    streaming = True
                self.activity.sync(loaded, self.loaded)
                self.rss = engine_rss(loaded, processes)
                self.error, self.loaded = None, loaded
                self.estimates.update(loaded)
                if full or tick % 3 == 0:
                    self.server = lms_json("server", "status")
                if full:
                    disk = lms_json("ls")
                    if disk is not None:
                        self.disk = sorted(disk, key=lambda m: (m.get("type") != "llm", m.get("modelKey", "")))
            self.mem = memory()
            tick += 1
            self._wake.wait(1.0 if loaded else 2.0)
            self._wake.clear()


class Job(threading.Thread):
    """Jedna operacja lms w tle; z wyjścia wyłuskuje procent postępu."""

    def __init__(self, label, args, done, on_finish, replace=None, on_success=None):
        super().__init__(daemon=True)
        self.label, self.args, self.done, self.on_finish = label, args, done, on_finish
        self.replace, self.on_success = replace, on_success
        self.percent, self.running, self.ok, self.msg = None, True, None, ""

    def prepare_reload(self):
        # Sprawdź ponownie stan po zatwierdzeniu formularza, tuż przed zwolnieniem.
        ident = self.replace["identifier"]
        loaded = lms_json("ps")
        if loaded is None:
            return "Nie udało się potwierdzić stanu modelu"
        current = next((m for m in loaded if m.get("identifier") == ident), None)
        if not current or estimate_key(current) != estimate_key(self.replace):
            return "Instancja się zmieniła. Otwórz ponownie parametry."
        if current.get("status") != "idle" or current.get("queued"):
            return "Model jest zajęty. Spróbuj po zakończeniu generacji."
        if current.get("engineConfigFileEnabled"):
            return "Model korzysta z zewnętrznej konfiguracji silnika. Zachowano instancję."
        if "--identifier" in self.args:
            new_id = self.args[self.args.index("--identifier") + 1]
            if new_id != ident and any(m.get("identifier") == new_id for m in loaded):
                return "Identyfikator jest już zajęty"
        rc, out = lms("unload", "--", ident, timeout=60)
        if rc:
            return "Nie udało się zwolnić modelu: " + out.strip()
        return None

    def run(self):
        if self.replace:
            error = self.prepare_reload()
            if error:
                self.ok, self.msg, self.running = False, error, False
                self.on_finish()
                return
        text = ""
        try:
            with subprocess.Popen([LMS, *self.args], stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as p:
                buf = b""
                while True:
                    chunk = os.read(p.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    buf = (buf + chunk)[-8192:]
                    text = ANSI.sub("", buf.decode("utf-8", "replace"))
                    found = re.findall(r"(\d+)%", text)
                    if found:
                        self.percent = int(found[-1])
                rc = p.wait()
        except OSError as e:
            rc, text = 1, str(e)
        lines = [l.strip() for l in re.split(r"[\r\n]+", text)
                 if l.strip() and not l.strip().startswith("Loading")]
        self.ok = rc == 0
        if self.ok:
            took = re.search(r"in ([\d.]+)s", text)
            self.msg = self.done + (" (%s s)" % took.group(1) if took else "")
            if self.on_success:
                self.on_success()
        else:
            prefix = "Zwolniono model, ładowanie nie powiodło się: " if self.replace else "Błąd: "
            self.msg = prefix + (" ".join(lines[-3:]) or "kod %d" % rc)
        self.running = False
        self.on_finish()


# ---------- interfejs ----------

def ttl_text(m):
    if not m.get("ttlMs"):
        return "—"
    left = m["ttlMs"] / 1000
    if m.get("lastUsedTime") and m.get("status") == "idle":
        left -= time.time() - m["lastUsedTime"] / 1000
    return "%d:%02d" % divmod(max(0, int(left)), 60)


class History:
    """Jedna próbka na sekundę, niezależnie od tempa odrysowywania terminala."""

    DEVICE_SECONDS = 480

    def __init__(self):
        self.ram = deque(maxlen=240)
        self.cpu = deque(maxlen=self.DEVICE_SECONDS)
        self.gpu = deque(maxlen=self.DEVICE_SECONDS)
        self.rates = {}
        self.states = {}
        self.second = None

    def sample(self, mem, loaded, activity, parts, cpu, gpu=None):
        now = int(time.monotonic())
        if now == self.second:
            return
        gap = min(now - self.second - 1, self.DEVICE_SECONDS) if self.second is not None else 0
        self.second = now
        self.ram.extend([None] * gap)
        # Granice kolorowych pasm jako ułamki całkowitej pamięci.
        bands = None
        if mem:
            used, total = mem
            bands = (used / total,)
            if parts:
                bands = (parts[0] / total, (parts[0] + parts[1]) / total, used / total)
        self.ram.append(bands)
        self.cpu.extend([(None, None)] * gap)
        # Nie przypisuj całego CPU pozostałym procesom, jeśli brakuje pomiaru LLM.
        other = cpu.total if not loaded else None
        if cpu.total is not None and cpu.engine is not None:
            other = max(0, cpu.total - cpu.engine)
        self.cpu.append((other, cpu.engine))
        self.gpu.extend([None] * gap)
        self.gpu.append(gpu)
        self.rates = {m["identifier"]: self.rates.get(m["identifier"], deque(maxlen=240)) for m in loaded}
        self.states = {key: self.states.get(key, deque(maxlen=240)) for key in self.rates}
        for m in loaded:
            series = self.rates[m["identifier"]]
            sample = activity.current(m)
            series.extend([None] * gap)
            series.append(sample[2] if sample else None)
            states = self.states[m["identifier"]]
            states.extend([None] * gap)
            states.append(m.get("status"))


class App:
    TITLE = curses.A_BOLD
    help_open = False
    theme_name = "btop"
    reader = False
    reading = None
    scroll = 0
    page_rows = 1
    FRAMES = (0,) * 7
    KEY = curses.A_BOLD
    shades = {}
    cpu_shades = ()

    def __init__(self, scr):
        self.scr = scr
        self.poll = Poller()
        self.poll.start()
        self.focus = "disk"
        self.history = History()
        self.sel = {"disk": 0, "loaded": 0}
        self.job = None
        self.flash = ("", 0, 0)  # tekst, kolor, do kiedy
        self.form = None
        self.confirm = None  # (pytanie, akcja)
        try:
            with open(PARAMS_FILE) as f:
                self.saved = json.load(f)
        except (OSError, ValueError):
            self.saved = {}
        try:
            curses.curs_set(0)
        except curses.error:
            pass  # starsze terminale nie potrafią ukryć kursora
        self.theme()
        scr.timeout(250)

    # --- rysowanie ---

    def theme(self, name=None):
        terminal = (name or os.getenv("LMTOP_THEME")) == "terminal"
        if not isinstance(self.scr, RGBScreen) and supports_rgb():
            self.scr = RGBScreen(self.scr)
        rgb_screen = isinstance(self.scr, RGBScreen)
        if rgb_screen:
            self.scr.palette(terminal)
        elif terminal and curses.has_colors():
            try:
                curses.use_default_colors()
            except curses.error:
                terminal = False
        self.theme_name = "terminal" if terminal else "btop"
        self.shades = {}
        # Odcienie btop w RGB, xterm-256 oraz numery kolorów palety terminala.
        colors = {
            "GREEN":  (0x78D49C, 114, 2),
            "YELLOW": (0xD9C46A, 185, 3),
            "RED":    (0xD65D5D, 167, 1),
            "SYSTEM": (0x939993, 246, 7),
            "LABEL":  (0xAAAAAA, 248, 7),
            "LINE":   (0x424542, 238, 7),
            "SELECT": (0xE2EEE5, 255, 7),
            "TITLE":  (0xEEEEEE, 255, 7),
        }
        if terminal:
            for i, (name, (_, _, basic)) in enumerate(colors.items(), 1):
                attr = 0
                if name in ("GREEN", "YELLOW", "RED"):
                    if rgb_screen:
                        attr = self.scr.style(basic)
                    elif curses.has_colors():
                        curses.init_pair(i, basic, -1)
                        attr = curses.color_pair(i)
                setattr(self, name, attr)
            self.LINE = curses.A_DIM
            self.SELECT = curses.A_REVERSE
            if not rgb_screen:
                self.scr.bkgd(" ", 0)
        elif rgb_screen:
            for name, (rgb, _, _) in colors.items():
                setattr(self, name, self.scr.style(rgb, SELECTION if name == "SELECT" else 0))
            self.shades = {getattr(self, name): [self.scr.style(blend(0, colors[name][0], i / 10))
                                                 for i in range(3, 11)]
                           for name in ("GREEN", "YELLOW", "SYSTEM", "LABEL")}
        elif curses.has_colors():
            rich = curses.COLORS >= 256
            black = 16 if rich else curses.COLOR_BLACK
            for i, (name, (_, index, basic)) in enumerate(colors.items(), 1):
                bg = (22 if rich else 2) if name == "SELECT" else black
                curses.init_pair(i, index if rich else basic, bg)
                setattr(self, name, curses.color_pair(i))
            curses.init_pair(9, 252 if rich else curses.COLOR_WHITE, black)
            self.scr.bkgd(" ", curses.color_pair(9))
        else:
            for name in colors:
                setattr(self, name, curses.A_REVERSE if name == "SELECT" else 0)
        if not rgb_screen:
            self.scr.clearok(True)
        self.TITLE |= curses.A_BOLD
        self.ACCENT, self.CONTEXT, self.KEY = self.GREEN, self.YELLOW, self.RED
        self.cpu_shades = (self.GREEN, self.GREEN, self.GREEN, self.YELLOW, self.YELLOW)
        if rgb_screen and not terminal:
            self.cpu_shades = tuple(self.scr.style(blend(0x76CB91, 0xD6CE5E, i / 15)) for i in range(16))
        self.FRAMES = (self.GREEN | curses.A_DIM, self.YELLOW | curses.A_DIM,
                       self.GREEN | curses.A_DIM, self.GREEN | curses.A_DIM,
                       self.LINE, self.LINE, self.LINE)

    def put(self, y, x, s, attr=0):
        h, w = self.scr.getmaxyx()
        if 0 <= y < h and 0 <= x < w:
            try:
                self.scr.addstr(y, x, s[:w - x], attr)
            except curses.error:
                pass  # zapis w prawym dolnym rogu zawsze zgłasza błąd

    def box(self, y, x, h, w, title, active=False, number=None):
        attr = self.FRAMES[number - 1] if number else self.LINE
        if active:
            attr = self.ACCENT
        self.put(y, x, "╭" + "─" * (w - 2) + "╮", attr)
        for i in range(1, h - 1):
            self.put(y + i, x, "│", attr)
            self.put(y + i, x + w - 1, "│", attr)
        self.put(y + h - 1, x, "╰" + "─" * (w - 2) + "╯", attr)
        label = fit(title, w - 8).rstrip()
        self.put(y, x + 2, " ", attr)
        start = x + 3
        if number:
            self.put(y, start, "¹²³⁴⁵⁶⁷"[number - 1], self.KEY | curses.A_BOLD)
            start += 1
        self.put(y, start, label, self.TITLE)
        self.put(y, start + len(label), " ", attr)

    def say(self, text, color=None):
        self.flash = (text, self.GREEN if color is None else color, time.time() + 6)

    def tag(self, y, right, text, attr):
        """Etykieta wyrównana do prawej krawędzi ramki."""
        self.put(y, right - len(text) - 4, " " + text + " ", attr)

    def meter(self, y, x, width, fraction, color):
        length = max(0, min(width, round(width * fraction)))
        self.ramp(y, x, length, color)
        self.put(y, x + length, "─" * (width - length), self.LINE)

    def ramp(self, y, x, length, color):
        shades = self.shades.get(color, (color,))
        start = 0
        for i, attr in enumerate(shades, 1):
            stop = i * length // len(shades)
            if stop > start:
                self.put(y, x + start, "━" * (stop - start), attr)
            start = stop

    def plot(self, y, x, height, width, series, palette=None):
        if height < 1:
            return
        values = list(series)[-width:]
        if palette:
            levels = [round(v[-1] * height * 8) if v else 0 for v in values]
        else:
            limit = max((v for v in values if v), default=1) * 1.1
            levels = [round(v / limit * height * 8) if v else 0 for v in values]
        levels = [0] * (width - len(levels)) + levels
        for row in range(height):
            base = (height - row - 1) * 8
            shades = self.shades.get(self.GREEN, (self.GREEN | curses.A_DIM, self.GREEN))
            color = shades[round((1 - row / max(height - 1, 1)) * (len(shades) - 1))]
            # Rysuj całe odcinki, bez osobnego wywołania curses dla każdej próbki.
            chars = " ▁▂▃▄▅▆▇█" if height < 3 else " ⣀⣀⣤⣤⣶⣶⣿⣿"
            line = "".join(chars[max(0, min(8, n - base))] for n in levels)
            for match in re.finditer(r"\S+", line):
                if not palette:
                    self.put(y + row, x + match.start(), match.group(), color)
                    continue
                start = match.start()
                for col in range(start, match.end()):
                    bands = values[col - width]
                    level = min(base + 4, levels[col] - 0.5) / (height * 8)
                    if len(bands) == len(palette):
                        index = sum(b < level for b in bands[:-1])
                        attr = palette[index]
                        if attr in self.shades:
                            shades = self.shades[attr]
                            lo = bands[index - 1] if index else 0
                            fraction = (level - lo) / max(bands[index] - lo, .001)
                            attr = shades[round(min(1, fraction) * (len(shades) - 1))]
                        elif (bands[index] - level) * height >= 1:
                            attr |= curses.A_DIM
                    else:
                        attr = self.LABEL
                    if start < col and color != attr:
                        self.put(y + row, x + start, line[start:col], color)
                        start = col
                    color = attr
                self.put(y + row, x + start, line[start:match.end()], color)
            for col in range(width - 1, -1, -10):
                if line[col] == " ":
                    self.put(y + row, x + col, "·", self.LINE)

    def usage_line(self, y, x, w, name, value, attr):
        self.put(y, x + 2, name, attr)
        text = "%.1f%%" % value if value is not None else "—"
        self.put(y, x + w - 2 - len(text), text, attr)
        if value is not None and w >= 32:
            self.meter(y, x + 16, w - 27, value / 100, attr)

    def draw_cpu(self, y, x, h, w, cpu):
        self.box(y, x, h, w, "cpu", number=3)
        left, right = x + 2, x + w - 2
        compact = w < 39
        if cpu.cores and not compact:
            self.tag(y, x + w, "%d rdzeni logicznych" % cpu.cores, self.LABEL)
        self.usage_line(y + 1, x, w, "Mac" if compact else "Cały Mac", cpu.total, self.TITLE)
        self.usage_line(y + 2, x, w, "LLM" if compact else "LM Studio LLM", cpu.engine, self.GREEN)
        if cpu.share is not None:
            self.put(y + 3, left, "Udział" if compact else "Udział w zajętym CPU", self.LABEL)
            value = "%.1f%%" % cpu.share
            self.put(y + 3, right - len(value), value, self.GREEN | curses.A_BOLD)
        else:
            note = "Pomiar CPU…" if cpu.pids or cpu.total is None else "Brak pomiaru dla silnika"
            self.put(y + 3, left, "Udział  —" if compact else note, self.LABEL)
        if cpu.pids and not compact:
            process = "PID %d" % cpu.pids[0] if len(cpu.pids) == 1 else "×%d" % len(cpu.pids)
            if w >= 48:
                process = "llama-server  " + process
            self.tag(y + h - 1, x + w, process, self.LABEL)
        if h >= 8:
            width = w - 4
            history = list(self.history.cpu)[-2 * width:]
            peak = max((value for pair in history for value in pair if value is not None), default=0)
            scale = next((limit for limit in (25, 50) if peak <= limit), 100)
            half = max(1, (h - 7) // 2)
            axis = y + h - 2 - half
            self.put(axis, left, "─" * width, self.LINE)
            legend = y + 4 if h >= 9 else axis
            latest = history[-1] if history else (None, None)
            values = tuple("%.1f%%" % n if n is not None else "—" for n in latest)
            label = "↑ Pozostałe %s   ↓ LLM %s " % values
            self.put(legend, left, label if len(label) <= width else "↑ inne  ↓ LLM ", self.LABEL)
            if cpu.engine is not None and cpu.cores and w >= 66 and h >= 9:
                cores = "Silnik  %.2f / %d rdzeni" % (cpu.engine * cpu.cores / 100, cpu.cores)
                self.put(y + 4, right - len(cores), cores, self.GREEN)
            shades = self.cpu_shades or (self.GREEN, self.YELLOW)
            for index, top in enumerate((axis - half, axis + 1)):
                series = [pair[index] / scale if pair[index] is not None else None for pair in history]
                self.dot_graph(top, left, half, width, series, shades, inverted=index == 1)
            self.graph_scale(y + h - 1, left, width, scale)

    def graph_scale(self, y, left, width, scale):
        seconds = min(2 * width, History.DEVICE_SECONDS)
        self.put(y, left, " %d s · 0–%d%% " % (seconds, scale), self.LABEL)

    def draw_gpu(self, y, x, h, w, gpu):
        self.box(y, x, h, w, "gpu", number=4)
        left, width = x + 2, w - 4
        self.usage_line(y + 1, x, w, "Mac" if w < 21 else "Cały Mac", gpu, self.GREEN)
        history = list(self.history.gpu)[-2 * width:]
        samples = [v for v in history if v is not None]
        if samples:
            mean, peak = sum(samples) / len(samples), max(samples)
            if w >= 39:
                self.put(y + 2, left, "Średnia %.1f%%" % mean, self.LABEL)
                label = "Szczyt %.1f%%" % peak
                self.put(y + 2, x + w - 2 - len(label), label, self.LABEL)
            else:
                self.put(y + 2, left, "Max %.1f%%" % peak, self.LABEL)
            series = [v / 100 if v is not None else None for v in history]
            self.dot_graph(y + 3, left, h - 4, width, series, self.cpu_shades or (self.GREEN, self.YELLOW))
        else:
            self.put(y + 2, left, "Brak odczytu", self.LABEL)
        self.graph_scale(y + h - 1, left, width, 100)

    def dot_graph(self, y, x, height, width, fractions, shades, *, inverted=False, normalize=False):
        # Dwie sekundy w jednej komórce Braille'a, po cztery punkty w pionie.
        levels = [max(1, round(n * height * 4)) if n else 0 for n in fractions]
        levels = [0] * (2 * width - len(levels)) + levels
        # Odbicie w pionie dotyczy również punktów w obrębie pojedynczego znaku.
        left = (0, 1, 3, 7, 71) if inverted else (0, 64, 68, 70, 71)
        right = (0, 8, 24, 56, 184) if inverted else (0, 128, 160, 176, 184)
        peak = max(levels, default=0)
        for row in range(height):
            base = row * 4
            if base >= peak:
                break
            dots = [min(4, max(0, n - base)) for n in levels]
            bars = [left[a] | right[b] for a, b in zip(dots[::2], dots[1::2])]
            line = "".join(chr(0x2800 + bits) if bits else " " for bits in bars)
            shade = min(1, (base + 4) / peak) if normalize else row / max(height - 1, 1)
            line_y = y + row if inverted else y + height - 1 - row
            self.put(line_y, x, line, shades[round(shade * (len(shades) - 1))])

    def ram_trends(self, y, h, w, groups, total, compressor):
        width = w - 4
        history = list(self.history.ram)[-2 * width:]
        for i, (name, amount, color) in enumerate(groups):
            line = y + 1 + (h - 3) * i // len(groups)
            end = y + 1 + (h - 3) * (i + 1) // len(groups)
            self.put(line, 1, "─" * (w - 2), self.LINE)
            self.put(line, 2, " " + name + " ", self.TITLE)
            prefix = "~" if len(groups) == 3 else ""
            value = " %.0f%%  %s%.1f GiB " % (100 * amount / total, prefix, amount / 2**30)
            self.put(line, w - 2 - len(value), value, color)
            if len(groups) == 3:
                samples = [v[i] - (v[i - 1] if i else 0) if v and len(v) == 3 else None for v in history]
            else:
                samples = [(1 - v[-1] if i else v[-1]) if v else None for v in history]
            shades = self.shades.get(color, (color | curses.A_DIM, color))
            self.dot_graph(line + 1, 2, end - line - 1, width, samples, shades, normalize=True)
        self.put(y + h - 2, 2, "W tym skompresowana", self.LABEL)
        value = "%.1f GiB" % (compressor / 2**30)
        self.put(y + h - 2, w - 2 - len(value), value, self.LABEL)
        self.put(y + h - 1, 2, " %d s " % min(2 * width, 240), self.LABEL)

    def draw_ram(self, y, h, w, loaded, estimates, forecast, parts, mem, compressor):
        self.box(y, 0, h, w, "ram", number=2)
        if not mem:
            self.put(y + h // 2, 2, "Brak odczytu RAM", self.LABEL)
            return
        used, total = mem
        gib = 2 ** 30
        ratio = used / total
        color = self.GREEN if ratio < .7 else self.YELLOW if ratio < .85 else self.RED
        self.put(y, 9, " %.0f%% " % (100 * ratio), color | curses.A_BOLD)
        self.tag(y, w, "%.1f / %.0f GiB" % (used / gib, total / gib), self.TITLE)
        self.tag(y + h - 1, w, "Pozostało %.1f GiB" % ((total - used) / gib), self.LABEL)
        width = w - 4
        palette = (self.SYSTEM, self.GREEN, self.CONTEXT)
        labels = ("System i inne", "Model" if len(loaded) == 1 else "Modele",
                  "Kontekst + buf." if self.poll.rss else "Kontekst >4k")
        if h >= 15 and parts:
            groups = list(zip(labels, parts, palette)) if loaded else [
                ("Zajęte", used, self.SYSTEM), ("Dostępne", total - used, self.GREEN)]
            self.ram_trends(y, h, w, groups, total, compressor)
            return
        left, right = 2, w - 2
        offset = 0
        end = 0
        for n, attr in zip(parts or (used,), palette if parts else (self.LABEL,)):
            end += n
            stop = min(width, round(width * end / total))
            self.ramp(y + 1, left + offset, stop - offset, attr)
            offset = stop
        self.put(y + 1, left + offset, "─" * (width - offset), self.LINE)
        if parts is not None:
            for i, (name, amount, attr) in enumerate(zip(labels, parts, palette)):
                line = y + 2 + i
                self.put(line, left, "■ " + name, attr | curses.A_BOLD)
                value = ("~" if loaded and amount else "") + "%.1f GiB" % (amount / gib)
                self.put(line, right - 7 - len(value), value, self.TITLE)
                self.put(line, right - 5, "%4.0f%%" % (100 * amount / total), attr)
                span = width - 37
                if span > 3:
                    self.meter(line, left + 18, span, amount / total, attr)
        elif self.poll.rss:
            self.put(y + 2, left, "RSS poza zakresem podziału RAM", self.YELLOW)
            weights = sum(m.get("sizeBytes") or 0 for m in loaded)
            if weights and weights <= self.poll.rss:
                for i, (name, amount, attr) in enumerate((
                        ("Model", weights, self.GREEN), ("Kontekst + buf.", self.poll.rss - weights, self.CONTEXT))):
                    self.put(y + 3 + i, left, "■ " + name, attr)
                    value = "~%.1f GiB" % (amount / gib)
                    self.put(y + 3 + i, right - len(value), value, self.TITLE)
            else:
                self.put(y + 3, left, "RSS jest mniejsze od plików", self.LABEL)
        elif forecast:
            self.put(y + 2, left, "Szacunek przekracza użycie RAM", self.YELLOW)
            for i, (name, amount, attr) in enumerate(zip(("Modele", "Kontekst >4k"), forecast, palette[1:])):
                self.put(y + 3 + i, left, "● " + name, attr)
                value = "~%.1f GiB" % (amount / gib)
                self.put(y + 3 + i, right - len(value), value, curses.A_BOLD)
        else:
            sizes = [estimates.get(estimate_key(m)) for m in loaded]
            label = "~" + gb(sum(sizes)) if all(sizes) else "—"
            self.put(y + 2, left, "● Zajęte łącznie", self.LABEL)
            self.put(y + 3, left, "Modele z kontekstem", self.LABEL)
            self.put(y + 3, right - len(label), label, curses.A_BOLD)
            pending = any(estimate_key(m) not in estimates for m in loaded if m.get("type") == "llm")
            note = "Szacuję pamięć…" if pending else "Brak pełnego podziału RAM"
            if all(sizes) and sum(sizes) > used:
                note = "Szacunek przekracza użycie RAM"
            self.put(y + 4, left, note, self.YELLOW)
        extra = h >= 10
        if extra:
            line = y + 5
            self.put(line, left, "W tym skompresowana", self.LABEL)
            value = "%.1f GiB" % (compressor / gib)
            self.put(line, right - 7 - len(value), value, self.LABEL)

        if h > 6:
            self.plot(y + 5 + extra, left, h - 6 - extra, width, self.history.ram, palette)
            self.put(y + h - 1, left, " %d s " % min(width, 240), self.LABEL)

    def draw_activity(self, line, left, width, ident):
        states = list(self.history.states.get(ident, ()))[-width:]
        seen = [state for state in states if state]
        busy = sum(state != "idle" for state in seen)
        heading = "Aktywność  ·  %d s" % len(states)
        self.put(line, left, heading, self.TITLE)
        if seen:
            share = "%.0f%% czasu" % (busy * 100 / len(seen))
            self.put(line, left + width - len(share), share, self.ACCENT)
        styles = {"idle": ("─", self.LINE), "generating": ("█", self.GREEN),
                  "processingPrompt": ("▒", self.YELLOW), None: (" ", 0)}
        for col, state in enumerate(states, width - len(states)):
            ch, attr = styles.get(state, ("▪", self.LABEL))
            self.put(line + 1, left + col, ch, attr)
        self.put(line + 2, left, "▒ czyta", self.YELLOW)
        self.put(line + 2, left + 10, "█ generuje", self.GREEN)
        self.put(line + 2, left + 23, "─ czeka", self.LABEL)

    def draw_metrics(self, line, left, right, model, recent):
        if len(recent) < 2:
            self.put(line, left, "Konfiguracja modelu", self.TITLE)
            settings = (("Architektura", model.get("architecture")),
                        ("Parametry", model.get("paramsString")),
                        ("Kwantyzacja", (model.get("quantization") or {}).get("name")),
                        ("Format", model.get("format")),
                        ("Maks. kontekst", num(model.get("maxContextLength"))),
                        ("Równoległość", num(model.get("parallel"))))
            for i, (name, value) in enumerate(settings, 1):
                self.put(line + i, left, name, self.LABEL)
                self.put(line + i, left + 16, fit(value or "—", right - left - 16, True))
            return
        self.put(line, left, "Ostatnie odpowiedzi  ·  %d" % len(recent), self.TITLE)
        for col, name in enumerate(("min", "średnia", "maks")):
            self.put(line + 1, right - 9 * (3 - col), name.rjust(9), self.LABEL)
        for i, (name, key, fmt) in enumerate((
                ("tok/s", "tokensPerSecond", "%.1f"), ("1. tok.", "timeToFirstTokenSec", "%.2fs"),
                ("Czas", "totalTimeSec", "%.1fs"), ("Wejście", "promptTokensCount", "%.0f"),
                ("Wyjście", "predictedTokensCount", "%.0f"))):
            values = [entry[key] for _, entry in recent if key in entry]
            self.put(line + 2 + i, left, name, self.LABEL)
            numbers = (min(values), sum(values) / len(values), max(values)) if values else (None,) * 3
            for col, value in enumerate(numbers):
                self.put(line + 2 + i, right - 9 * (3 - col), fit(fmt % value if value is not None else "—", 9, True),
                         self.GREEN if col == 1 else 0)

    def draw_generation(self, y, x, h, w, model, estimates):
        activity = self.poll.activity
        width = w - 4
        if not model:
            self.box(y, x, h, w, "podgląd", number=1)
            disk = self.poll.disk
            if self.sel["disk"] < len(disk):
                item = disk[self.sel["disk"]]
                self.put(y + 1, x + 2, fit(item["modelKey"], width), self.TITLE)
                self.put(y + 2, x + 2, "Pliki     " + gb(item.get("sizeBytes")), self.GREEN)
                self.put(y + 3, x + 2, "Kontekst  " + num(item.get("maxContextLength")), self.CONTEXT)
                if h >= 8:
                    features = [name for key, name in (("vision", "obraz"), ("trainedForToolUse", "narzędzia"))
                                if item.get(key)]
                    self.put(y + 4, x + 2, "Funkcje   " + (", ".join(features) or "—"), self.LABEL)
                    self.put(y + 5, x + 2, "Format    " + (item.get("format") or "—"), self.LABEL)
                self.tag(y + h - 1, x + w, "Enter  załaduj", self.LABEL)
            else:
                self.put(y + h // 2, x + 2, "Brak modeli", self.LABEL)
            return

        ident = model["identifier"]
        sample = activity.current(model)
        status = model.get("status", "")
        idle = status == "idle"
        stats = activity.last.get(ident, {}) if idle else {}
        title = "model" if idle else "generacja"
        if stats:
            title = "ostatnia odpowiedź" if w >= 54 else "ostatnia"
        self.box(y, x, h, w, title, number=1)
        bottom = y + h - 1
        split = x == 0
        recent = [(r.stamp, r.stats) for r in list(activity.responses) if r.ident == ident]
        if split:
            mid = min(w - 40, w * 3 // 5)
            for row in range(y + 1, bottom):
                self.put(row, mid, "│", self.LINE)
            line = y + 1
            if h >= 20:
                self.draw_metrics(line, mid + 3, w - 2, model, recent)
                line += 8
            self.draw_forecast(line, bottom, mid + 3, w - 2, model, estimates, stats)
            w = mid
            width = w - 4
        series = list(self.history.rates.get(ident, ()))[-width:]
        rate = sample[2] if sample else stats.get("tokensPerSecond")
        if rate is not None:
            self.tag(y, x + w, "%.1f tok/s" % rate, self.GREEN | curses.A_BOLD)
        state = "gotowy" if idle else STATUS_PL.get(status, status)
        left, right = x + 2, x + w - 2
        self.put(y + 1, left, fit(ident, width - len(state) - 2), self.TITLE)
        self.put(y + 1, right - len(state), state, self.GREEN)
        duration = stats.get("totalTimeSec")
        if model.get("_since") is not None:
            duration = time.monotonic() - model["_since"]
        tokens = sample[1] if sample else stats.get("predictedTokensCount")
        counts = num(tokens) + " tok."
        if "promptTokensCount" in stats:
            counts = num(stats["promptTokensCount"]) + " → " + counts
        elif tokens is None:
            counts = "Okno  %s tok." % num(model.get("contextLength"))
        progress = activity.progress.get(ident)
        if not idle and not sample and progress and time.monotonic() - progress[0] < 15:
            counts = "Czytanie wejścia  %.1f%%" % progress[1] if progress[1] < 100 else "Wejście przetworzone"
        elif not idle and not sample and status == "generating":
            counts = "Czekam na licznik tokenów"
        elapsed = "%.1f s" % duration if duration is not None else (model.get("engine") or "")
        self.put(y + 2, left, fit(counts, width - len(elapsed) - 1), self.ACCENT | curses.A_BOLD)
        self.put(y + 2, right - len(elapsed), elapsed, self.TITLE)
        if "timeToFirstTokenSec" in stats:
            info = "1. token  %.2f s" % stats["timeToFirstTokenSec"]
        elif sample:
            info = "Średnia z 3 s" if sample[3] else "Średnie tempo"
            if sample[3] and width >= 62:
                info += "   ·   Średnia zadania  %.1f tok/s" % sample[4]
        else:
            info = "Równolegle  " + num(model.get("parallel"))
        queue = "Kolejka " + num(model.get("queued"))
        self.put(y + 3, left, fit(info, width - len(queue) - 1), self.LABEL)
        self.put(y + 3, right - len(queue), queue, self.LABEL)

        totals = activity.totals.get(ident, (0, 0, 0))
        count = totals[0]
        end = bottom
        if split:
            self.draw_session(bottom - 3, left, right, totals)
            end = bottom - 4
            if h >= 17:
                self.draw_activity(end - 3, left, width, ident)
                end -= 4
        if any(series):
            top = y + 4
            if end - top >= 5:
                rates = [r for r in series if r]
                self.put(top + 1, left, "Tempo  ·  tok/s", self.TITLE)
                avg = "śr. %.1f" % (sum(rates) / len(rates))
                self.put(top + 1, right - len(avg), avg, self.LABEL)
                top += 2
            self.plot(top, left, end - top, width, series)
            self.put(bottom, left, " %d s " % min(width, 240), self.LABEL)
            self.tag(bottom, x + w, "maks. %.1f tok/s" % max(filter(None, series)), self.LABEL)
            return

        if split:
            first = stats.get("timeToFirstTokenSec")
            if duration and first is not None and 0 <= first <= duration:
                self.put(y + 5, left, "Do 1. tokenu" if width >= 40 else "Do 1.", self.CONTEXT)
                tail = "Po 1. tokenie  %.2f s" % (duration - first)
                self.put(y + 5, right - len(tail), tail, self.GREEN)
                cut = round(width * first / duration)
                self.ramp(y + 6, left, cut, self.CONTEXT)
                self.ramp(y + 6, left + cut, width - cut, self.GREEN)
            elif not idle:
                if progress and time.monotonic() - progress[0] < 15:
                    self.meter(y + 5, left, width, progress[1] / 100, self.CONTEXT)
                self.put(y + 6, left, fit("Tekst pojawi się po zakończeniu odpowiedzi.", width), self.LABEL)
            else:
                self.put(y + 5, left, "Pliki  " + gb(model.get("sizeBytes")), self.LABEL)
                self.put(y + 6, left, "Silnik  " + (model.get("engine") or "—"), self.LABEL)
            if end > y + 10:
                rows = [(stamp, data["tokensPerSecond"]) for stamp, data in recent if "tokensPerSecond" in data]
                if rows:
                    self.put(y + 8, left, "Tempo odpowiedzi  ·  tok/s", self.TITLE)
                    scale = max(1, max(value for _, value in rows))
                    for i, (stamp, value) in enumerate(rows[:end - y - 9]):
                        self.put(y + 9 + i, left, stamp, self.LABEL)
                        self.meter(y + 9 + i, left + 10, width - 20, value / scale, self.GREEN)
                        self.put(y + 9 + i, right - 9, "%9.1f" % value, self.GREEN)
                elif model.get("lastUsedTime"):
                    used = time.strftime("%H:%M:%S", time.localtime(model["lastUsedTime"] / 1000))
                    self.put(y + 8, left, "Ostatnie użycie  " + used, self.LABEL)
            if not count:
                self.tag(bottom, right + 2, "Czekam na zapytanie" if idle else "Czekam na pomiar tempa", self.LABEL)
            return

        if count and h < 13:
            self.tag(bottom, x + w, "Sesja  %s odp." % num(count), self.GREEN)
        if h < 9:
            label = "Pliki  " + gb(model.get("sizeBytes"))
            if not idle:
                label = "Oczekiwanie na pomiar tempa"
            self.put(y + 4, left, label, self.LABEL)
            return

        end = self.draw_forecast(y + 4, bottom, left, right, model, estimates, stats)
        if bottom - end >= 4:
            self.draw_session(bottom - 3, left, right, totals)
        if not count:
            self.tag(bottom, x + w, "Czekam na zapytanie" if idle else "Czekam na pomiar tempa",
                     self.LABEL)

    def draw_session(self, line, left, right, totals):
        count, prompts, produced = totals
        self.put(line, left, "Sesja", self.TITLE)
        label = "Odpowiedzi  %s" % num(count)
        self.put(line, right - len(label), label, self.LABEL)
        self.put(line + 1, left, fit("Wejście  %s   Wyjście  %s" % (num(prompts), num(produced)), right - left),
                 self.ACCENT)

    def draw_forecast(self, line, bottom, left, right, model, estimates, stats):
        width = right - left
        room = bottom - line
        key, context, parallel = estimate_key(model)
        if room >= 8 and context and "promptTokensCount" in stats:
            used = stats["promptTokensCount"] + stats.get("predictedTokensCount", 0)
            line += 1
            self.put(line, left, "Okno kontekstu", self.TITLE)
            share = "%.1f%%" % (100 * used / context)
            self.put(line, right - len(share), share, self.CONTEXT)
            self.meter(line + 1, left, width, used / context, self.CONTEXT)
            line += 2
        if room >= 6:
            line += 1
        self.put(line, left, "Prognoza pamięci", self.TITLE)
        sizes = []
        if context and context > BASE_CONTEXT:
            sizes.append(("4 096 tok.", estimates.get((key, BASE_CONTEXT, parallel)), self.GREEN))
        sizes.append((num(context) + " tok.", estimates.get(estimate_key(model)), self.CONTEXT))
        limit = self.poll.mem[1] if self.poll.mem else 0
        scale = max([limit, 1] + [n or 0 for _, n, _ in sizes])
        if limit:
            caption = "%.0f GiB RAM" % (limit / 2**30)
            self.put(line, right - len(caption), caption, self.LABEL)
        expanded = bottom - line >= 9
        for label, amount, color in sizes:
            line += 1
            self.put(line, left, fit(label, 14), self.LABEL)
            value = gb(amount)
            if expanded and amount and limit:
                value += "  %3.0f%%" % (100 * amount / limit)
            self.put(line, right - len(value), value, color | curses.A_BOLD)
            if expanded:
                line += 1
                self.meter(line, left, width, (amount or 0) / scale, color)
            else:
                self.meter(line, left + 15, width - 25, (amount or 0) / scale, color)
        if bottom - line >= 3:
            delta = context_cost(model, estimates)
            if delta:
                line += 1
                self.put(line, left, "Koszt dłuższego okna", self.LABEL)
                value = "+" + gb(delta)
                self.put(line, right - len(value), value, self.CONTEXT)
        return line

    def draw_table(self, panel, y, h, w, items, estimates, loaded_keys):
        loaded = panel == "loaded"
        focus = self.focus == panel
        selected = self.sel[panel]
        title = "załadowane" if loaded else "na dysku"
        self.box(y, 0, h, w, "%s %d" % (title, len(items)), focus, 5 if loaded else 6)
        if not items:
            self.put(y + h // 2, 2, "Brak załadowanych modeli" if loaded else "Brak modeli na dysku", self.LABEL)
            return
        rows = h - 3
        top = max(0, selected - rows + 1)
        sizes = [estimates.get(estimate_key(m)) if loaded else m.get("sizeBytes") for m in items]
        summary = []
        if rows < len(items):
            summary.append("%d/%d" % (selected + 1, len(items)))
        if all(sizes):
            summary.append(("~" if loaded else "") + gb(sum(sizes)))
        if summary:
            self.tag(y, w, "  ·  ".join(summary), self.LABEL)
        if loaded:
            cols = [("Stan", 10), ("Kontekst", 9), ("Pliki", 8), ("~Pamięć", 9), ("~Ponad 4k", 9)]
            if w >= 100:
                cols += [("Równ.", 5), ("TTL", 6)]
            if w >= 116:
                cols += [("Silnik", 10)]
        else:
            cols = [("Param.", 7), ("Kwant.", 8), ("Format", 11)]
            if w >= 95:
                cols.insert(0, ("Typ", 5))
            if w >= 108:
                cols.append(("Funkcje", 16))
            cols.append(("Rozmiar", 8))
        free = w - 6 - sum(size for _, size in cols)
        gap = max(1 if w < 90 else 2, (free - max(42, w // 3)) // len(cols))
        name_width = free - gap * len(cols)
        header = y + 1 + (rows > len(items))
        self.put(header, 4, "Model", self.LABEL)
        x = 4 + name_width
        for label, size in cols:
            x += gap
            self.put(header, x, fit(label, size, True), self.LABEL)
            x += size
        for i, m in enumerate(items[top:top + rows], top):
            line = header + 1 + i - top
            mark = i == selected and focus
            key = m.get("modelKey")
            name = m.get("identifier") if loaded else key
            if mark:
                self.put(line, 1, " " * (w - 2), self.SELECT)
            active = i == selected if loaded else key in loaded_keys
            self.put(line, 2, "●" if active else "›" if mark else " ", self.SELECT if mark else self.GREEN)
            self.put(line, 4, fit(name, name_width), (self.SELECT | curses.A_BOLD) if mark else 0)
            if loaded:
                status = m.get("status", "?")
                extra = context_cost(m, estimates)
                fields = {"Stan": STATUS_PL.get(status, status), "Kontekst": num(m.get("contextLength")),
                          "Pliki": gb(m.get("sizeBytes")), "~Pamięć": gb(sizes[i]),
                          "~Ponad 4k": gb(extra) if extra != 0 else "0 GB",
                          "Równ.": m.get("parallel") or "—", "TTL": ttl_text(m), "Silnik": m.get("engine") or "—"}
                colors = {"Stan": self.GREEN if status != "idle" else self.LABEL,
                          "~Pamięć": self.GREEN, "~Ponad 4k": self.CONTEXT}
            else:
                feats = [s for s, flag in (("obraz", "vision"), ("narzędzia", "trainedForToolUse")) if m.get(flag)]
                fields = {"Typ": "LLM" if m.get("type") == "llm" else "emb.",
                          "Param.": m.get("paramsString") or "—", "Kwant.": (m.get("quantization") or {}).get("name") or "—",
                          "Format": m.get("format") or "—", "Funkcje": " ".join(feats) or "—", "Rozmiar": gb(sizes[i])}
                colors = {"Rozmiar": self.ACCENT}
            x = 4 + name_width
            for label, size in cols:
                x += gap
                self.put(line, x, fit(fields[label], size, True), self.SELECT if mark else colors.get(label, 0))
                x += size
        if loaded and w < 116:
            m = items[selected]
            info = [m.get("engine")]
            if w < 100:
                if m.get("parallel"):
                    info.append("Równolegle %s" % m["parallel"])
                if m.get("ttlMs"):
                    info.append("TTL " + ttl_text(m))
            text = "  ·  ".join(filter(None, info))
            if text:
                self.tag(y + h - 1, w, fit(text, w - 8).rstrip(), self.LABEL)

    def draw_responses(self, y, h, w, responses, model=None):
        """Podgląd bieżącego modelu lub pełnoekranowa historia całej sesji."""
        ident = model["identifier"] if model else None
        if not self.reader and ident:
            responses = [r for r in responses if r.ident == ident]
        if self.reader and self.reading not in responses:
            self.reading = responses[0] if responses else None
            self.scroll = 0
        selected = self.reading if self.reader else next(iter(responses), None)
        title = "historia odpowiedzi" if self.reader else "odpowiedzi"
        self.box(y, 0, h, w, title, number=7)
        if self.reader:
            self.tag(y, w, "Esc  wróć", self.ACCENT)
        else:
            self.tag(y, w, "o  przeglądaj historię", self.ACCENT)
        if h < 6:
            if selected:
                rate = selected.stats.get("tokensPerSecond")
                summary = selected.stamp + ("   %.1f tok/s" % rate if rate is not None else "")
                self.put(y + 1, 2, summary, self.GREEN)
                self.put(y + 2, 2, selected.lines(w - 4)[0], self.LABEL)
            else:
                self.put(y + 1, 2, "Czekam na pierwszą odpowiedź", self.LABEL)
            return
        split = max(28, min(64, w // 3))
        for row in range(y + 1, y + h - 1):
            self.put(row, split, "│", self.LINE)
        if self.reader:
            self.put(y + 1, 2, "Odpowiedzi  ·  %d" % len(responses), self.TITLE)
            index = responses.index(selected) if selected else 0
            rows = max(1, (h - 3) // 3)
            start = max(0, index - rows + 1)
            for i, item in enumerate(responses[start:start + rows]):
                line = y + 2 + i * 3
                rate = item.stats.get("tokensPerSecond")
                label = item.stamp + ("   %.1f tok/s" % rate if rate is not None else "")
                mark = item is selected
                self.put(line, 2, fit(("› " if mark else "  ") + label, split - 3),
                         self.SELECT | curses.A_BOLD if mark else self.GREEN)
                self.put(line + 1, 4, fit(item.ident, split - 5), self.LABEL)
                self.put(line + 2, 4, item.snippet(split - 5))
        else:
            self.put(y + 1, 2, "Przebieg", self.TITLE)
            events = [(stamp, msg) for stamp, key, msg in list(self.poll.activity.events)
                      if not ident or key == ident]
            for i, (stamp, msg) in enumerate(events[:h - 3]):
                self.put(y + 2 + i, 2, stamp, self.LABEL)
                self.put(y + 2 + i, 12, fit(msg, split - 13), self.GREEN if not i else 0)

        left, width = split + 3, w - split - 5
        if not selected:
            self.put(y + 1, left, "Podgląd odpowiedzi", self.TITLE)
            self.put(y + 3, left, fit("Tekst pojawi się po zakończeniu generowania.", width), self.LABEL)
            return
        stats = selected.stats
        rate = stats.get("tokensPerSecond")
        speed = "%.1f tok/s" % rate if rate is not None else "— tok/s"
        heading = selected.stamp + "  " + selected.ident
        if model and model.get("status") != "idle":
            heading = "Poprzednia  ·  " + heading
        self.put(y + 1, left, fit(heading, width - len(speed) - 2), self.TITLE)
        self.put(y + 1, w - 2 - len(speed), speed, self.GREEN | curses.A_BOLD)
        info = "%s → %s tok." % (num(stats.get("promptTokensCount")), num(stats.get("predictedTokensCount")))
        if "timeToFirstTokenSec" in stats:
            info += "   1. token %.2f s" % stats["timeToFirstTokenSec"]
        if "totalTimeSec" in stats:
            info += "   Czas %.1f s" % stats["totalTimeSec"]
        self.put(y + 2, left, fit(info, width), self.LABEL)
        self.put(y + 3, left, "─" * width, self.LINE)
        lines = selected.lines(width) if selected.text else ["LM Studio zwróciło tylko statystyki."]
        self.page_rows = h - 5
        self.scroll = min(self.scroll, max(0, len(lines) - self.page_rows)) if self.reader else 0
        for i, line in enumerate(lines[self.scroll:self.scroll + self.page_rows]):
            self.put(y + 4 + i, left, line)
        if len(lines) > self.page_rows:
            text = "%d–%d / %d" % (self.scroll + 1, self.scroll + self.page_rows, len(lines))
            self.tag(y + h - 1, w, text, self.LABEL)

    def key_reader(self, c):
        responses = list(self.poll.activity.responses)
        if c in (27, ord("o"), ord("q")):
            self.reader, self.reading, self.scroll = False, None, 0
        elif responses:
            index = responses.index(self.reading) if self.reading in responses else 0
            if c in (curses.KEY_UP, curses.KEY_DOWN, ord("k"), ord("j")):
                step = -1 if c in (curses.KEY_UP, ord("k")) else 1
                self.reading = responses[max(0, min(len(responses) - 1, index + step))]
                self.scroll = 0
            elif c in (curses.KEY_NPAGE, curses.KEY_RIGHT, ord(" ")):
                self.scroll += self.page_rows
            elif c in (curses.KEY_PPAGE, curses.KEY_LEFT):
                self.scroll = max(0, self.scroll - self.page_rows)
            elif c in (curses.KEY_HOME, curses.KEY_END):
                self.scroll = 0 if c == curses.KEY_HOME else 65536

    def draw(self):
        scr = self.scr
        scr.erase()
        h, w = scr.getmaxyx()
        if h < 16 or w < 78:
            self.put(0, 0, "Powiększ okno (min. 78×16)")
            scr.refresh()
            return
        p = self.poll
        loaded, disk = p.loaded, p.disk
        responses = list(p.activity.responses)
        estimates = p.estimates.values.copy()
        forecast = model_memory(loaded, estimates)
        snapshot = p.mem
        mem = snapshot[:2] if snapshot else None
        compressor = snapshot[2] if snapshot else 0
        parts = memory_parts(mem[0], forecast, p.rss, loaded) if mem else None
        cpu, gpu = p.cpu, p.gpu
        self.history.sample(mem, loaded, p.activity, parts, cpu, gpu)
        if self.reader:
            self.draw_responses(0, h - 1, w, responses)
            self.put(h - 1, 2, "↑↓ odpowiedź   PgUp/PgDn tekst   Home/End początek/koniec   Esc wróć", self.ACCENT)
            scr.refresh()
            return
        for panel, items in (("loaded", loaded), ("disk", disk)):
            self.sel[panel] = max(0, min(self.sel[panel], len(items) - 1))
        if self.focus == "disk":
            self.sel["loaded"] = next((i for i, m in enumerate(loaded) if m.get("status") != "idle"),
                                      self.sel["loaded"])
        model = loaded[self.sel["loaded"]] if loaded else None

        self.put(0, 2, "▂▄▆█", self.GREEN)
        self.put(0, 7, "lmtop", self.TITLE)
        if p.error:
            self.put(0, 15, "● " + p.error, self.RED)
        elif p.server and p.server.get("running"):
            self.put(0, 15, "● API :%s" % p.server.get("port"), self.GREEN)
        else:
            self.put(0, 15, "○ API wyłączone", self.YELLOW)
        self.put(0, w - 10, time.strftime("%H:%M:%S"), self.TITLE)

        # Krótkie listy oddają miejsce wykresom. Długie przewijają się w połowie ekranu.
        budget = h // 2
        disk_height = max(4, len(disk) + 3)
        lh = min(len(loaded) + 3, max(budget // 2, budget - disk_height))
        dh = min(disk_height, budget - lh)
        space = h - lh - dh - 2
        # Dodatkowe wiersze przeznaczamy na czytanie odpowiedzi, niezależnie
        # od liczby wpisów w historii. Wykresy systemowe mają do 15 wierszy.
        if space >= 26:
            rh = min(space - 19, max(space // 3, space - 37))
        elif space >= 19:
            # Pierwsza odpowiedź nie powinna usuwać wykresów CPU i GPU.
            rh = space - 19 if responses and space >= 23 else 0
        else:
            rh = min(6, space - 11) if responses and space >= 15 else 0
        charts = space - rh
        if charts >= 19 or (cpu.total is None and gpu is None):
            if p.rss:
                self.put(0, w - 39, "llama.cpp  %.1f GiB RSS" % (p.rss / 2**30), self.GREEN)
            elif loaded and parts:
                self.put(0, w - 39, "Podział RAM wg szacunku", self.YELLOW)
        if charts >= 19:
            # CPU i GPU mają tyle samo kolumn, czyli identyczną oś czasu.
            resources = min(15, round(charts * 2 / 5))
            generation = charts - resources
            device_width = min(w // 3, (w - 39) // 2)
            ram_width = w - 2 * device_width
            self.draw_generation(1, 0, generation, w, model, estimates)
            if rh:
                self.draw_responses(1 + generation, rh, w, responses, model)
            row = 1 + generation + rh
            self.draw_ram(row, resources, ram_width, loaded, estimates, forecast, parts, mem, compressor)
            self.draw_cpu(row, ram_width, resources, device_width, cpu)
            self.draw_gpu(row, w - device_width, resources, device_width, gpu)
        else:
            split = w // 2
            self.draw_ram(1, charts, split, loaded, estimates, forecast, parts, mem, compressor)
            self.draw_generation(1, split, charts, w - split, model, estimates)
            if cpu.total is not None or gpu is not None:
                engine = "%.1f%%" % cpu.engine if cpu.engine is not None else "—"
                total = "%.1f%%" % cpu.total if cpu.total is not None else "—"
                device = "  GPU %.0f%%" % gpu if gpu is not None else ""
                label = "CPU  LLM %s  Mac %s" % (engine, total)
                if w >= 104 and cpu.share is not None:
                    label += "  Udział %.1f%%" % cpu.share
                if p.error:
                    label = "CPU %s" % total
                elif len(label + device) > w - 43:
                    label = "CPU %s  LLM %s" % (total, engine)
                label += device
                self.put(0, w - 12 - len(label), label, self.ACCENT)
            if rh:
                self.draw_responses(1 + charts, rh, w, responses, model)
        y = 1 + charts + rh
        self.draw_table("loaded", y, lh, w, loaded, estimates, set())
        self.draw_table("disk", y + lh, dh, w, disk, estimates, {m.get("modelKey") for m in loaded})
        self.draw_footer(h - 1, w)

        if self.form:
            self.draw_form(h, w)
        if self.help_open:
            self.draw_help(h, w)
        if self.confirm:
            text = self.confirm[0] + "  [t/N]"
            bw = min(w, len(text) + 6)
            y, x = h // 2 - 1, (w - bw) // 2
            for i in range(3):
                self.put(y + i, x, " " * bw)
            self.box(y, x, 3, bw, "Potwierdź", True)
            self.put(y + 1, x + 3, fit(text, bw - 6), self.YELLOW | curses.A_BOLD)
        scr.refresh()

    def draw_footer(self, y, w):
        if self.job and self.job.running:
            pct = self.job.percent
            label = "⟳ %s… " % self.job.label
            self.put(y, 2, fit(label, w - 36), self.YELLOW | curses.A_BOLD)
            if pct is not None:
                self.put(y, w - 32, "%s %3d%%" % (bar(pct / 100, 25), pct), self.YELLOW)
        elif time.time() < self.flash[2]:
            self.put(y, 2, fit(self.flash[0], w - 4), self.flash[1] | curses.A_BOLD)
        keys = [("↑↓", "wybór"), ("Tab", "panel"), ("Enter", "ustaw"), ("o", "odpowiedzi")]
        if w >= 87:
            keys.append(("u", "zwolnij"))
        if w >= 98:
            keys.append(("s", "serwer"))
        if w >= 120:
            keys.append(("r", "odśwież"))
        keys.append(("t", "motyw [%s]" % self.theme_name if w >= 115 else "motyw"))
        keys.extend([("?", "pomoc"), ("q", "wyjdź")])
        y -= 1
        length = sum(len(k) + len(v) + 3 for k, v in keys)
        gap = max(0, min(9, (w - 4 - length) // (len(keys) - 1)))
        x = (w - length - gap * (len(keys) - 1)) // 2
        for key, label in keys:
            self.put(y, x, " " + key, self.KEY | curses.A_BOLD)
            self.put(y, x + len(key) + 1, " " + label + " ", self.LABEL)
            x += len(key) + len(label) + gap + 3

    def draw_help(self, h, w):
        rows = [("↑ ↓  /  j k", "Wybierz model"), ("Tab", "Przełącz listę i przypnij podgląd"),
                ("Enter", "Ustaw parametry i załaduj lub przeładuj model"),
                ("n", "Załaduj dodatkową instancję z dysku"),
                ("u  /  U", "Zwolnij wybrany model / wszystkie modele"),
                ("s", "Uruchom lub zatrzymaj serwer API"), ("r", "Odśwież dane"),
                ("t", "Przełącz motyw  ·  btop / terminal"),
                ("o", "Przeglądaj odpowiedzi i przewijaj tekst"),
                ("?  /  q", "Pokaż pomoc / zakończ lmtop")]
        bh, bw = 16, 70
        y, x = (h - bh) // 2, (w - bw) // 2
        for i in range(bh):
            self.put(y + i, x, " " * bw)
        self.box(y, x, bh, bw, "lmtop  ·  skróty", True)
        self.tag(y, x + bw, "Esc  zamknij", self.ACCENT)
        for i, (key, action) in enumerate(rows):
            self.put(y + 1 + i, x + 3, key, self.KEY | curses.A_BOLD)
            self.put(y + 1 + i, x + 18, action)
        self.put(y + 11, x + 3, "GPU całego Maca  ·  CPU  ·  RAM", self.TITLE)
        self.put(y + 12, x + 3, "100% CPU to wszystkie rdzenie. Udział = silnik / cały Mac.", self.LABEL)
        self.put(y + 13, x + 3, "~ oznacza szacunek. Kontekst z buforami to RSS minus pliki.", self.LABEL)
        self.put(y + 14, x + 3, "Bez RSS używamy prognozy dla 4 096 i bieżącego limitu.", self.LABEL)

    def draw_form(self, h, w):
        f = self.form
        m = f["model"]
        bw, bh = min(88, w - 4), min(18, h)
        y, x = max(0, (h - bh) // 2), (w - bw) // 2
        for i in range(bh):
            self.put(y + i, x, " " * bw)
        current = f["replace"]
        action = "Przeładuj" if current else "Załaduj"
        self.box(y, x, bh, bw, "%s  ·  %s" % (action, m["modelKey"]), True)
        meta = "%s  ·  %s  ·  maks. %s tok." % (gb(m.get("sizeBytes")), m.get("format") or "?",
                                               num(m.get("maxContextLength")))
        if current:
            meta += "  ·  teraz %s tok." % num(current.get("contextLength"))
        self.put(y + 1, x + 3, fit(meta, bw - 6), self.LABEL)
        context = f["values"]["context"]
        if context.isdigit():
            target = int(context)
            base = f["initial_context"]
            summary = "Wybrano %s tok." % num(target)
            if base and base != target:
                summary = "%s → %s tok.   (%.1f%%)" % (num(base), num(target), target / base * 100)
            self.put(y + 2, x + 3, fit(summary, bw - 6), self.GREEN | curses.A_BOLD)
        key, _, hint = FIELDS[f["idx"]]
        if key == "context":
            hint = "/ połowa   * podwój   ←→ rozmiar   Ctrl+U wyczyść"
        elif key != "identifier":
            hint = "←→ wybierz  ·  %s  ·  Ctrl+U wyczyść" % hint
        else:
            hint = "Bez spacji  ·  Ctrl+U wyczyść"
        self.put(y + 8, x + 3, fit(hint, bw - 6), self.ACCENT)
        for i, (key, label, hint) in enumerate(FIELDS):
            active = i == f["idx"]
            val = f["values"][key]
            self.put(y + 3 + i, x + 3, fit(label, 20), curses.A_BOLD if active else 0)
            fw = bw - 27
            if val or active:
                self.put(y + 3 + i, x + 23, fit(val + ("▏" if active else ""), fw),
                         self.SELECT if active else 0)
            else:
                self.put(y + 3 + i, x + 23, fit(hint, fw), self.LABEL)
        args, err = self.form_args()
        if err:
            self.put(y + 9, x + 3, fit(err, bw - 6), self.RED | curses.A_BOLD)
            last = 9
        else:
            command = textwrap.wrap("$ lms " + " ".join(args), bw - 6, break_on_hyphens=False)
            for i, line in enumerate(command[:3]):
                self.put(y + 9 + i, x + 3, line, self.LABEL)
            last = 8 + min(3, len(command))
        for i, line in enumerate(f["estimate"][:bh - last - 3]):
            self.put(y + last + 1 + i, x + 3, fit(line, bw - 6), self.ACCENT)
        self.put(y + bh - 2, x + 3, fit("Enter %s   Ctrl+E szacunek   ↑↓ pole   Esc anuluj" % action.lower(), bw - 6),
                 self.LABEL)

    # --- akcje ---

    def start(self, label, args, done, replace=None, on_success=None):
        if self.job and self.job.running:
            self.say("Poczekaj, trwa: " + self.job.label, self.YELLOW)
            return False
        self.job = Job(label, args, done, self.poll.refresh, replace, on_success)
        self.job.start()
        return True

    def form_args(self, estimate=False):
        f = self.form
        v = {k: s.strip() for k, s in f["values"].items()}
        args = ["load", f["model"]["modelKey"]]
        if v["context"]:
            mx = f["model"].get("maxContextLength")
            if not v["context"].isdigit() or int(v["context"]) < 1:
                return None, "Kontekst: podaj liczbę tokenów"
            if mx and int(v["context"]) > mx:
                return None, "Kontekst: maksimum dla tego modelu to %s" % num(mx)
            args += ["-c", v["context"]]
        gpu = v["gpu"].lower()
        if gpu and gpu != "auto":
            try:
                ok = gpu in ("max", "off") or 0 <= float(gpu) <= 1
            except ValueError:
                ok = False
            if not ok:
                return None, "GPU: auto, max, off albo liczba od 0 do 1"
            args += ["--gpu", gpu]
        for key, flag, name in (("parallel", "--parallel", "Równoległość"), ("ttl", "--ttl", "TTL")):
            if estimate and key == "ttl":
                continue
            if v[key]:
                if not v[key].isdigit() or int(v[key]) < 1:
                    return None, "%s: podaj liczbę większą od zera" % name
                args += [flag, v[key]]
        if estimate:
            return args + ["--estimate-only"], None
        if v["identifier"]:
            if re.search(r"\s", v["identifier"]):
                return None, "Identyfikator: bez spacji"
            args += ["--identifier", v["identifier"]]
        return args + ["-y"], None

    def open_form(self, current=None, new_instance=False):
        disk = self.poll.disk
        if current:
            key = current["modelKey"]
            m = next((item for item in disk if item["modelKey"] == key), current)
        else:
            if self.sel["disk"] >= len(disk):
                return
            m = disk[self.sel["disk"]]
            key = m["modelKey"]
        saved = self.saved.get(key, {})
        values = {k: str(saved.get(k, "")) for k, _, _ in FIELDS}
        if not saved:
            values["context"] = str(min(m.get("maxContextLength") or 32768, 32768))
        if current:
            values.update(context=str(current.get("contextLength") or ""),
                          parallel=str(current.get("parallel") or ""),
                          ttl=str(max(1, current["ttlMs"] // 1000)) if current.get("ttlMs") else "",
                          identifier=current["identifier"])
        elif new_instance:
            values["identifier"] = ""
        initial = int(values["context"]) if values["context"].isdigit() else None
        self.form = {"model": m, "idx": 0, "estimate": [], "replace": current, "values": values,
                     "initial_context": initial}

    def edit_selected(self):
        loaded = self.poll.loaded
        if self.focus == "loaded":
            if self.sel["loaded"] < len(loaded):
                self.open_form(loaded[self.sel["loaded"]])
            return
        disk = self.poll.disk
        if self.sel["disk"] >= len(disk):
            return
        key = disk[self.sel["disk"]]["modelKey"]
        matches = [m for m in loaded if m["modelKey"] == key]
        if len(matches) > 1:
            self.focus = "loaded"
            self.sel["loaded"] = loaded.index(matches[0])
            self.say("Wybierz instancję i naciśnij Enter", self.ACCENT)
        else:
            self.open_form(matches[0] if matches else None)

    def estimate(self):
        f = self.form
        args, err = self.form_args(estimate=True)
        if err:
            return
        pending = ["Szacuję…"]
        f["estimate"] = pending

        def work():
            rc, out = lms(*args, timeout=60)
            if f["estimate"] is not pending:
                return
            lines = [line.strip() for line in out.splitlines()
                     if line.strip() and not line.startswith(("Model:", "Context Length:"))]
            f["estimate"] = lines[-3:] if rc else lines
        threading.Thread(target=work, daemon=True).start()

    def submit_form(self):
        f = self.form
        args, err = self.form_args()
        if err:
            return
        key = f["model"]["modelKey"]
        current = f["replace"]
        values = {k: v.strip() for k, v in f["values"].items() if v.strip()}

        def launch():
            action, done = ("Przeładowanie ", "Przeładowano ") if current else ("Ładowanie ", "Załadowano ")
            if self.start(action + key, args, done + key, current, lambda: self.save_params(key, values)):
                self.form = None

        if current:
            ident = fit(current["identifier"], 36).rstrip()
            self.confirm = ("Zwolnić i przeładować %s?" % ident, launch)
        else:
            launch()

    def save_params(self, key, values):
        self.saved[key] = values
        try:
            os.makedirs(os.path.dirname(PARAMS_FILE), exist_ok=True)
            with open(PARAMS_FILE, "w") as fh:
                json.dump(self.saved, fh, indent=2)
        except OSError:
            pass

    def unload(self):
        if self.focus == "loaded":
            if not self.poll.loaded:
                return
            ids = [self.poll.loaded[self.sel["loaded"]].get("identifier")]
        else:
            if not self.poll.disk:
                return
            key = self.poll.disk[self.sel["disk"]].get("modelKey")
            ids = [l.get("identifier") for l in self.poll.loaded if l.get("modelKey") == key]
            if not ids:
                self.say("%s nie jest załadowany" % key, self.YELLOW)
                return
        if len(ids) > 1:  # kilka instancji tego samego modelu — zwalniaj po kolei w jednym zadaniu
            self.confirm = ("Zwolnić %d instancje?" % len(ids), lambda: self.unload_many(ids))
        else:
            self.start("Zwalnianie " + ids[0], ["unload", ids[0]], "Zwolniono " + ids[0])

    def unload_many(self, ids):
        def work():
            for ident in ids:
                lms("unload", ident)
            self.say("Zwolniono %d instancje" % len(ids))
            self.poll.refresh()
        threading.Thread(target=work, daemon=True).start()

    def toggle_server(self):
        if self.poll.server and self.poll.server.get("running"):
            self.confirm = ("Zatrzymać serwer? Klienci API stracą połączenie.",
                            lambda: self.start("Zatrzymywanie serwera", ["server", "stop"], "Serwer zatrzymany"))
        else:
            self.start("Uruchamianie serwera", ["server", "start"], "Serwer uruchomiony")

    # --- klawisze ---

    def key_form(self, c):
        f = self.form
        key = FIELDS[f["idx"]][0]
        old = f["values"][key]
        if c == 27:
            self.form = None
        elif c in (curses.KEY_UP, curses.KEY_BTAB):
            f["idx"] = (f["idx"] - 1) % len(FIELDS)
        elif c in (curses.KEY_DOWN, 9):
            f["idx"] = (f["idx"] + 1) % len(FIELDS)
        elif c in (10, 13, curses.KEY_ENTER):
            self.submit_form()
        elif c == 5:  # Ctrl+E
            self.estimate()
        elif c == 21:  # Ctrl+U
            f["values"][key] = ""
        elif key == "context" and c in (ord("/"), ord("*")):
            maximum = f["model"].get("maxContextLength")
            value = int(old) if old.isdigit() else maximum
            if value:
                value = max(1, value // 2) if c == ord("/") else value * 2
                f["values"][key] = str(min(value, maximum) if maximum else value)
        elif key == "context" and c in (curses.KEY_LEFT, curses.KEY_RIGHT):
            maximum = f["model"].get("maxContextLength") or 1048576
            options = sorted({min(maximum, 4096 * 2**i) for i in range(9)} | {maximum})
            current = int(old) if old.isdigit() else 0
            if c == curses.KEY_LEFT:
                value = max((n for n in options if n < current), default=options[0])
            else:
                value = min((n for n in options if n > current), default=maximum)
            f["values"][key] = str(value)
        elif c in (curses.KEY_LEFT, curses.KEY_RIGHT) and key in ("gpu", "parallel", "ttl"):
            choices = {"gpu": ("auto", "off", "0.25", "0.5", "0.75", "max"),
                       "parallel": ("", "1", "2", "4", "8", "16"),
                       "ttl": ("", "60", "300", "600", "1800", "3600")}[key]
            i = choices.index(old) if old in choices else 0
            step = 1 if c == curses.KEY_RIGHT else -1
            f["values"][key] = choices[(i + step) % len(choices)]
        elif c in (curses.KEY_BACKSPACE, 127, 8):
            f["values"][key] = f["values"][key][:-1]
        elif 32 <= c < 127 and len(f["values"][key]) < 60:
            f["values"][key] += chr(c)
        if old != f["values"][key]:
            f["estimate"] = []

    def key_main(self, c):
        if self.reader:
            self.key_reader(c)
            return True
        if self.help_open:
            self.help_open = False
            return True
        if c in (ord("q"), ord("Q")):
            return False
        if c == ord("?"):
            self.help_open = True
        elif c == ord("o"):
            self.reader = True
            loaded = self.poll.loaded
            if loaded:
                ident = loaded[min(self.sel["loaded"], len(loaded) - 1)]["identifier"]
                self.reading = next((r for r in list(self.poll.activity.responses) if r.ident == ident), None)
        elif c in (9, curses.KEY_LEFT, curses.KEY_RIGHT, curses.KEY_BTAB):
            self.focus = "loaded" if self.focus == "disk" else "disk"
        elif c in (curses.KEY_UP, ord("k")):
            self.sel[self.focus] -= 1
        elif c in (curses.KEY_DOWN, ord("j")):
            self.sel[self.focus] += 1
        elif c in (10, 13, curses.KEY_ENTER, ord("l")):
            self.edit_selected()
        elif c == ord("n") and self.focus == "disk":
            self.open_form(new_instance=True)
        elif c == ord("u"):
            self.unload()
        elif c == ord("U"):
            if self.poll.loaded:
                self.confirm = ("Zwolnić wszystkie modele (%d)?" % len(self.poll.loaded),
                                lambda: self.start("Zwalnianie wszystkich", ["unload", "--all"],
                                                   "Zwolniono wszystkie modele"))
        elif c == ord("s"):
            self.toggle_server()
        elif c == ord("t"):
            self.theme("terminal" if self.theme_name == "btop" else "btop")
            self.say("Motyw  " + self.theme_name)
        elif c == ord("r"):
            self.poll.refresh()
            self.say("Odświeżono", self.ACCENT)
        return True

    def loop(self):
        try:
            self.run()
        finally:
            self.poll.activity.close()

    def run(self):
        seen = None
        while True:
            if self.job and not self.job.running and self.job is not seen:
                seen = self.job
                self.say(self.job.msg, self.GREEN if self.job.ok else self.RED)
            self.draw()
            c = self.scr.getch()
            if c == -1 or c == curses.KEY_RESIZE:
                continue
            if self.confirm:
                action, self.confirm = self.confirm[1], None
                if c in (ord("t"), ord("T"), ord("y"), ord("Y")):
                    action()
            elif self.form:
                self.key_form(c)
            elif not self.key_main(c):
                return


def main():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        sys.exit("Uruchom lmtop w interaktywnym terminalu.")
    if not os.path.exists(LMS):
        sys.exit("Nie znaleziono `lms` (szukano w PATH i w ~/.lmstudio/bin/lms).")
    locale.setlocale(locale.LC_ALL, "")
    os.environ.setdefault("ESCDELAY", "25")
    # Systemowe ncurses na macOS skraca znaki Braille'a do jednego bajtu
    # przy użyciu sekwencji REP z terminfo Ghostty w trybie 256 kolorów.
    if sys.platform == "darwin" and os.environ.get("TERM") == "xterm-ghostty":
        os.environ["TERM"] = "xterm-256color"
    try:
        curses.wrapper(lambda scr: App(scr).loop())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
