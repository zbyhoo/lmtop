import io
import json
import plistlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cpu_usage
import lmtop


def model(ident="test", status="generating"):
    return dict(type="llm", identifier=ident, modelKey="test", status=status,
                sizeBytes=17_350_568_032, contextLength=1048576, parallel=2, queued=0)


class EstimatesTest(unittest.TestCase):
    @patch("lmtop.total_ram", return_value=64 * 2**30)
    @patch("lmtop.subprocess.check_output")
    def test_macos_memory_from_real_snapshot(self, vm, total):
        vm.return_value = (b"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
                           b"Pages active: 1466584.\nPages inactive: 1463285.\n"
                           b"Pages wired down: 220753.\nPages purgeable: 20468.\n"
                           b"File-backed pages: 1228747.\nAnonymous pages: 1702396.\n"
                           b"Pages stored in compressor: 1201928.\nPages occupied by compressor: 970212.\n")
        app = preview()
        app.poll.mem = lmtop.memory()
        self.assertEqual(app.poll.mem, (2872893 * 16384, 64 * 2**30, 970212 * 16384))
        app.scr = Screen(36, 100)
        app.draw()
        self.assertIn("43.8 / 64 GiB", "\n".join(app.scr.lines))
        self.assertIn("14.8 GiB", "\n".join(app.scr.lines))
        self.assertNotIn("btop", "\n".join(app.scr.lines))
        app.key_main(ord("m"))
        app.draw()
        self.assertIn("43.8 / 64 GiB", "\n".join(app.scr.lines))

    def test_macos_memory_without_anonymous_counter(self):
        out = ("Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
               "Pages active: 100.\nPages inactive: 25.\nPages speculative: 5.\n"
               "File-backed pages: 30.\nPages purgeable: 10.\n"
               "Pages wired down: 15.\nPages occupied by compressor: 20.\n")
        self.assertEqual(lmtop.parse_vm_stat(out, 2**30), (125 * 4096, 2**30, 20 * 4096))

    @patch("lmtop.subprocess.check_output")
    def test_engine_rss_and_partition(self, ps):
        ps.return_value = (b"  9 0:15.10 456 /usr/bin/llama-server\n"
                           b"  42 1:28.01 26214400 /Users/test/.lmstudio/extensions/backends/llama.cpp/llama-server\n")
        loaded = [dict(model(), engine="llama.cpp")]
        processes = cpu_usage.engine_processes(loaded)
        self.assertEqual(processes, {42: (88.01, 25 * 2**30)})
        rss = lmtop.engine_rss(loaded, processes)
        self.assertEqual(rss, 25 * 2**30)
        used = 46 * 2**30
        parts = lmtop.memory_parts(used, (18 * 10**9, 45 * 10**9), rss, loaded)
        self.assertEqual(sum(parts), used)
        self.assertEqual(parts, (21 * 2**30, loaded[0]["sizeBytes"], rss - loaded[0]["sizeBytes"]))
        self.assertIsNone(lmtop.engine_rss(loaded * 2, processes))
        self.assertIsNone(lmtop.engine_rss([model()], {}))
        self.assertIsNone(lmtop.memory_parts(used, None, 1, loaded))

    def test_no_negative_system_memory_or_partial_forecast(self):
        loaded = [model()]
        estimates = {("test", 1048576, 2): 63_100_000_000}
        self.assertIsNone(lmtop.model_memory(loaded, estimates))
        estimates[("test", 4096, 2)] = 18_400_000_000
        forecast = lmtop.model_memory(loaded, estimates)
        self.assertEqual(forecast, (18_400_000_000, 44_700_000_000))
        self.assertIsNone(lmtop.memory_parts(46 * 2**30, forecast, None, loaded))
        self.assertEqual(lmtop.memory_parts(64_000_000_000, forecast, None, loaded)[0], 900_000_000)

    @patch("lmtop.lms")
    def test_only_total_with_correct_units(self, cli):
        cli.return_value = (0, "Estimated GPU Memory: 18 GiB\nEstimated Total Memory: 32.50 GiB\n")
        self.assertEqual(lmtop.estimate_bytes("test", 1048576, 2), 32.5 * 2**30)
        cli.assert_called_once_with("load", "test", "--estimate-only", "-c", "1048576",
                                    "--parallel", "2", timeout=30)
        cli.return_value = (0, "Estimated Total Memory: 20.25 GB")
        self.assertEqual(lmtop.estimate_bytes("test", 4096, None), 20_250_000_000)
        cli.return_value = (0, "Estimated GPU Memory: 18 GiB")
        self.assertIsNone(lmtop.estimate_bytes("test", 4096, None))
        cli.return_value = (1, "Estimated Total Memory: 20.25 GB")
        self.assertIsNone(lmtop.estimate_bytes("test", 4096, None))

    def test_baseline_and_shared_estimate(self):
        estimates = lmtop.Estimates()
        estimates.update([model(), model("second"), dict(model(), type="embedding")])
        self.assertEqual(estimates.keys, {("test", 1048576, 2), ("test", 4096, 2)})
        estimates.update([dict(model(), contextLength=2048)])
        self.assertEqual(estimates.keys, {("test", 2048, 2)})


class GpuTest(unittest.TestCase):
    @patch("lmtop.subprocess.check_output")
    def test_device_utilization_including_zero(self, ioreg):
        for value in (0, 98.5, 100):
            ioreg.return_value = plistlib.dumps([{"PerformanceStatistics": {"Device Utilization %": value}}])
            self.assertEqual(lmtop.gpu_usage(), value)

    @patch("lmtop.subprocess.check_output")
    def test_unavailable_or_ambiguous_gpu(self, ioreg):
        device = {"PerformanceStatistics": {"Device Utilization %": 50}}
        for data in ([], [{}], [device, device], [{"PerformanceStatistics": {"Device Utilization %": 101}}]):
            ioreg.return_value = plistlib.dumps(data)
            self.assertIsNone(lmtop.gpu_usage())
        ioreg.return_value = b"invalid"
        self.assertIsNone(lmtop.gpu_usage())
        ioreg.side_effect = OSError
        self.assertIsNone(lmtop.gpu_usage())


class CpuTest(unittest.TestCase):
    @patch("cpu_usage.cpu_ticks", side_effect=[(10, 0, 100, 0), (40, 10, 160, 0)])
    @patch("cpu_usage.time.monotonic", side_effect=[10, 12])
    def test_same_scale_and_share_of_busy_time(self, clock, ticks):
        cpu = cpu_usage.CpuSampler()
        cpu.cores = 10
        initial = cpu.sample({7: (12, 4096)})
        self.assertIsNone(initial.total)
        self.assertIsNone(initial.engine)
        usage = cpu.sample({7: (14, 4096)})
        self.assertEqual(usage.total, 40)
        self.assertEqual(usage.engine, 10)
        self.assertEqual(usage.share, 25)

    @patch("cpu_usage.cpu_ticks", return_value=None)
    @patch("cpu_usage.time.monotonic", side_effect=range(5))
    def test_grouped_processes_and_counter_resets(self, clock, ticks):
        cpu = cpu_usage.CpuSampler()
        cpu.cores = 8
        cpu.sample({3: (10, 1), 4: (1, 1)})
        usage = cpu.sample({4: (2, 1), 3: (11, 1)})
        self.assertEqual(usage.pids, (3, 4))
        self.assertEqual(usage.engine, 25)
        self.assertIsNone(usage.share)
        self.assertIsNone(cpu.sample({5: (42, 1)}).engine)
        self.assertIsNone(cpu.sample({5: (1, 1)}).engine)
        self.assertIsNone(cpu.sample({}).engine)

    @patch("cpu_usage.subprocess.check_output")
    def test_no_guessing_if_pid_ambiguous(self, ps):
        ps.return_value = b"123 0:11.00 4096 /a/.lmstudio/extensions/backends/test/llama-server\n"
        self.assertFalse(cpu_usage.engine_processes([dict(model(), engine="llama.cpp")] * 2))
        self.assertFalse(cpu_usage.engine_processes([dict(model(), engine="mlx")]))
        ps.side_effect = PermissionError()
        self.assertFalse(cpu_usage.engine_processes([dict(model(), engine="llama.cpp")]))


class ActivityTest(unittest.TestCase):
    def setUp(self):
        self.activity = lmtop.Activity()

    def event(self, kind, **kwargs):
        self.activity.read_line(json.dumps({"data": dict(type=kind, modelIdentifier="test", **kwargs)}))

    def test_progress_is_only_assigned_to_a_single_loaded_model(self):
        data = dict(type="server.log", content="Prompt processing progress: 36.2%")
        self.activity.sync([model(), model("second")], [])
        self.activity.record(data)
        self.assertFalse(self.activity.progress)
        self.activity.sync([model()], [])
        self.activity.record(data)
        self.assertEqual(self.activity.progress["test"][1], 36.2)
        self.event("runtime.log", message="n_gen = 100, tg = 15.0 t/s")
        self.assertFalse(self.activity.progress)
        self.assertIn("100 tok.", self.activity.events[0][2])

    def test_response_log_is_bounded_and_sanitized(self):
        self.event("llm.prediction.input", input="prompt")
        self.assertFalse(self.activity.responses)
        for i in range(13):
            self.event("llm.prediction.output", output="Odpowiedź %d\n\x1b[2J中文\x00" % i)
        self.assertEqual(len(self.activity.responses), 12)
        latest = self.activity.responses[0]
        self.assertNotIn("\x1b", latest.text)
        self.assertNotIn("\x00", latest.text)
        self.assertNotIn("Odpowiedź", repr(latest))
        self.assertEqual(latest.lines(2)[-2:], ["中", "文"])
        self.assertIn("Odpowiedź 12", latest.lines(60))
        self.event("llm.prediction.output", output="a" * 70000)
        self.assertIn("pominięto", self.activity.responses[0].text)

    def test_live_and_final_statistics(self):
        active = model()
        self.activity.sync([active], [])
        self.activity.read_line(b"Streaming logs from LM Studio\n")
        self.event("runtime.log", message="slot print_timings_tg: id  0 | task 7 | "
                   "n_gen =    126, tg =  21.45 t/s, tg_3s =  22.30 t/s")
        self.assertEqual(self.activity.current(active)[1:], (126, 22.3, True, 21.45))
        idle = model(status="idle")
        self.event("llm.prediction.output", output="private", stats=dict(
            promptTokensCount=4120, predictedTokensCount=148, tokensPerSecond=21.5,
            totalTimeSec=7.1, timeToFirstTokenSec=0.25, stopString="private"))
        self.activity.sync([idle], [active])
        self.assertFalse(self.activity.live)
        self.assertNotIn("private", str(self.activity.last))
        self.assertEqual(self.activity.last["test"]["tokensPerSecond"], 21.5)
        self.assertNotIn("another", self.activity.last)
        self.activity.sync([], [idle])
        self.assertFalse(self.activity.last)

    @patch("lmtop.time.monotonic")
    def test_stale_and_missing_metrics(self, clock):
        clock.return_value = 10
        active = model()
        self.activity.sync([active], [])
        self.event("runtime.log", message="n_gen = 10, tg = 30.0 t/s")
        clock.return_value = 20
        self.assertIsNone(self.activity.current(active))
        self.event("llm.prediction.output")
        self.assertFalse(self.activity.last["test"])


class Screen:
    def __init__(self, h=16, w=78):
        self.h, self.w = h, w

    def getmaxyx(self):
        return self.h, self.w

    def erase(self):
        self.lines = [" " * self.w for _ in range(self.h)]
        self.colors = [[0] * self.w for _ in range(self.h)]

    def addstr(self, y, x, text, attr):
        row = self.lines[y]
        self.lines[y] = row[:x] + text + row[x + len(text):]
        self.colors[y][x:x + len(text)] = [attr] * len(text)

    def refresh(self):
        pass


def preview():
    app = lmtop.App.__new__(lmtop.App)
    app.scr = Screen()
    app.history = lmtop.History()
    app.ACCENT, app.GREEN, app.YELLOW, app.RED = 1, 2, 3, 4
    app.CONTEXT, app.SYSTEM, app.LABEL, app.LINE, app.SELECT = 5, 6, 7, 8, 9
    app.job = app.form = app.confirm = None
    app.flash = ("", 0, 0)
    app.focus = "loaded"
    app.sel = dict(loaded=1, disk=0)
    app.poll = poll = lmtop.Poller()
    poll.mem = 40 * 2**30, 64 * 2**30, 0
    poll.server = dict(running=True, port=1234)
    poll.loaded = [dict(model("first", "idle"), modelKey="other"), model("second")]
    poll.activity.sync(poll.loaded, [])
    poll.disk = [model()]
    poll.estimates.values = {("test", 1048576, 2): 39_000_000_000, ("test", 4096, 2): 19_000_000_000}
    app.draw()
    return app


class LoadingTest(unittest.TestCase):
    def setUp(self):
        self.app = preview()
        self.app.focus = "disk"
        self.key = "meta/muse-glimmer-1.5"
        self.active = dict(model("muse", "idle"), modelKey=self.key, ttlMs=300000, parallel=4)
        self.app.poll.loaded = [self.active]
        self.app.poll.disk = [dict(self.active, maxContextLength=1048576)]
        self.app.saved = {self.key: {"context": "32768", "gpu": "max"}}

    def test_halve_live_context_from_either_panel(self):
        for panel in ("loaded", "disk"):
            self.app.focus = panel
            self.app.sel[panel] = 0
            self.app.key_main(10)
            self.app.key_form(ord("/"))
            self.app.draw()
            self.assertIn("1 048 576 → 524 288", "\n".join(self.app.scr.lines))
            args = ["load", self.key, "-c", "524288", "--gpu", "max", "--parallel", "4"]
            self.assertEqual(self.app.form_args(True), (args + ["--estimate-only"], None))
            self.assertEqual(self.app.form_args(), (args + ["--ttl", "300", "--identifier", "muse", "-y"], None))
            self.app.key_form(10)
            self.assertIsNotNone(self.app.confirm)
            self.assertIsNone(self.app.job)
            self.app.confirm = None
            self.app.key_form(27)
            self.assertEqual(self.app.saved[self.key]["context"], "32768")

    def test_exact_half_and_new_instance(self):
        self.active["contextLength"] = 100001
        self.app.key_main(10)
        self.app.key_form(ord("/"))
        self.assertEqual(self.app.form["values"]["context"], "50000")
        self.app.key_form(ord("*"))
        self.assertEqual(self.app.form["values"]["context"], "100000")
        self.app.key_form(21)
        self.assertEqual(self.app.form["values"]["context"], "")
        self.app.key_form(27)
        self.app.key_main(ord("n"))
        self.assertIsNone(self.app.form["replace"])
        self.assertEqual(self.app.form["values"]["identifier"], "")

    @patch("lmtop.lms")
    @patch("lmtop.lms_json")
    def test_preflight_guards(self, ps, cli):
        job = lmtop.Job("reload", ["load", self.key, "--identifier", "muse"], "done", Mock(), self.active)
        for loaded in (None, [], [dict(self.active, status="generating")], [dict(self.active, queued=1)],
                       [dict(self.active, contextLength=32768)], [dict(self.active, engineConfigFileEnabled=True)]):
            ps.return_value = loaded
            self.assertTrue(job.prepare_reload())
        cli.assert_not_called()
        ps.return_value = [self.active]
        cli.return_value = (1, "busy")
        with patch("lmtop.subprocess.Popen") as load:
            job.run()
            self.assertFalse(job.ok)
            load.assert_not_called()

    def test_confirmed_reload_with_fake_cli(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            cli, params, calls = root / "lms", root / "params.json", root / "calls"
            cli.write_text("#!/bin/sh\n" + f'echo "$@" >> "{calls}"\n' +
                           "if [ \"$1\" = ps ]; then echo '" + json.dumps([self.active]) + "'; fi\n")
            cli.chmod(0o700)
            with patch("lmtop.LMS", str(cli)), patch("lmtop.PARAMS_FILE", str(params)):
                self.app.key_main(10)
                self.app.key_form(ord("/"))
                self.app.key_form(10)
                self.assertFalse(calls.exists())
                self.app.confirm[1]()
                self.app.job.join(5)
                self.assertTrue(self.app.job.ok)
                self.assertEqual(calls.read_text().splitlines(), [
                    "ps --json", "unload -- muse",
                    f"load {self.key} -c 524288 --gpu max --parallel 4 --ttl 300 --identifier muse -y"])
                self.assertEqual(json.loads(params.read_text())[self.key]["context"], "524288")


class LayoutTest(unittest.TestCase):
    def test_live_cpu_and_generation(self):
        app = preview()
        app.scr = Screen(77, 204)
        app.poll.cpu = cpu_usage.CpuUsage(40, 10, (37355,), 18)
        app.poll.gpu = 99
        app.poll.activity.record(dict(type="runtime.log", modelIdentifier="second",
                                      message="n_gen = 126, tg = 21.45 t/s, tg_3s = 22.30 t/s"))
        app.history = lmtop.History()
        app.draw()
        text = "\n".join(app.scr.lines)
        for value in ("22.3 tok/s", "Średnia zadania", "126 tok.", "Cały Mac", "40.0%",
                      "LM Studio LLM", "llama-server", "10.0%", "Udział w zajętym CPU", "25.0%", "PID 37355",
                      "Średnia 99.0%", "Szczyt 99.0%"):
            self.assertIn(value, text)
        self.assertEqual(app.history.cpu[-1], (30, 10))
        self.assertIn("↑ Pozostałe 30.0%   ↓ LLM", text)
        self.assertEqual(app.history.states["second"][-1], "generating")
        app.scr = Screen(16, 78)
        app.draw()
        self.assertIn("CPU  LLM 10.0%  Mac 40.0%  GPU 99%", app.scr.lines[0])
        self.assertIn("t motyw", app.scr.lines[-2])
        app.key_main(ord("?"))
        app.draw()
        self.assertIn("Przełącz motyw", "\n".join(app.scr.lines))

    def test_cpu_and_gpu_share_time_axis_after_resize(self):
        app = preview()
        app.poll.cpu = cpu_usage.CpuUsage(25, 0, (42,), 8)
        app.poll.gpu = 100
        app.history = lmtop.History()
        with patch("lmtop.time.monotonic", return_value=1):
            app.draw()
        app.poll.cpu = cpu_usage.CpuUsage(0, 0, (42,), 8)
        app.poll.gpu = 0
        with patch("lmtop.time.monotonic", return_value=4):
            for w in (78, 99, 120, 204):
                app.scr = Screen(77, w)
                app.draw()
                lines = app.scr.lines
                top = next(i for i, line in enumerate(lines) if "³cpu" in line)
                mid = lines[top].index("⁴gpu") - 3
                left = lines[top].index("³cpu") - 3
                self.assertEqual(mid - left, w - mid)
                self.assertIn("0.0%", lines[top + 1][mid:])
                self.assertEqual(lines[top + 7][mid - 4:mid - 2], "⡇ ")
                self.assertEqual(lines[top + 7][w - 4:w - 2], "⡇ ")
                self.assertEqual(lines[top + 14].count("%d s ·" % (2 * (w - mid - 4))), 2)
        self.assertEqual(list(app.history.gpu), [100, None, None, 0])
        self.assertIn("Średnia 50.0%", lines[top + 2])

    def test_ram_graph_has_two_independent_columns_per_character(self):
        app = preview()
        app.dot_graph(1, 2, 2, 3, [1, None, None, 1, .5, .5], [app.GREEN], normalize=True)
        self.assertEqual(app.scr.lines[1][2:5], "⡇⢸ ")
        self.assertEqual(app.scr.lines[2][2:5], "⡇⢸⣿")

    def test_cpu_mirrors_dots_and_rows_without_reversing_time(self):
        app = preview()
        app.scr.erase()
        # 25% pełnej skali, po osiem pionowych punktów na każdą połowę.
        app.history.cpu.extend([(25, 0), (0, 25), (3.125, 3.125), (6.25, 6.25)])
        app.draw_cpu(0, 10, 11, 50, cpu_usage.CpuUsage(12.5, 6.25, (42,), 8))
        self.assertEqual([row[56:58] for row in app.scr.lines[5:10]],
                         ["⡇ ", "⡇⣠", "──", "⢸⠙", "⢸ "])
        self.assertEqual(app.scr.colors[6][57], app.scr.colors[8][57])
        self.assertIn("0–25%", app.scr.lines[10])

    def test_cpu_gap_is_not_counted_as_unrelated_work(self):
        history = lmtop.History()
        with patch("lmtop.time.monotonic", side_effect=[1, 3, 4]):
            history.sample(None, [model(status="idle")], lmtop.Activity(), None, cpu_usage.CpuUsage(35))
            history.sample(None, [], lmtop.Activity(), None, cpu_usage.CpuUsage(35))
            history.sample(None, [], lmtop.Activity(), None, cpu_usage.CpuUsage(35, 15))
        self.assertEqual(list(history.cpu), [(None, None), (None, None), (35, None), (20, 15)])

    def test_terminal_palette_only_refreshes_changed_rows(self):
        app = preview()
        window = Mock()
        window.getmaxyx.return_value = (36, 100)
        app.scr = window
        with patch("lmtop.supports_rgb", return_value=True), patch("sys.stdout", new_callable=io.StringIO) as stream:
            app.theme("terminal")
            app.draw()
            output = stream.getvalue()
            self.assertIn("\033[", output)
            self.assertIn("\033[0;32m", output)
            self.assertIn("\033[0;39;7m", output)
            self.assertNotRegex(output, r"(?:38|48);[25];")
            self.assertNotRegex(output, r"\x1b\[0;3[45][;m]")
            self.assertNotIn("┤", output)
            self.assertNotIn("├", output)
            app.scr.refresh()
            self.assertEqual(stream.getvalue(), output)
            app.scr.addstr(0, 0, "\033[2J", 0)
            app.scr.refresh()
            self.assertNotIn("\033[2J", stream.getvalue())

    @patch("lmtop.supports_rgb", return_value=True)
    def test_theme_switch_repaints_all_rows(self, supports):
        app = preview()
        window = Mock()
        window.getmaxyx.return_value = (77, 204)
        app.scr = window
        with patch.dict("os.environ", LMTOP_THEME=""):
            app.theme()
        screen = app.scr
        for theme in ("btop", "terminal", "btop"):
            with self.subTest(theme=theme), patch("sys.stdout", new_callable=io.StringIO) as stream:
                self.assertEqual(app.theme_name, theme)
                self.assertIs(app.scr, screen)
                app.draw()
                frame = stream.getvalue()
                self.assertIn("\033[77;1H", frame)
                self.assertIn("motyw [" + theme + "]", frame)
                self.assertEqual("48;2;0;0;0" in frame, theme == "btop")
                self.assertEqual("38;2;" in frame, theme == "btop")
                app.key_main(ord("t"))

    @patch("lmtop.supports_rgb", return_value=False)
    @patch("lmtop.curses.has_colors", return_value=True)
    @patch("lmtop.curses.use_default_colors", side_effect=lmtop.curses.error)
    @patch("lmtop.curses.COLORS", 256, create=True)
    @patch("lmtop.curses.color_pair", side_effect=lambda n: n)
    @patch("lmtop.curses.init_pair")
    def test_fallback_without_terminal_defaults(self, init, *_):
        app = preview()
        app.scr = Mock()
        app.theme("terminal")
        self.assertEqual(app.theme_name, "btop")
        self.assertTrue(init.called)
        self.assertEqual(init.call_args_list[-1].args[2], 16)

    def test_fullscreen_with_one_response(self):
        app = preview()
        app.poll.loaded = [model(status="idle")]
        app.poll.rss = 21 * 2**30
        app.poll.disk = [dict(model(), modelKey=key) for key in ("test", "another", "embedding")]
        app.poll.activity.record(dict(type="llm.prediction.output", modelIdentifier="test", output="Tekst odpowiedzi",
                                      stats=dict(promptTokensCount=16031, predictedTokensCount=170,
                                                 tokensPerSecond=16, timeToFirstTokenSec=48.21, totalTimeSec=58.7)))
        app.scr = Screen(77, 204)
        app.draw()
        lines = app.scr.lines
        self.assertIn("q wyjdź", lines[-2])
        self.assertIn("t motyw", lines[-2])
        answers = next(i for i, line in enumerate(lines) if "⁷odpowiedzi" in line)
        ram = next(i for i, line in enumerate(lines) if "²ram" in line)
        models = next(i for i, line in enumerate(lines) if "⁵załadowane" in line)
        self.assertGreater(ram - answers, models - ram)
        self.assertLessEqual(models - ram, 15)
        self.assertIn("³cpu", lines[ram][68:136])
        self.assertIn("⁴gpu", lines[ram][136:])
        self.assertIn("Brak odczytu", lines[ram + 2][136:])
        self.assertIn("Tekst odpowiedzi", "\n".join(lines[answers:ram]))
        self.assertIn("¹ostatnia odpowiedź", lines[1])
        self.assertIn("Aktywność", "\n".join(lines[:ram]))
        for name in ("System i inne", "Model", "Kontekst + buf."):
            self.assertTrue(any("─ " + name + " " in line[:68] for line in lines[ram:]))
        self.assertTrue(any("Prognoza pamięci" in line[102:] for line in lines))
        self.assertTrue(any("Po 1. tokenie  10.49 s" in line[:122] for line in lines))
        self.assertTrue(all(line.strip() for line in lines[:-1]))

    def test_response_reader_keeps_selection_scroll_and_exits(self):
        app = preview()
        def finish(text):
            app.poll.activity.record(dict(type="llm.prediction.output", modelIdentifier="second",
                                          output=text, stats=dict(tokensPerSecond=18.5)))
        finish("Pierwsza")
        finish("\n".join("Wiersz %d" % i for i in range(60)))
        app.key_main(ord("o"))
        app.draw()
        self.assertIn("Wiersz 0", app.scr.lines[4])
        app.key_main(lmtop.curses.KEY_NPAGE)
        app.draw()
        self.assertIn("Wiersz 10", app.scr.lines[4])
        finish("Nowsza")
        app.draw()
        self.assertIn("Wiersz 10", app.scr.lines[4])
        app.key_main(lmtop.curses.KEY_END)
        app.draw()
        self.assertIn("Wiersz 59", app.scr.lines[-3])
        app.key_main(lmtop.curses.KEY_DOWN)
        app.draw()
        self.assertIn("Pierwsza", app.scr.lines[4])
        self.assertIn("18.5 tok/s", app.scr.lines[1])
        app.key_main(27)
        self.assertFalse(app.reader)
        self.assertIsNone(app.reading)
        self.assertEqual(app.focus, "loaded")

    def test_large_lists_and_empty_state_keep_footer_visible(self):
        app = preview()
        for count in (0, 100):
            app.poll.loaded = [model(str(i)) for i in range(count)]
            app.poll.disk = [dict(model(), modelKey="disk-%d" % i) for i in range(count)]
            app.sel = dict(loaded=99, disk=99)
            for h, w in ((77, 204), (45, 119), (36, 100), (16, 78)):
                with self.subTest(count=count, h=h, w=w):
                    app.scr = Screen(h, w)
                    app.draw()
                    lines = app.scr.lines
                    self.assertIn("q wyjdź", lines[-2])
                    self.assertIn("disk-99" if count else "Brak modeli na dysku", "\n".join(lines))
                    self.assertTrue(all(len(line) == w for line in lines))

    def test_idle_forecast_and_session_totals(self):
        app = preview()
        app.scr = Screen(36, 100)
        app.poll.loaded = [model(status="idle")]
        app.draw()
        self.assertIn("Prognoza pamięci", "\n".join(app.scr.lines))
        self.assertNotIn("Brak próbek", "\n".join(app.scr.lines))
        for n in (33, 72):
            app.poll.activity.record(dict(type="llm.prediction.output", modelIdentifier="test",
                                          stats=dict(promptTokensCount=3000, predictedTokensCount=n)))
        app.draw()
        self.assertEqual(app.poll.activity.totals["test"], (2, 6000, 105))
        self.assertIn("Wyjście  105", "\n".join(app.scr.lines))
        app.key_main(ord("?"))
        app.draw()
        self.assertIn("skróty", "\n".join(app.scr.lines))
        app.key_main(27)
        self.assertFalse(app.help_open)

    def test_context_shortcuts_and_estimate_invalidation(self):
        app = preview()
        app.saved = {}
        app.poll.disk[0]["maxContextLength"] = 48000
        app.open_form()
        app.form["estimate"] = ["stary wynik"]
        app.key_form(lmtop.curses.KEY_RIGHT)
        self.assertEqual(app.form["values"]["context"], "48000")
        self.assertFalse(app.form["estimate"])
        app.key_form(lmtop.curses.KEY_LEFT)
        self.assertEqual(app.form["values"]["context"], "32768")

    def test_small_terminal_scroll_and_partial_estimate(self):
        app = preview()
        lines = app.scr.lines
        self.assertIn("GiB", lines[1])
        self.assertIn("2/2", lines[7])
        self.assertNotIn("~39.0 GB", lines[7])
        for value in ("second", "17.4 GB", "1 048 576", "39.0 GB", "20.0 GB", "generuje"):
            self.assertIn(value, lines[9])
        self.assertIn("test", lines[13])
        app.poll.loaded = app.poll.loaded[1:]
        app.draw()
        self.assertIn("~39.0 GB", app.scr.lines[7])
        self.assertIn("Kontekst >4k", app.scr.lines[5])

    def test_rss_colors_history_and_resizing(self):
        app = preview()
        app.poll.loaded = app.poll.loaded[1:]
        app.poll.rss = 25 * 2**30
        app.poll.mem = int(46.1 * 2**30), 64 * 2**30, 0
        app.poll.activity.record(dict(type="llm.prediction.output", modelIdentifier="second",
                                      stats=dict(promptTokensCount=38353, predictedTokensCount=34,
                                                 tokensPerSecond=12.8, timeToFirstTokenSec=0.68,
                                                 totalTimeSec=3.3)))
        app.poll.loaded[0]["status"] = "idle"
        app.poll.activity.sync(app.poll.loaded, [])
        app.focus = "disk"
        app.history = lmtop.History()
        for h, w in [(36, 99), (24, 80), (16, 78), (40, 142)]:
            app.scr = Screen(h, w)
            app.draw()
            lines = app.scr.lines
            self.assertTrue(all(len(line) == w for line in lines))
            ram = next(i for i, line in enumerate(lines) if "²ram" in line)
            self.assertTrue({app.SYSTEM, app.GREEN, app.CONTEXT, app.LINE} <= set(app.scr.colors[ram + 1][:w // 2]))
            self.assertIn("~21.1 GiB", lines[ram + 2])
            self.assertIn("~16.2 GiB", lines[ram + 3])
            self.assertIn("~8.8 GiB", lines[ram + 4])
            self.assertIn("12.8 tok/s", lines[1])
            self.assertIn("38 353 → 34 tok.", lines[3])
            self.assertIn("0.68 s", lines[4])
            if h >= 36:
                self.assertIn("⁷odpowiedzi", "\n".join(lines))
                self.assertIn("³cpu", lines[ram])
                self.assertIn("⁴gpu", lines[ram])
            self.assertTrue(any("q wyjdź" in line and line.endswith("╯") for line in lines))

    @patch("lmtop.time.monotonic")
    def test_history_only_records_one_sample_per_second(self, clock):
        clock.return_value = 10
        app = preview()
        app.poll.activity.record(dict(type="runtime.log", modelIdentifier="second",
                                      message="n_gen = 31, tg = 15.0 t/s"))
        clock.return_value = 11
        app.draw()
        app.draw()
        self.assertIn("15.0 tok/s", app.scr.lines[1])
        self.assertEqual(list(app.history.rates["second"]), [None, 15.0])
        clock.return_value = 20
        app.draw()
        self.assertIsNone(app.history.rates["second"][-1])


if __name__ == "__main__":
    unittest.main()
