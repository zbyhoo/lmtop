import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
        self.assertIn("43.8 / 64 GiB", app.scr.lines[1])
        self.assertIn("14.8 GiB", app.scr.lines[6])
        self.assertNotIn("btop", "\n".join(app.scr.lines))
        app.key_main(ord("m"))
        app.draw()
        self.assertIn("43.8 / 64 GiB", app.scr.lines[1])

    def test_macos_memory_without_anonymous_counter(self):
        out = ("Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
               "Pages active: 100.\nPages inactive: 25.\nPages speculative: 5.\n"
               "File-backed pages: 30.\nPages purgeable: 10.\n"
               "Pages wired down: 15.\nPages occupied by compressor: 20.\n")
        self.assertEqual(lmtop.parse_vm_stat(out, 2**30), (125 * 4096, 2**30, 20 * 4096))

    @patch("lmtop.subprocess.check_output")
    def test_engine_rss_and_partition(self, ps):
        ps.return_value = (b"   456 /usr/bin/llama-server\n"
                           b"26214400 /Users/test/.lmstudio/extensions/backends/llama.cpp/llama-server\n")
        loaded = [dict(model(), engine="llama.cpp")]
        rss = lmtop.engine_rss(loaded)
        self.assertEqual(rss, 25 * 2**30)
        used = 46 * 2**30
        parts = lmtop.memory_parts(used, (18 * 10**9, 45 * 10**9), rss, loaded)
        self.assertEqual(sum(parts), used)
        self.assertEqual(parts, (21 * 2**30, loaded[0]["sizeBytes"], rss - loaded[0]["sizeBytes"]))
        self.assertIsNone(lmtop.engine_rss(loaded * 2))
        self.assertIsNone(lmtop.engine_rss([model()]))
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


class ActivityTest(unittest.TestCase):
    def setUp(self):
        self.activity = lmtop.Activity()

    def event(self, kind, **kwargs):
        self.activity.read_line(json.dumps({"data": dict(type=kind, modelIdentifier="test", **kwargs)}))

    def test_live_and_final_statistics(self):
        active = model()
        self.activity.sync([active], [])
        self.activity.read_line(b"Streaming logs from LM Studio\n")
        self.event("runtime.log", message="slot print_timings_tg: id  0 | task 7 | "
                   "n_gen =    126, tg =  21.45 t/s, tg_3s =  22.30 t/s")
        self.assertEqual(self.activity.current(active)[1:], (126, 22.3, True))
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
    app.CYAN, app.GREEN, app.YELLOW, app.RED = 1, 2, 3, 4
    app.MAGENTA, app.BLUE, app.LABEL, app.LINE, app.SELECT = 5, 6, 7, 8, 9
    app.gradient = [1, 2, 3]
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
    def test_true_color_only_refreshes_changed_rows(self):
        app = preview()
        window = Mock()
        window.getmaxyx.return_value = (36, 100)
        app.scr = window
        with patch("lmtop.supports_rgb", return_value=True), patch("sys.stdout", new_callable=io.StringIO) as stream:
            app.theme()
            app.draw()
            output = stream.getvalue()
            self.assertIn("\033[", output)
            self.assertIn("38;2;", output)
            self.assertNotIn("┤", output)
            self.assertNotIn("├", output)
            app.scr.refresh()
            self.assertEqual(stream.getvalue(), output)
            app.scr.addstr(0, 0, "\033[2J", 0)
            app.scr.refresh()
            self.assertNotIn("\033[2J", stream.getvalue())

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
            self.assertTrue({app.BLUE, app.GREEN, app.MAGENTA, app.LINE} <= set(app.scr.colors[2][:w // 2]))
            self.assertIn("~21.1 GiB", lines[3])
            self.assertIn("~16.2 GiB", lines[4])
            self.assertIn("~8.8 GiB", lines[5])
            self.assertIn("12.8 tok/s", lines[1])
            self.assertIn("38 353 → 34 tok.", lines[3])
            self.assertIn("0.68 s", lines[4])
            if h >= 36:
                self.assertIn("⁵odpowiedzi", "\n".join(lines))
                self.assertIn(app.MAGENTA, [row[w // 2 - 3] for row in app.scr.colors[6:16]])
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
