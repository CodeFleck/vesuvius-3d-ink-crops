"""Do the processor part of the crops ahead of time in helper processes, so that the GPU does not wait for it.

The main process keeps the only copy of the models, blends and writes. A thread in it reads the crops ahead; each helper
runs pipeline.infer_crop on one crop and sends every model call back to the main process. Each model call gets the same
input, one call at a time, as without helpers, so the output is the same."""
from __future__ import annotations

import functools
import multiprocessing as mp
import signal
import threading
import traceback
from multiprocessing.connection import wait

from .errors import CROP_ERRORS, CropGeometryError
from .pipeline import infer_crop

_SILENT_MIN = 30  # no word from any busy helper for so long: something hangs


def need_box_of(origin, edge, region):
    """The part of a crop that its block keeps, (lo, hi) in crop voxels; region = (lo, hi) of the block in volume voxels."""
    return ([max(int(region[0][d]) - origin[d], 0) for d in range(3)],
            [min(int(region[1][d]) - origin[d], edge) for d in range(3)])


def closes_helpers(fn):
    """Give fn an empty list `helpers` and close whatever it put there, however fn ends."""
    @functools.wraps(fn)
    def run(*args, **kw):
        helpers = []
        try:
            return fn(*args, helpers=helpers, **kw)
        finally:
            for h in helpers:
                h.close()
    return run


class _Remote:
    """Stands in for a model inside a helper: the call is made by the main process."""

    def __init__(self, conn, name, takes_need=False):
        self.conn, self.name, self.takes_need = conn, name, takes_need

    def predict(self, *args):
        self.conn.send((self.name, args))
        return self.conn.recv()


def _helper(conn, cfg, takes_need):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is handled by the main process
    pagefinder, reader = _Remote(conn, "pagefinder"), _Remote(conn, "reader", takes_need)
    try:
        conn.send(("ready", None))
        while True:
            job = conn.recv()
            if job is None:
                return
            crop, centre, kw = job
            lines, ink, bad = [], None, None
            try:
                ink = infer_crop(crop, centre, cfg, dense=None, reader=reader, pagefinder=pagefinder, out=None,
                                 log=lines.append, **kw)["ink"]
            except (EOFError, OSError):
                raise
            except Exception as e:  # noqa: BLE001
                bad = (isinstance(e, CROP_ERRORS), str(e), traceback.format_exc())
            conn.send(("done", (ink, lines, bad)))
    except (EOFError, OSError):  # the main process is gone
        return


class CropsAhead:
    """The crops of `plan` = [(origin, block region)], handed out in that order by read() and then ink()."""

    def __init__(self, workers, source, umb, cfg, plan, edge, is_papyrus, pagefinder, reader):
        self.source, self.umb, self.cfg, self.plan, self.edge, self.is_papyrus = source, umb, cfg, plan, edge, is_papyrus
        self.models = dict(pagefinder=pagefinder, reader=reader)
        self.axis = str(cfg.get("surfaces", {}).get("variant", "base")).lower() == "axis"
        self.have = {}   # index in plan -> (crop, chunks to report, is papyrus) or the exception reading it raised
        self.done = {}   # index in plan -> (ink, log lines, error)
        self.at = -1     # the crop read() gave last
        self.todo, self.idle, self.busy = [], [], {}
        self.stop = False
        self.room = threading.Semaphore(2 * int(workers) + 2)
        self.wake_in, self.wake_out = mp.Pipe(duplex=False)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(int(workers)):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_helper, args=(b, cfg, bool(getattr(reader, "takes_need", False))), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
            self.busy[a] = None  # until it says "ready"
        self.thread = threading.Thread(target=self._read_all, daemon=True)
        self.thread.start()

    # -- reading thread
    def _read_all(self):
        read = getattr(self.source, "read_crop_noting_cuts", None) or (lambda o, e: (self.source.read_crop(o, e), ()))
        for i, (origin, region) in enumerate(self.plan):
            self.room.acquire()
            if self.stop:
                return
            job = None
            try:
                crop, cut = read(origin, self.edge)
                papyrus = self.is_papyrus(crop, self.cfg)
                item = (crop, cut, papyrus)
                if papyrus:
                    mid = [v + (self.edge - 1) / 2.0 for v in origin]
                    cy, cx = self.umb.centre_yx(mid[0])
                    kw = dict(need_box=need_box_of(origin, self.edge, region))
                    if self.axis:
                        kw["r_axis"] = self.umb.r_axis(mid, self.cfg["surfaces"].get("axis_smooth_z", 150.0))
                        kw["axis_dir"] = self.umb.axis_dir(mid[0])
                    job = (crop, (cy - origin[1], cx - origin[2]), kw)
            except Exception as e:  # noqa: BLE001 - raised by read() when the run gets to this crop
                item = e
            if job is not None:
                self.todo.append((i, job))
            self.have[i] = item
            try:
                self.wake_out.send(None)
            except OSError:  # closed meanwhile
                return
            if isinstance(item, Exception):
                return

    # -- main process
    def _serve(self):
        """Hand out crops, wait for the next message, answer it."""
        while self.todo and self.idle:
            c = self.idle.pop()
            i, job = self.todo.pop(0)
            self.busy[c] = i
            c.send(job)
        ready = wait(self.conns + [self.wake_in], timeout=60.0 * _SILENT_MIN if len(self.idle) < len(self.conns) else None)
        if not ready:
            raise RuntimeError(f"no word from any helper process for {_SILENT_MIN} minutes. Finished blocks are kept: run the "
                               "same command again, with --workers 0 if it happens again")
        for c in ready:
            try:
                what, x = c.recv(), None
                if c is self.wake_in:
                    continue
                what, x = what
                if what in self.models:
                    c.send(self.models[what].predict(*x))
                    continue
            except (EOFError, ConnectionError) as e:
                raise RuntimeError("a helper process ended unexpectedly (out of memory?). Finished blocks are kept: run the same "
                                   "command again, with a smaller --workers (0: none)") from e
            if what == "done":
                self.done[self.busy.pop(c)] = x
            self.idle.append(c)

    def read(self, origin):
        """The next crop of the plan and whether it holds papyrus."""
        self.at += 1
        if self.plan[self.at][0] != tuple(origin):
            raise RuntimeError(f"crop order: expected {self.plan[self.at][0]}, asked for {origin}")
        while self.at not in self.have:
            self._serve()
        item = self.have.pop(self.at)
        self.room.release()
        if isinstance(item, Exception):
            raise item
        if item[1]:
            self.source.cut_off.update(item[1])
        return item[0], item[2]

    def ink(self, log):
        """The ink of the crop read() gave last."""
        while self.at not in self.done:
            self._serve()
        ink, lines, bad = self.done.pop(self.at)
        for line in lines:
            log(line)
        if bad is not None:
            geometry, text, trace = bad
            raise (CropGeometryError(text) if geometry else RuntimeError(f"a crop failed in a helper process: {text}")) \
                from RuntimeError("in the helper process:\n" + trace)
        return ink

    def close(self):
        self.stop = True
        self.room.release()
        for c in self.conns:
            if c in self.idle:
                try:
                    c.send(None)
                except OSError:
                    pass
        for c, p in zip(self.conns, self.procs):
            if c not in self.idle:
                p.terminate()
            p.join(30)
            c.close()
        self.thread.join(1)
        self.wake_out.close()
