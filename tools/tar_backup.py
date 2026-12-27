"""Archive backup to Google Drive: two tar files instead of one upload per file.

  tb = TarBackup(fs, '/marimo/CAR_R1', 'runs/car_r1/tar', lock, interval=600); tb.start()
  tb.restore()        # new session, before anything else

Remote layout: static.tgz (encodings, captions, retrieval output; uploaded when it changes),
pred-0.tgz / pred-1.tgz (predictions, logs, provenance; alternating), READY.json written last.
"""
import json
import subprocess
import threading
import time
from pathlib import Path


class TarBackup:
    def __init__(self, fs, work, remote, lock=None, interval=600):
        self.fs, self.work, self.remote = fs, Path(work), remote.strip("/")
        self.lock, self.interval = lock or threading.Lock(), interval
        self._stop, self._thread, self._static_sig, self._n = threading.Event(), None, None, 0

    def _log(self, *a):
        with open(self.work / "logs" / "drive_sync.log", "a", encoding="utf8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a) + "\n")

    def _split(self):
        static, pred = [], []
        for top in ("runs", "logs", "provenance"):
            for p in sorted((self.work / top).rglob("*")):
                if not p.is_file() or p.name.endswith((".tmp", ".pid", ".npy")) or p.name in ("drive_sync.log", "enc_partial.json"):
                    continue
                rel = p.relative_to(self.work).as_posix()
                (pred if ("/pred/" in rel or top != "runs") else static).append(rel)
        return static, pred

    def _tar(self, name, files):
        lst, out = Path("/tmp") / (name + ".list"), Path("/tmp") / name
        lst.write_text("\n".join(files) + "\n", encoding="utf8")
        subprocess.run(["tar", "-czf", str(out), "-C", str(self.work), "--ignore-failed-read", "-T", str(lst)], check=False)
        return out

    def sync_once(self):
        with self.lock:
            t0 = time.time()
            try:
                static, pred = self._split()
                self.fs.makedirs(self.remote, exist_ok=True)
                sig = json.dumps([[f, (self.work / f).stat().st_size] for f in static])
                info = dict(time=t0, n_pred=len(pred), n_static=len(static))
                if sig != self._static_sig:
                    out = self._tar("static.tgz", static)
                    self.fs.put(str(out), f"{self.remote}/static.tgz")
                    self._static_sig = sig
                    self._log("TAR_STATIC", len(static), "files", out.stat().st_size, "bytes")
                slot = "pred-%d.tgz" % (self._n % 2)
                out = self._tar(slot, pred)
                self.fs.put(str(out), f"{self.remote}/{slot}")
                info.update(newest=slot, bytes=out.stat().st_size)
                with self.fs.open(f"{self.remote}/READY.json", "wb") as f:
                    f.write(json.dumps(info).encode("utf8"))
                self._n += 1
                self._log("BACKUP_COMPLETE tar", slot, len(pred), "files", out.stat().st_size, "bytes", "%.0fs" % (time.time() - t0))
                return True
            except Exception as err:
                self._log("BACKUP_FAILED tar", type(err).__name__, err)
                return False

    def _loop(self):
        self.sync_once()
        while not self._stop.wait(self.interval):
            self.sync_once()

    def start(self):
        if not (self._thread and self._thread.is_alive()):
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            self._log("TAR_WORKER_STARTED interval", self.interval)

    def stop(self):
        self._stop.set()

    def restore(self):
        with self.fs.open(f"{self.remote}/READY.json", "rb") as f:
            info = json.loads(f.read().decode("utf8"))
        for name in ("static.tgz", info["newest"]):
            self.fs.get(f"{self.remote}/{name}", "/tmp/" + name)
            subprocess.run(["tar", "-xzf", "/tmp/" + name, "-C", str(self.work)], check=True)
        print("RESTORED", info)
        return info
