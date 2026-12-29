"""python3 -I -B tools/test_model.py: scripts/model.sh when a download comes out wrong. Needs no card, build or network.
The script runs in an empty folder with short lists of its own; curl, df and the packer are stand-ins."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CURL = 'while (($#)); do [[ $1 == -o ]] && out=$2; url=$1; shift; done; echo "${url##*/}" >> fetched; cp "hub/${url##*/}" "$out"'
STAND_INS = {
    "bin/curl": CURL,
    "bin/df": 'echo; echo "disk 0 0 900000000 0% /"',
    "home/build/cargo/release/onecat": 'while [[ $1 != --out ]]; do shift; done; touch "$2/pack_meta.json"',
}


class Model(unittest.TestCase):
    def test_a_wrong_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            top, home = Path(folder, "checkout"), Path(folder, "home")
            shutil.copytree(ROOT / "scripts", top / "scripts")
            for name in ("bin", "config", "hub"):
                (top / name).mkdir()
            lists = [entry.name for entry in (ROOT / "config").glob("*.sha256")]
            for name in lists:
                (top / "config" / name).write_text(f"{hashlib.sha256(b'right').hexdigest()}  {name}.safetensors\n")
                (top / "hub" / f"{name}.safetensors").write_text("right")
            for name, text in STAND_INS.items():
                file = (Path(folder) if name.startswith("home/") else top) / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"#!/usr/bin/env bash\n{text}\n")
                file.chmod(0o755)
            env = {"PATH": f"{top / 'bin'}:{os.environ['PATH']}", "HOME": folder, "LAYOUT": "tensor", "CUDA_VISIBLE_DEVICES": "0",
                   "MUSE_HOME": str(home), "HONEYPOT_HOME": str(home), "QWEN4_HOME": str(home)}

            def run() -> tuple[int, str, list[str]]:
                (top / "fetched").write_text("")
                r = subprocess.run([top / "scripts/model.sh"], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                return r.returncode, r.stdout, (top / "fetched").read_text().split()

            wrong = "model.sha256.safetensors"
            (top / "hub" / wrong).write_text("a page that says: come back later")
            code, said, fetched = run()
            self.assertEqual((code != 0, fetched), (True, [wrong]), said)
            self.assertIn(f"{wrong}: FAILED", said)
            self.assertIn(f"{home / 'model'} is not the published one (named above). Delete that file and run scripts/model.sh again.", said)

            (home / "model" / wrong).unlink()
            (top / "hub" / wrong).write_text("right")
            code, said, fetched = run()
            self.assertEqual((code, sorted(fetched)), (0, sorted(f"{name}.safetensors" for name in lists)), said)


if __name__ == "__main__":
    unittest.main()
