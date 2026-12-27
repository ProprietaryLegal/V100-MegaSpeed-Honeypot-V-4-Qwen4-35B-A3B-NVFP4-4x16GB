"""hardware.py : the four cards of CUDA_VISIBLE_DEVICES, the links between them, the disks, the memory and the port. It only looks and changes nothing.

--start  : the same without the disks, for scripts/start.sh
--layout : one word, the layout for these cards: tensor when NVLink connects all four and is not switched off, otherwise layers"""
from __future__ import annotations

import csv
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple


class Card(NamedTuple):
    index: int
    name: str
    mib: int

    @property
    def gb(self) -> int:
        return 32 if self.mib > 20000 else 16


def ask(*words: str) -> str:
    try:
        return re.sub(r"\x1b\[[0-9;]*m", "", subprocess.run(["nvidia-smi", *words], capture_output=True, text=True, check=True).stdout)
    except FileNotFoundError:
        raise SystemExit("nvidia-smi is missing. Install the NVIDIA driver.") from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"nvidia-smi failed: {(error.stderr or error.stdout).strip()[:300]}") from None


def cards(idle: bool = True) -> list[Card]:
    rows = [[w.strip() for w in row] for row in csv.reader(ask("--query-gpu=index,uuid,name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits").splitlines())]
    wanted = [w for w in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if w]
    if len(set(wanted)) != 4 or len(wanted) != 4:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to four different cards, for example 0,1,2,3.")
    known = {key: row for row in rows for key in (row[0], row[1])}
    if any(w not in known for w in wanted):
        raise SystemExit("A card of CUDA_VISIBLE_DEVICES is not there. See nvidia-smi -L.")
    chosen = [known[w] for w in wanted]
    for index, _, name, total, used, driver in chosen:
        if "V100" not in name or int(total) < 15900:
            raise SystemExit(f"Card {index} is a {name} with {total} MiB. This build needs Tesla V100 cards with 16 or 32 GB.")
        if idle and int(used) > 100:
            raise SystemExit(f"Card {index} is in use ({used} MiB). Nothing was stopped.")
        if int(driver.split(".")[0]) < 525:
            raise SystemExit(f"Driver {driver} is too old for the CUDA 12 runtime. Use 525 or newer; we use 580.")
    found = [Card(int(row[0]), row[2], int(row[3])) for row in chosen]
    if found[0].mib > min(card.mib for card in found):
        raise SystemExit("The engine plans by the first card. Name the one with the least memory first in CUDA_VISIBLE_DEVICES.")
    return found


def nvlink(order: list[Card]) -> tuple[int, int]:
    """How many of the pairs of cards have NVLink between them, and how many pairs there are."""
    rows = [line.split() for line in ask("topo", "-m").splitlines() if line.strip()]
    columns = [w for w in rows[0] if re.fullmatch(r"GPU\d+", w)]
    links = {row[0]: dict(zip(columns, row[1:])) for row in rows[1:] if row[0] in columns}
    pairs = [(a.index, b.index) for i, a in enumerate(order) for b in order[i + 1:]]
    return sum(links.get(f"GPU{a}", {}).get(f"GPU{b}", "").startswith("NV") for a, b in pairs), len(pairs)


def nvlink_off() -> bool:
    return os.environ.get("ONECAT_DISABLE_NVLINK", "")[:1] not in ("", "0")   # the engine reads it the same way: empty or 0 is no


def room(starting: bool) -> None:
    port = int(os.environ.get("PORT", "18049"))
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            raise SystemExit(f"Port {port} is taken. Set PORT to a free one.") from None
    packed = (Path(os.environ["PACK_DIR"]) / "pack_meta.json").exists()
    needs: dict[int, tuple[int, list[str]]] = {}   # by disk, so that two folders on one disk are added up
    for name, need, what in (("MODEL_DIR", 49, "the model"), ("PACK_DIR", 47, "the packed weights")):
        folder = Path(os.environ[name])
        if starting or packed or any(folder.rglob("*.safetensors")):
            continue
        at = next(p for p in (folder, *folder.parents) if p.exists())
        disk = at.stat().st_dev
        total, names = needs.get(disk, (0, []))
        needs[disk] = (total + need, [*names, f"{what} in {folder}"])
        free = shutil.disk_usage(at).free // 10**9
        if free < needs[disk][0]:
            raise SystemExit(f"{needs[disk][0]} GB are needed for {' and '.join(needs[disk][1])}, and {free} are free there. Set {name} to a folder on another disk.")
    memory = {line.split(":")[0]: int(line.split()[1]) // 2**20 for line in Path("/proc/meminfo").read_text().splitlines()}
    takes = {"tensor": 40, "layers": 27}[os.environ["LAYOUT"]]
    if memory["MemAvailable"] < takes + 4:
        raise SystemExit(f"{memory['MemAvailable']} GiB of the computer's memory are free. The server takes about {takes}, 20 of them for the model's word table.")


def main() -> None:
    if sys.argv[1:] == ["--layout"]:
        linked, pairs = nvlink(cards(idle=False))
        print("tensor" if linked == pairs and not nvlink_off() else "layers")
        return
    starting = sys.argv[1:] == ["--start"]
    found = cards()
    linked, pairs = nvlink(found)
    room(starting)
    sizes = " and ".join(f"{sum(c.gb == gb for c in found)} with {gb} GB" for gb in (16, 32) if any(c.gb == gb for c in found))
    print(f"Cards {', '.join(str(c.index) for c in found)}: four idle V100s, {sizes}.")
    if os.environ["LAYOUT"] == "layers":
        why = "ONECAT_DISABLE_NVLINK is set" if nvlink_off() else f"NVLink between {linked} of {pairs} pairs of cards"
        print(f"{why}. LAYOUT=layers: each card holds a run of the layers, and one hands on to the next. It takes text only. For pictures use LAYOUT=tensor, which has its own pack.")
    elif nvlink_off():
        print("ONECAT_DISABLE_NVLINK is set: the cards will exchange through the computer's memory.")
    elif linked == pairs:
        print("NVLink between all four: the cards exchange over it.")
    else:
        print(f"NVLink between {linked} of {pairs} pairs of cards: they will exchange over PCIe, directly if the board allows it, otherwise through the computer's memory.")
        if (os.cpu_count() or 1) < 8:
            print("The way through the computer's memory keeps processors busy, and there are fewer than 8. If writing stutters, set ONECAT_Q4_HOST_SUM=0.")
    if not starting:
        print("Disk, memory and port are fine.")


if __name__ == "__main__":
    main()
