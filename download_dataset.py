"""Download only the selected crop folders from the public Kaggle archive.

No dataset files are redistributed. HTTP byte ranges avoid downloading the
12.5 GB full archive. If the server does not support ranges, use KaggleHub or
an extracted dataset and set SMARTSIGN_DATASET_DIR in the notebook.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import struct
import zipfile
import zlib
import requests

URL = "https://www.kaggle.com/api/v1/datasets/download/nomihsa965/traffic-signs-dataset-mapillary-and-dfg"


def download_crops(destination="dataset"):
    root = Path(destination).resolve()
    crops = root / "crops"
    mapping = json.loads(Path(__file__).with_name("selected_classes.json").read_text())
    done = root / ".complete"
    if done.exists() and all((crops / c).is_dir() for c in mapping):
        return str(crops)

    response = requests.get(URL, headers={"Range": "bytes=-65536"}, timeout=60)
    response.raise_for_status()
    if response.status_code != 206:
        raise RuntimeError("Kaggle did not support byte ranges. Use the manual dataset option.")
    size = int(response.headers["Content-Range"].split("/")[-1])
    url, tail = response.url, response.content

    def read_range(start, end):
        r = requests.get(url, headers={"Range": f"bytes={start}-{end-1}"}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-"):
            raise RuntimeError("Unexpected dataset byte-range response.")
        return r.content

    class RemoteZip(io.RawIOBase):
        def __init__(self):
            self.pos = 0
        def readable(self):
            return True
        def seekable(self):
            return True
        def tell(self):
            return self.pos
        def seek(self, offset, whence=0):
            self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else size + offset
            return self.pos
        def read(self, n=-1):
            n = size - self.pos if n < 0 else min(n, size - self.pos)
            if n <= 0:
                return b""
            start = self.pos
            self.pos += n
            if start >= size - len(tail):
                return tail[start - (size - len(tail)):start - (size - len(tail)) + n]
            return read_range(start, start + n)

    with zipfile.ZipFile(RemoteZip()) as archive:
        files = [i for i in archive.infolist()
                 if i.filename.startswith("crops/")
                 and i.filename.split("/")[1] in mapping
                 and Path(i.filename).suffix.lower() in (".jpg", ".jpeg", ".png")]

    def get_class(name):
        items = [i for i in files if i.filename.split("/")[1] == name]
        if not items:
            raise RuntimeError("Missing class: " + name)
        dest = crops / name
        dest.mkdir(parents=True, exist_ok=True)
        if all((dest / Path(i.filename).name).is_file() for i in items):
            return len(items)
        start = min(i.header_offset for i in items)
        end = min(size, max(i.header_offset + i.compress_size + 4096 for i in items))
        for attempt in range(3):
            try:
                block = read_range(start, end)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
        for i in items:
            pos = i.header_offset - start
            h = struct.unpack_from("<4s5H3L2H", block, pos)
            if h[0] != b"PK\x03\x04":
                raise RuntimeError("Invalid ZIP header.")
            start_data = pos + 30 + h[-2] + h[-1]
            compressed = block[start_data:start_data + i.compress_size]
            if i.compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(compressed, -15)
            elif i.compress_type == zipfile.ZIP_STORED:
                raw = compressed
            else:
                raise RuntimeError("Unsupported ZIP compression.")
            if len(raw) != i.file_size or zlib.crc32(raw) & 0xffffffff != i.CRC:
                raise RuntimeError("Failed image integrity check.")
            (dest / Path(i.filename).name).write_bytes(raw)
        print(f"{name}: {len(items)} images", flush=True)
        return len(items)

    with ThreadPoolExecutor(max_workers=8) as executor:
        count = sum(executor.map(get_class, mapping))
    done.write_text(str(count))
    print(f"Downloaded {count:,} cropped images to {crops}")
    return str(crops)


if __name__ == "__main__":
    download_crops()
