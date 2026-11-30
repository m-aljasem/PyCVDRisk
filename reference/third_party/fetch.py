"""Download the third-party implementations listed in sources.yaml into a new, empty directory and check them.

Nothing is vendored in this repository. Registry artefacts (npm, PyPI) must match `sha256`; GitHub archives are
made on request and may change byte for byte, so for them a changed checksum is reported and the archive's top
directory must name the pinned commit. Each artefact is unpacked into DEST/<id>/.

Run: python3 -I reference/third_party/fetch.py /path/to/new/empty/dir
"""

import hashlib
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

HERE = Path(__file__).parent
UA = {"User-Agent": "reference-checker/1.0"}
EXTRA = [  # dependencies, not implementations: (id, url, sha256)
    ("zod", "https://registry.npmjs.org/zod/-/zod-3.23.8.tgz",
     "461cea3c57c75a4ee97bf678e9e4669d963fc57c6ecec93a858aba11ca709e19"),
]


def download(url, dest):
    if url.startswith("https://api.github.com/"):
        with dest.open("wb") as f:
            subprocess.run(["gh", "api", url.removeprefix("https://api.github.com/")], stdout=f, check=True)
    else:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
            dest.write_bytes(r.read())
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def unpack(archive, into):
    into.mkdir()
    if archive.suffix == ".whl":
        zipfile.ZipFile(archive).extractall(into)
    else:
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")


def main(dest):
    assert dest.is_dir() and not any(dest.iterdir()), "give a new, empty directory"
    src = yaml.safe_load((HERE / "sources.yaml").read_text())
    jobs = [(s["id"], s["url"], s["sha256"], s.get("version")) for s in src if s["run"]]
    jobs += [(s["id"] + "_wheel", s["wheel_url"], s["wheel_sha256"], None) for s in src if s.get("wheel_url")]
    jobs += [(i, u, h, None) for i, u, h in EXTRA]
    for ident, url, sha, version in jobs:
        archive = dest / (ident + (".whl" if url.endswith(".whl") else ".tar.gz"))
        got = download(url, archive)
        unpack(archive, dest / ident)
        if got != sha:
            top = [p.name for p in (dest / ident).iterdir()]
            assert "github.com" in url and version and any(version[:7] in t for t in top), \
                f"{ident}: checksum {got} != {sha}"
            print(f"{ident}: archive checksum changed ({got}); commit {version[:7]} confirmed from its directory")
        else:
            print(f"{ident}: ok")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
