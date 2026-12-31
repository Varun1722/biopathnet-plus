"""Write portable checksums and a deterministic archive without caches or training outputs."""
import argparse
import gzip
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "gpu_kit"


def files():
    for p in sorted(KIT.rglob("*")):
        rel = p.relative_to(KIT)
        if p.is_file() and not any(s.startswith(".") or s in ("experiments", "__pycache__") for s in rel.parts):
            if rel.name != "SHA256SUMS":
                yield p


def archive(paths, output):
    with output.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6) as gz:
        with tarfile.open(mode="w|", fileobj=gz) as tar:
            for p in paths:
                info = tar.gettarinfo(str(p), str(p.relative_to(ROOT)))
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if p.suffix == ".sh" else 0o644
                with p.open("rb") as f:
                    tar.addfile(info, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    paths = list(files())
    manifest = KIT / "SHA256SUMS"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(KIT)}\n" for p in paths))
    paths.append(manifest)
    if args.overlay:
        archive([p for p in paths if "data" not in p.relative_to(KIT).parts or p.name == "validation_filters.tsv"], args.overlay)
    else:
        if not (ROOT / "gpu_kit_v0.1-r3.tar.gz").exists() and (ROOT / "gpu_kit.tar.gz").exists():
            raise ValueError("archive the previous kit before replacing it")
        temp = ROOT / "gpu_kit.tar.gz.tmp"
        archive(paths, temp)
        out = ROOT / "gpu_kit.tar.gz"
        temp.replace(out)
        (ROOT / "gpu_kit.tar.gz.sha256").write_text(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}\n")
    print(len(paths), "files", hashlib.sha256(manifest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
