"""Package training code and frozen release; omit historical checkpoints/runs."""
import argparse
import hashlib
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[2]


def package(out):
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    files=[]
    for relative in ("code","results/08_generalization_v1"):
        for path in (ROOT/relative).rglob("*"):
            if (path.is_file() and "__pycache__" not in path.parts and "build_masked" not in path.parts
                and not path.name.startswith(".DS_Store")):
                files.append(path)
    files.append(ROOT/"third_party/PGMS-CSPStrategy.tar.gz")
    with tarfile.open(out,"w:gz") as archive:
        for path in sorted(files):
            archive.add(path,arcname=str(Path("minesweeper_masked")/path.relative_to(ROOT)),recursive=False)
    digest=hashlib.sha256(out.read_bytes()).hexdigest()
    Path(str(out)+".sha256").write_text(f"{digest}  {out.name}\n")
    print(f"{out}: {out.stat().st_size/1024**2:.1f} MiB, sha256={digest}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    package(parser.parse_args().out)
