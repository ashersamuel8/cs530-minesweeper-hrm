"""Package training code (with the main agent code in agent_code/) and frozen release; omit historical checkpoints/runs."""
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
    agent=ROOT.parent/"3_code_and_results"/"code"         # the main agent code, imported via code/agent_code.py
    agent_files=[agent/n for n in ("minesweeper_rm.py","models_common.py","trm.py","prop.py","ff.py")]
    guessing=ROOT.parent/"3_code_and_results"/"learned_guessing"   # used by code/play_value_masked.py
    guessing_files=[guessing/n for n in ("exact_fast.py","make_data.py","learned_guessing.py","results/heads.pt",
                                         "results/results.json")]
    with tarfile.open(out,"w:gz") as archive:
        for path in sorted(files):
            archive.add(path,arcname=str(Path("minesweeper_masked")/path.relative_to(ROOT)),recursive=False)
        for path in agent_files:
            archive.add(path,arcname=str(Path("minesweeper_masked")/"agent_code"/path.name),recursive=False)
        for path in guessing_files:
            archive.add(path,arcname=str(Path("minesweeper_masked")/"learned_guessing"/path.relative_to(guessing)),
                        recursive=False)
    digest=hashlib.sha256(out.read_bytes()).hexdigest()
    Path(str(out)+".sha256").write_text(f"{digest}  {out.name}\n")
    print(f"{out}: {out.stat().st_size/1024**2:.1f} MiB, sha256={digest}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    package(parser.parse_args().out)
