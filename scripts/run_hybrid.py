import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from ranking.hybrid.weights import load
from scripts.run_ranking import digest


ROOT = Path(__file__).resolve().parents[1]

CHOICES = (
    "plain",
    "projection",
    "direct",
    "both",
    "projected",
    "buyer",
    "buyer9",
    "price_close",
    "spread",
)


def run(args):

    started = perf_counter()
    data = args.data.resolve()
    files = ["train.csv.gz"]
    if args.stage == "pack":
        files.extend(
            ["test.csv.gz", "sample_submission.csv", "pack_submission.py"]
        )

    hashes = {
        name: digest(data / name)
        for name in files
    }

    args.output.mkdir(exist_ok=True, parents=True)

    folder = Path(
        mkdtemp(dir=args.output, prefix=f"hybrid-{args.stage}-{args.model}-")
    ).resolve()

    print(folder, flush=True)
    if args.model != "plain":
        weights = args.models.resolve()

        load(
            weights,
            ["e5", "modern"],
            download=args.download,
        )

        (folder / "models").symlink_to(weights, target_is_directory=True)

    env = dict(os.environ)

    env.update(
        PYTHONPATH=str(ROOT),
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )

    env.pop("PYTHONOPTIMIZE", None)
    times = {}

    def invoke(
            module,
            *params
    ):

        begin = perf_counter()

        subprocess.run(
            [sys.executable, "-u", "-m", "ranking.hybrid." + module, *params],
            cwd=folder,
            env=env,
            check=True,
        )

        times[module] = perf_counter() - begin

    invoke(
        "source",
        data,
        args.stage,
    )

    invoke("relative")
    invoke("lexical")
    invoke("context")
    needs_price = args.model in ("price_close", "spread")
    base_model = "buyer9" if needs_price else args.model
    if base_model in ("buyer", "buyer9"):
        invoke("buyer")

    if args.model != "plain":
        invoke("semantic")
        if args.model != "direct":
            invoke("projection", args.stage)

        invoke("cross")

    invoke(
        "fit",
        args.stage,
        base_model,
    )

    if needs_price:
        invoke(
            "close",
            args.stage,
            "buyer9.npy",
            "close.npy",
        )

        invoke("price", args.stage)

    if args.model == "spread":
        invoke("spread", args.stage)

    invoke(
        "finish",
        data,
        args.stage,
        args.model,
    )

    if any(
        digest(data / name) != checksum
        for name, checksum in hashes.items()
    ):
        raise ValueError("Input files changed during the run")

    sources = [
        *(ROOT / "ranking").rglob("*.py"),
        ROOT / "scripts/run_hybrid.py",
        ROOT / "scripts/run_ranking.py",
        ROOT / "ranking/hybrid/models.json",
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]

    report = {
        "stage": args.stage,
        "choice": args.model,
        "inputs": hashes,
        "sources": {
            str(path.relative_to(ROOT)): digest(path)
            for path in sources
        },
        "seconds": times,
        "total": perf_counter() - started,
        "peak_child_mib": resource.getrusage(
            resource.RUSAGE_CHILDREN
        ).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
    }

    (folder / "run.json").write_text(json.dumps(report, indent=2))
    print(folder / "result")

    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["early", "tune", "control", "pack"])

    parser.add_argument(
        "--model",
        choices=CHOICES,
        default="buyer",
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs"),
    )

    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
    )

    parser.add_argument("--download", action="store_true")
    run(parser.parse_args())
