import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile


def validate(
        path,
        expected
):

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def load(
        root,
        which,
        download=False
):

    catalog = json.loads(Path(__file__).with_name("models.json").read_text())

    for name in which:
        model = catalog[name]
        dest = root / name

        for key, digest in model["files"].items():
            target = dest / key
            if target.is_file() and validate(target, digest):
                continue

            if target.exists() or not download:
                raise RuntimeError(
                    f"Missing or mismatched model file {target}"
                )

            dest.mkdir(exist_ok=True, parents=True)
            url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{key}"

            for suffix in ["", "?download=true", "?download=1"]:
                partial = None

                try:
                    with NamedTemporaryFile(dir=dest, delete=False) as out:
                        partial = Path(out.name)

                        with urllib.request.urlopen(
                            url + suffix, timeout=120
                        ) as response:
                            shutil.copyfileobj(
                                response,
                                out,
                                length=1 << 20,
                            )

                    if not validate(partial, digest):
                        raise RuntimeError(f"Checksum mismatch for {key}")

                    partial.rename(target)
                    break
                except (OSError, RuntimeError) as failure:
                    if partial is not None:
                        partial.unlink(missing_ok=True)

                    if suffix == "?download=1":
                        raise RuntimeError(
                            f"Failed to load {name}/{key}"
                        ) from failure

        print(
            "verified",
            name,
            model["revision"],
        )
