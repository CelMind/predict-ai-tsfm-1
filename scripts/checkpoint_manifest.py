"""Maintainer tool: describe a checkpoint with a manifest and pin it in the release record.

``create`` writes ``manifest.json`` into an exported checkpoint directory. The values that
describe the model (limits, quantile levels, runtime) come from a JSON file that the
maintainer fills in from the checkpoint's configuration and the release tests; this script
adds the size and SHA-256 digest of every file and validates the result.

``pin`` copies a verified manifest into ``src/predictai_tsfm/release.json`` so that this
version of the package recognises and trusts exactly that set of weights.

    python scripts/checkpoint_manifest.py create --checkpoint DIR --revision REV \
        --implementation ID --description description.json
    python scripts/checkpoint_manifest.py pin --checkpoint DIR --default

``description.json`` holds the ``spec`` and ``runtime`` objects of the manifest (see
docs/model-access.md) and, optionally, ``metadata``. Nothing here downloads or uploads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from predictai_tsfm._implementations import available_implementations
from predictai_tsfm.checkpoint import file_record, read_manifest, verify_files
from predictai_tsfm.errors import TSFMError
from predictai_tsfm.manifest import MANIFEST_FILENAME, MANIFEST_VERSION, Manifest, ReleaseRecord

REPO = Path(__file__).resolve().parents[1]
RELEASE_RECORD = REPO / "src" / "predictai_tsfm" / "release.json"


def create(args: argparse.Namespace) -> int:
    directory: Path = args.checkpoint
    description = json.loads(args.description.read_text(encoding="utf-8"))
    unknown = set(description) - {"spec", "runtime", "metadata"}
    if unknown or not {"spec", "runtime"} <= set(description):
        print(
            "error: the description must hold 'spec' and 'runtime' (and optionally "
            f"'metadata'); unexpected keys: {sorted(unknown)}",
            file=sys.stderr,
        )
        return 2
    files = sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name != MANIFEST_FILENAME
    )
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "model_id": args.model_id,
        "revision": args.revision,
        "implementation": args.implementation,
        "config_file": args.config_file,
        "weights_file": args.weights_file,
        "files": {
            name: {"sha256": record.sha256, "size": record.size}
            for name in files
            for record in [file_record(directory / name)]
        },
        "spec": description["spec"],
        "runtime": description["runtime"],
        "metadata": description.get("metadata", {}),
    }
    validated = Manifest.from_dict(manifest, where="new manifest")
    target = directory / MANIFEST_FILENAME
    target.write_text(json.dumps(validated.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
    print(f"revision {validated.revision}, {len(files)} files, digest {validated.digest}")
    return 0


def pin(args: argparse.Namespace) -> int:
    directory: Path = args.checkpoint
    manifest = read_manifest(directory)
    verify_files(directory, manifest)
    if manifest.implementation not in available_implementations():
        print(
            f"error: implementation {manifest.implementation!r} is not part of this package "
            f"(available: {list(available_implementations()) or 'none'}). Add the "
            "implementation before pinning a checkpoint that needs it.",
            file=sys.stderr,
        )
        return 1
    record_path: Path = args.release_record
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["revisions"][manifest.revision] = manifest.to_dict()
    record["status"] = "released"
    if args.default or record["default_revision"] is None:
        record["default_revision"] = manifest.revision
    ReleaseRecord.from_dict(record)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"pinned revision {manifest.revision} (digest {manifest.digest}) in {record_path}")
    print("next: python scripts/sync_docs.py, then run the release tests (docs/releasing.md)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    make = commands.add_parser("create", help="write manifest.json into a checkpoint directory")
    make.add_argument("--checkpoint", required=True, type=Path, metavar="DIR")
    make.add_argument("--revision", required=True, help="immutable identifier of these weights")
    make.add_argument("--implementation", required=True, help="implementation the weights need")
    make.add_argument("--description", required=True, type=Path, metavar="JSON")
    make.add_argument("--model-id", default="tsfm-1")
    make.add_argument("--config-file", default="config.json")
    make.add_argument("--weights-file", default="model.safetensors")
    make.set_defaults(run=create)

    add = commands.add_parser("pin", help="record a verified checkpoint in release.json")
    add.add_argument("--checkpoint", required=True, type=Path, metavar="DIR")
    add.add_argument("--default", action="store_true", help="make it the default revision")
    add.add_argument("--release-record", default=RELEASE_RECORD, type=Path, metavar="JSON")
    add.set_defaults(run=pin)

    args = parser.parse_args(argv)
    if not args.checkpoint.is_dir():
        parser.error(f"{args.checkpoint} is not a directory")
    try:
        return int(args.run(args))
    except TSFMError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
