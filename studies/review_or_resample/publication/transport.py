"""Exercise the original six tokenizers in an isolated copy of the committed tests.

This does not load weights. Only public tokenizer assets and configuration files
are needed. Never populate an acquisition directory with a partial checkpoint.
"""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from .evidence import ROOT, digest

FILES = frozenset(
    (
        "added_tokens.json",
        "chat_template.jinja",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer.model.v3",
        "tokenizer_config.json",
        "vocab.json",
    )
)
PARSERS = {"qwen": "json_tools", "mistral": "mistral"}


def download(spec, target, *, fetch):
    from huggingface_hub import hf_hub_download

    target.mkdir()
    for name in sorted(FILES.intersection(spec["inputs"])):
        file = Path(
            hf_hub_download(
                spec["repo"],
                name,
                revision=spec["revision"],
                local_files_only=not fetch,
                token=False,
            )
        )
        if digest(file) != spec["inputs"][name]:
            raise ValueError(f"Upstream asset changed for {spec['repo']} {name}")
        copyfile(file, target / name)


def serialize(name, base, dest):
    """Reproduce the metadata saved with the four original MLX exports."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if name in PARSERS:
        tokenizer.init_kwargs["tool_parser_type"] = PARSERS[name]
    tokenizer.save_pretrained(dest)
    generation = "generation_config.json"
    copyfile(base / generation, dest / generation)
    config = json.loads((base / "config.json").read_bytes())
    eos = json.loads((base / generation).read_bytes()).get("eos_token_id")
    if eos is not None:
        config["eos_token_id"] = eos
    config.pop("_name_or_path", None)
    config.pop("vision_config", None)
    # These two fields describe the tokenizer's original local companion.
    # No quantization is applied to a model in this test.
    config["quantization"] = config["quantization_config"] = {
        "group_size": 64,
        "bits": 8,
        "mode": "affine",
    }
    (dest / "config.json").write_text(json.dumps(dict(sorted(config.items())), indent=4))


def verify_assets(folder, expected):
    if not expected or set(expected) - FILES:
        raise ValueError("Unknown assets in tokenizer specification")
    for name, sha in expected.items():
        if digest(folder / name) != sha:
            raise ValueError(f"Tokenizer reproduction failed for {folder.name}/{name}")


def prepare(repo, source, fetch=False):
    from studies.review_or_resample.engine.binding import EXTRA, models, path_for

    for name, spec in models().items():
        target = repo / path_for(name).relative_to(ROOT)
        target.mkdir(parents=True)
        expected = spec["tokenizer"]
        if not expected or set(expected) - FILES:
            raise ValueError("Unknown tokenizer files")
        download(spec, source / name, fetch=fetch)
        if name in EXTRA:
            for file in expected:
                copyfile(source / name / file, target / file)
        else:
            serialize(name, source / name, target)
        verify_assets(target, expected)
        print(f"{name} matched {len(expected)} frozen files", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", help="Fetch missing public assets from the Hub")
    p.add_argument("--all", action="store_true", help="Run the whole two-study test suite")
    args = p.parse_args()
    with TemporaryDirectory(prefix="review-tests-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        subprocess.run(
            ["git", "clone", "--quiet", "--local", "--no-hardlinks", str(ROOT), str(repo)],
            check=True,
        )
        prepare(repo, root, args.fetch)
        targets = (
            [
                "studies/review_or_resample/tests",
                "studies/review_value/tests",
                "studies/review_or_resample/publication",
            ]
            if args.all
            else ["studies/review_or_resample/tests/test_acquisition.py::test_transport"]
        )
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH="")
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", *targets],
            check=True,
            cwd=repo,
            env=env,
        )


if __name__ == "__main__":
    main()
