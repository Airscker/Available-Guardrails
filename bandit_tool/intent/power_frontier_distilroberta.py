"""Run the frozen real-data frontier protocol on DistilRoBERTa traces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bandit_tool.intent import power_frontier as experiment
from bandit_tool import paths


TRACE_ROOT = paths.MODELS / "distilroberta" / "traces"
OUTPUT_ROOT = paths.RESULTS / "power_frontier_real_distilroberta"


def run(workers=15):
    experiment.ARCHITECTURES = {"distilroberta": TRACE_ROOT}
    experiment.DEFAULT_OUTPUT_ROOT = OUTPUT_ROOT
    experiment.run(OUTPUT_ROOT, workers)

    # The base runner contains the experiment logic. Record this thin wrapper too,
    # before the manifest becomes a canonical artifact.
    manifest_path = OUTPUT_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_sha256"]["architecture_wrapper"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    run()
