"""CLI script to generate the synthetic structured extraction dataset splits."""

from __future__ import annotations

import json
from pathlib import Path

from slm_sql_guard.extraction.synth_dataset import SyntheticDatasetGenerator


def main() -> None:
    output_dir = Path("artifacts/datasets/structured_extraction")
    generator = SyntheticDatasetGenerator(seed=42)
    split = generator.generate_dataset(samples_per_task=60)
    paths = generator.save_splits_jsonl(split, output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "files": {k: str(v) for k, v in paths.items()},
                "quality_report": split.quality_report.model_dump(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
