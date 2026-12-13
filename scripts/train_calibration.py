"""Train the audio -> descriptor calibration models and print their accuracy."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from soundmatch.calibration import train  # noqa: E402
from soundmatch.catalog import load_catalog  # noqa: E402

print(json.dumps(train(load_catalog()), indent=2))
