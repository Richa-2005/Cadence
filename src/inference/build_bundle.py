"""Package the original local research exports once, outside API startup."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from src.api.decision_policy import load_aalto_decision_policy
from src.inference.bundle import BUNDLE_PATH, CONFIG, VERSION, load_bundle
from src.inference.service import fingerprint


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def build_bundle(root: Path) -> Path:
    assets = root / 'artifacts/v1'
    research = root / 'artifacts/v2'
    destination = root / BUNDLE_PATH
    policies = {str(n): load_aalto_decision_policy(assets, research, attempts=n)
                for n in (1, 2)}
    model = json.loads((assets / 'manifest.json').read_text())['models']['123']['file']
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / VERSION
        stage.mkdir()
        copyfile(assets / model, stage / 'encoder.pt')
        copyfile(assets / 'normalizer.json', stage / 'normalizer.json')
        write_json(stage / 'thresholds.json', policies)
        write_json(stage / 'manifest.json', {
            'version': VERSION, 'config': CONFIG,
            'files': {file.name: fingerprint(file) for file in stage.iterdir()},
        })
        load_bundle(stage)
        if destination.exists():
            load_bundle(destination)
        else:
            stage.rename(destination)
    return destination


if __name__ == '__main__':
    print(build_bundle(Path(__file__).resolve().parents[2]))
