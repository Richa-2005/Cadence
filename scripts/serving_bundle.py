"""Install the pinned demo bundle, or package verified assets for distribution."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from src.inference.bundle import BUNDLE_PATH, VERSION, load_bundle

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path('release') / f'cadence-serving-{VERSION}.zip'
FILES = ('manifest.json', 'encoder.pt', 'normalizer.json', 'thresholds.json')


def package(root: Path):
    source = root / BUNDLE_PATH
    load_bundle(source)
    archive = root / ARCHIVE
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Fixed timestamps, order and uncompressed storage make rebuilds byte-identical.
    with TemporaryDirectory(dir=archive.parent) as temp:
        staged = Path(temp) / archive.name
        with ZipFile(staged, 'w') as output:
            for name in FILES:
                output.writestr(ZipInfo(name), (source / name).read_bytes())
        staged.replace(archive)
    return archive


def install(root: Path):
    target = root / BUNDLE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / VERSION
        staged.mkdir()
        with ZipFile(root / ARCHIVE) as archive:
            if sorted(archive.namelist()) != sorted(FILES):
                raise ValueError('Unexpected serving archive contents')
            for name in FILES:
                if archive.getinfo(name).file_size > 1024 * 1024:
                    raise ValueError(f'Oversized serving file: {name}')
                (staged / name).write_bytes(archive.read(name))
        # The loader checks the source-pinned manifest and all hashes before torch.load.
        load_bundle(staged)
        if target.exists():
            load_bundle(target)
        else:
            staged.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('install', 'package'))
    args = parser.parse_args()
    print(package(ROOT) if args.action == 'package' else install(ROOT))
