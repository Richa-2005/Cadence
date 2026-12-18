import shutil
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.serving_bundle import ARCHIVE, BUNDLE_PATH, ROOT, install, package


class DistributionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / ARCHIVE
        self.archive.parent.mkdir()
        shutil.copyfile(ROOT / ARCHIVE, self.archive)

    def test_repeatable_install_and_rebuild(self):
        target = install(self.root)
        private = target / 'private.sqlite3'
        private.write_bytes(b'not for distribution')
        self.assertEqual(install(self.root), target)
        self.assertEqual(package(self.root).read_bytes(), (ROOT / ARCHIVE).read_bytes())
        self.assertEqual(private.read_bytes(), b'not for distribution')

    def test_extra_member_rejected_before_install(self):
        with ZipFile(self.archive, 'a') as archive:
            archive.writestr('../unwanted', 'unexpected')
        with self.assertRaisesRegex(ValueError, 'contents'):
            install(self.root)
        self.assertFalse((self.root / BUNDLE_PATH).exists())

    def test_tampered_bundle_rejected_before_install(self):
        with ZipFile(ROOT / ARCHIVE) as source, ZipFile(self.archive, 'w') as archive:
            for name in source.namelist():
                archive.writestr(name, b'bad' if name == 'encoder.pt' else source.read(name))
        with self.assertRaisesRegex(ValueError, 'encoder.pt'):
            install(self.root)
        self.assertFalse((self.root / BUNDLE_PATH).exists())

    def test_existing_assets_never_overwritten(self):
        encoder = install(self.root) / 'encoder.pt'
        encoder.write_bytes(b'local')
        with self.assertRaisesRegex(ValueError, 'encoder.pt'):
            install(self.root)
        self.assertEqual(encoder.read_bytes(), b'local')
