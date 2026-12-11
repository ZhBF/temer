import unittest
from pathlib import Path

from temer.data.episodes import EpisodeArchive, TransitionDataset

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "mpe2"


@unittest.skipUnless(DATA_ROOT.is_dir() and any(DATA_ROOT.glob("*.npz")), "demonstration files not downloaded (see data/README.md)")
class DemonstrationTest(unittest.TestCase):
    def test_files_load_and_form_transitions(self):
        for path in sorted(DATA_ROOT.glob("*.npz")):
            archive = EpisodeArchive.load(path)
            self.assertEqual(len(archive.episodes), 500)
            dataset = TransitionDataset(archive)
            self.assertEqual(len(dataset), sum(episode.length + int(episode.terminated[-1]) for episode in archive.episodes))
            sample = dataset[0]
            self.assertEqual(set(sample), {
                "state_entities", "state_entity_types", "state_entity_mask",
                "next_state_entities", "next_state_entity_types", "next_state_entity_mask",
                "is_absorbing", "next_is_absorbing",
            })


if __name__ == "__main__":
    unittest.main()
