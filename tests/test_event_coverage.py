"""Check the event coverage export using synthetic trial identifiers."""

import unittest

import pandas as pd

from reproduce import event_coverage


class EventCoverage(unittest.TestCase):
    def setUp(self):
        self.trials = pd.DataFrame(
            [
                ("01", "1", 1, "a.jpg"),
                ("01", "2", 1, "b.jpg"),
                ("02", "1", 1, "b.jpg"),
                ("02", "1", 2, "a.jpg"),
            ],
            columns=["participant", "session", "trial_number", "scene"],
        )

    def test_counts_include_missing_events_and_respect_session_and_observer(self):
        table = event_coverage(
            self.trials, self.trials.iloc[[1, 0, 0]], self.trials.iloc[[2, 0]]
        )
        self.assertEqual(table.participant_id.tolist(), ["sub-01"] * 2 + ["sub-02"] * 2)
        self.assertEqual(table.bids_trial_number.tolist(), [1, 1, 1, 2])
        self.assertEqual(table.fixations.tolist(), [2, 1, 0, 0])
        self.assertEqual(table.saccades.tolist(), [1, 0, 1, 0])

    def test_unmatched_events_are_not_silently_dropped(self):
        with self.assertRaisesRegex(ValueError, "outside the retained trial index"):
            event_coverage(self.trials.iloc[:3], self.trials, self.trials.iloc[:0])
