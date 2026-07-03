"""End-to-end coverage for the en-US WordNet intent definitions.

A MiniCroft loads the real skill plugin, so the assertions exercise the same
resource loading and intent registration path used at runtime. Utterance
matching is checked against the trained Padacioso container the skill registers
its ``search_wordnet.intent`` samples into, which yields the intent name and the
extracted ``{word}`` slot deterministically.

The whole scenario lives in a single test so exactly one MiniCroft is booted:
concurrent MiniCroft instances share the on-disk GUI resource cache and would
race while syncing it.
"""
from unittest import TestCase

from ovoscope import get_minicroft

SKILL_ID = "ovos-skill-wordnet.openvoiceos"
INTENT = f"{SKILL_ID}:search_wordnet.intent"
LANG = "en-US"


class TestWordnetIntents(TestCase):

    @classmethod
    def setUpClass(cls):
        cls.minicroft = get_minicroft([SKILL_ID])
        cls.container = cls.minicroft.intents.pipeline_plugins[
            "ovos-padacioso-pipeline-plugin"
        ].containers[LANG]

    @classmethod
    def tearDownClass(cls):
        if cls.minicroft:
            cls.minicroft.stop()

    def test_en_us_wordnet_intents(self):
        self.assertIn(SKILL_ID, self.minicroft.plugin_skills)
        self.assertIn(INTENT, self.container.intent_samples)

        # every en-US sample template routes to search_wordnet.intent and
        # extracts the queried term into the {word} slot deterministically.
        cases = {
            "ask word net about computer": "computer",
            "ask wordnet about computer": "computer",
            "search word net for python": "python",
            "search wordnet for python": "python",
            "what does word net say about gravity": "gravity",
            "what does wordnet say about gravity": "gravity",
        }
        for utterance, word in cases.items():
            match = self.container.calc_intent(utterance)
            self.assertEqual(match["name"], INTENT, utterance)
            self.assertEqual(match["entities"]["word"], word, utterance)
