from src.hybrid_nlu import HybridParser
from src.confirmed_app import ConfirmedAssistant

def test_negated_fallback():
    p = HybridParser(lambda _: '{"crop":"rice","symptoms":["yellowing","leaf spots"]}')
    assert p('Rice has no yellowing and no leaf spots across 2 acres').slots.symptoms == []

def test_generic_crop():
    p = HybridParser(lambda _: '{"crop":"field","symptoms":["leaf curl"]}')
    assert p('I noticed leaf curl in my field').slots.crop is None

def test_invalid_correction_blocks_save(tmp_path):
    b = ConfirmedAssistant(tmp_path/'db')
    b.handle_turn('Tomato with brown spots across 2 acres')
    assert 'invalid' in b.handle_turn('Actually -5 acres').lower()
    assert 'No report' in b.handle_turn('yes')
    assert 'Confirm' in b.handle_turn('3 acres')
    assert 'saved locally' in b.handle_turn('yes')
