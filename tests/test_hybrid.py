import sqlite3
from src.hybrid_nlu import HybridParser
from src.orchestrator import CropHealthOrchestrator
from src.confirmed_app import ConfirmedAssistant

def test_grounded_fallback():
    parser = HybridParser(lambda _: '{"crop":"mango","symptoms":["silvery streaks","black spots"]}')
    bot = CropHealthOrchestrator(parser=parser)
    result = bot.handle_turn('Tomato has silvery streaks across 2 acres')
    assert result['state']['slots']['crop'] == 'tomato'
    assert result['state']['slots']['symptoms'] == ['silvery streaks']
    assert parser.used_llm

def test_correction_preserves_state():
    parser = HybridParser(lambda _: '{"crop":"mango","symptoms":["black spots"]}')
    bot = CropHealthOrchestrator(parser=parser)
    bot.handle_turn('Tomato has brown spots across 2 acres')
    result = bot.handle_turn('Actually, the affected area is 3 acres.')
    assert result['state']['slots']['crop'] == 'tomato'
    assert result['state']['slots']['symptoms'] == ['brown spots']
    assert result['state']['slots']['affected_area_acres'] == 3

def test_invalid_area():
    bot = CropHealthOrchestrator()
    assert bot.handle_turn('Tomato with brown spots across -2 acres')['summary'] is None
    assert bot.state.slots.affected_area_acres is None

def test_malformed_model():
    parser = HybridParser(lambda _: 'not json')
    result = parser('Tomato has silvery streaks')
    assert result.slots.crop == 'tomato'
    assert parser.last_error == 'JSONDecodeError'

def test_confirm_save_once(tmp_path):
    path = tmp_path/'reports.db'
    bot = ConfirmedAssistant(path)
    assert 'Confirm' in bot.handle_turn('Tomato has brown spots across 2 acres')
    assert not path.exists()
    assert 'saved locally' in bot.handle_turn('yes')
    assert 'already saved' in bot.handle_turn('yes')
    with sqlite3.connect(path) as db:
        assert db.execute('SELECT count(*) FROM reports').fetchone()[0] == 1
