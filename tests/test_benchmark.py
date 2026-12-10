from benchmark_models import score, summarize

def test_score_requires_correct_priority_and_slots():
    slots=dict(crop='tomato',symptoms=['holes'],affected_area_acres=2,field_location=None,onset_days=None)
    s=dict(expected_final_slots=slots,expect_summary=True,expected_priority='medium')
    out=dict(state={'slots':slots.copy()},summary={'triage_priority':'medium'})
    assert score(out,s)['passed']
    out['summary']['triage_priority']='high'
    assert not score(out,s)['passed']
    out['state']['slots']['symptoms']=['wrong']
    assert not score(out,s)['symptoms_exact']
