from evaluation.scoring import score_case

def test_refusal_may_cite_existing_evidence_without_becoming_wrong_answer():
    row={'answer':'【证据不足】资料只有 other-0，代码 OTHER_6532 [1]。无法确定 missing-0 的代码。',
     'sources':[{'text':'other-0'}],'expected':None,'citations':[]}
    assert score_case(row)['joint_success']

def test_extraction_requires_the_correct_citation_set():
    row={'answer':'AUDIT_123456 [2]','expected':'AUDIT_123456','citations':[1],'sources':[{},{}]}
    assert score_case(row)['target_code_present_or_refused']
    assert not score_case(row)['joint_success']
