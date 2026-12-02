from deploy import model_control

class Response:
    status_code=200
    def json(self):
        return {'data':[{'id':'Qwen/Qwen3.5-9B','max_model_len':8192}]}

def test_model_readiness_validates_model_identity_and_context(monkeypatch):
    monkeypatch.setattr(model_control.httpx,'get',lambda *a,**k:Response())
    assert model_control.ready('Qwen/Qwen3.5-9B',8192)
    assert not model_control.ready('cybersec-adapter',8192)
    assert not model_control.ready('Qwen/Qwen3.5-9B',34816)
