import pytest
import torch

from algorithm.causal_history_predictor import CausalHistoryPredictor
from algorithm.incontext_transformer import ICTConfig


@pytest.mark.parametrize("kind,layers", [("gru",1), ("lstm",1), ("tcn",7)])
def test_readout_is_strictly_causal_and_query_cache_agrees(kind,layers):
    torch.manual_seed(19)
    cfg=ICTConfig(d_model=8,n_layers=layers,n_heads=1,d_ff=16)
    model=CausalHistoryPredictor(cfg,kind).eval()
    xs=torch.randn(2,9,11)
    ys=torch.randn(2,9,4)
    query=torch.randn(2,11,requires_grad=True)
    pred,prefix=model(xs,ys,query)
    for n in (0,3,8):
        short,_=model(xs[:,:n],ys[:,:n],xs[:,n])
        torch.testing.assert_close(short,prefix[:,n],atol=2e-6,rtol=2e-5)
    cached=model.predict_with_context(model.encode_context(xs,ys),query)
    torch.testing.assert_close(cached,pred)
    torch.testing.assert_close(torch.autograd.grad(pred.sum(),query)[0],torch.autograd.grad(cached.sum(),query)[0])
    empty,_=model(xs[:,:0],ys[:,:0],query)
    assert torch.isfinite(empty).all()
