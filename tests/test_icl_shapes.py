import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_transformer_forward_shapes():
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    cfg = ICTConfig(dim_x=11, dim_y=4, d_model=32, n_layers=2, n_heads=2, max_pairs=16)
    model = InContextTransformer(cfg)
    B, N = 3, 8
    xs = torch.randn(B, N, 11)
    ys = torch.randn(B, N, 4)
    xq = torch.randn(B, 11)
    yq, ctx = model(xs, ys, xq)
    assert yq.shape == (B, 4) and ctx.shape == (B, N, 4)


@pytest.mark.parametrize("n_pairs", [0, 5])
def test_frozen_context_cache_matches_regular_forward(n_pairs):
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(17)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        dropout=0.1,
        max_pairs=8,
    )
    model = InContextTransformer(cfg).eval()
    state_keys = tuple(model.state_dict())
    xs = torch.randn(3, n_pairs, 11)
    ys = torch.randn(3, n_pairs, 4)
    xq = torch.randn(3, 11)

    with torch.no_grad():
        expected, _ = model(xs, ys, xq)
        cache = model.encode_context(xs, ys)
        actual = model.predict_with_context(cache, xq)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    full_jacobian = torch.autograd.functional.jacobian(
        lambda query: model(xs, ys, query)[0],
        xq,
    )
    cached_jacobian = torch.autograd.functional.jacobian(
        lambda query: model.predict_with_context(cache, query),
        xq,
    )
    torch.testing.assert_close(
        cached_jacobian,
        full_jacobian,
        rtol=2e-5,
        atol=2e-7,
    )
    assert tuple(model.state_dict()) == state_keys


def test_surrogate_context_cache_reuses_then_invalidates_on_update():
    from algorithm.icl_surrogate import ICLSurrogate
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(23)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_pairs=4,
    )
    surrogate = ICLSurrogate(InContextTransformer(cfg), n_context=4)
    x = np.array([0.05, 1e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])

    surrogate.predict(x, u, d)
    empty_cache = surrogate._context_cache
    assert empty_cache is not None and empty_cache.n_pairs == 0
    surrogate.predict(x, u, d)
    assert surrogate._context_cache is empty_cache

    surrogate.update_context(x, u, d, x)
    assert surrogate._context_cache is None
    cached_prediction = surrogate.predict(x, u, d)
    updated_cache = surrogate._context_cache
    assert updated_cache is not None and updated_cache is not empty_cache
    assert updated_cache.n_pairs == 1

    xs, ys = surrogate._context_tensors()
    query = torch.tensor(
        ((surrogate.regressor(x, u, d) - surrogate.x_center) / surrogate.x_scale)[
            None
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        expected, _ = surrogate.model(xs, ys, query)
    np.testing.assert_allclose(
        cached_prediction,
        expected.squeeze(0).numpy(),
        rtol=1e-6,
        atol=1e-7,
    )

    surrogate.clear_context()
    assert surrogate._context_cache is None
    assert not surrogate.buf_xi and not surrogate.buf_eta


def test_zero_context_update_is_a_true_noop_and_preserves_empty_cache():
    from algorithm.icl_surrogate import ICLSurrogate
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(29)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_pairs=4,
    )
    surrogate = ICLSurrogate(InContextTransformer(cfg), n_context=0)
    x = np.array([0.05, 1e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])

    surrogate.predict(x, u, d)
    empty_cache = surrogate._context_cache
    assert empty_cache is not None and empty_cache.n_pairs == 0

    surrogate.update_context(x, u, d, x + 1.0)

    assert surrogate._context_cache is empty_cache
    assert not surrogate.buf_xi and not surrogate.buf_eta


class _AffineNominal:
    def __init__(self):
        self.A = np.array(
            [
                [0.95, 0.01, 0.00, 0.00],
                [0.00, 0.90, 0.02, 0.00],
                [0.00, 0.00, 0.92, 0.03],
                [0.01, 0.00, 0.00, 0.93],
            ]
        )
        self.B = np.arange(12, dtype=float).reshape(4, 3) * 1e-3
        self.E = np.arange(16, dtype=float).reshape(4, 4) * 2e-4
        self.offset = np.array([1e-3, 2e-4, 0.1, 5e-5])

    def predict(self, x, u, d):
        return self.A @ x + self.B @ u + self.E @ d + self.offset

    def linearize(self, x, u, d):
        return self.A.copy(), self.B.copy(), self.E.copy(), self.offset.copy()


def _affine_value(linearization, x, u, d):
    A, B, E, c = linearization
    return A @ x + B @ u + E @ d + c


def _affine_batch_values(linearization, xs, us, ds):
    A, B, E, c = linearization
    return (
        np.einsum("nij,nj->ni", A, xs)
        + np.einsum("nij,nj->ni", B, us)
        + np.einsum("nij,nj->ni", E, ds)
        + c
    )


def test_context_component_modes_decouple_values_and_jacobians():
    from algorithm.icl_surrogate import ICLSurrogate
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(37)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=24,
        n_layers=2,
        n_heads=2,
        d_ff=48,
        max_pairs=4,
    )
    nominal = _AffineNominal()
    surrogate = ICLSurrogate(
        InContextTransformer(cfg),
        n_context=4,
        target_representation="physics_residual_v1",
        base_linearizer=nominal,
    )
    x = np.array([0.05, 1e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])
    xs = np.stack([x, x + np.array([0.002, 1e-4, 0.3, 2e-4])])
    us = np.stack([u, u + np.array([0.05, -0.1, 2.0])])
    ds = np.stack([d, d + np.array([20.0, 2e-5, 1.0, 3e-4])])

    empty_predictions = np.stack(
        [surrogate.predict(x_i, u_i, d_i) for x_i, u_i, d_i in zip(xs, us, ds)]
    )
    empty_single = surrogate.linearize(x, u, d)
    empty_batch = surrogate.linearize_batch(xs, us, ds)

    residual = np.array([0.03, -0.002, 0.8, 0.004])
    for idx in range(4):
        x_i = x + idx * np.array([0.001, 1e-4, 0.2, 1e-4])
        u_i = u + idx * np.array([0.02, -0.03, 1.0])
        d_i = d + idx * np.array([5.0, 1e-5, 0.2, 1e-4])
        surrogate.update_context(
            x_i,
            u_i,
            d_i,
            nominal.predict(x_i, u_i, d_i) + (idx + 1) * residual,
        )

    surrogate.context_component_mode = "full"
    full_predictions = np.stack(
        [surrogate.predict(x_i, u_i, d_i) for x_i, u_i, d_i in zip(xs, us, ds)]
    )
    full_single = surrogate.linearize(x, u, d)
    full_batch = surrogate.linearize_batch(xs, us, ds)
    assert np.linalg.norm(full_predictions - empty_predictions) > 1e-7
    assert np.linalg.norm(full_batch[1] - empty_batch[1]) > 1e-9

    surrogate.context_component_mode = "offset_only"
    offset_predictions = np.stack(
        [surrogate.predict(x_i, u_i, d_i) for x_i, u_i, d_i in zip(xs, us, ds)]
    )
    offset_single = surrogate.linearize(x, u, d)
    offset_batch = surrogate.linearize_batch(xs, us, ds)
    np.testing.assert_allclose(offset_predictions, full_predictions, rtol=2e-6, atol=2e-7)
    for got, wanted in zip(offset_single[:3], empty_single[:3]):
        np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-7)
    for got, wanted in zip(offset_batch[:3], empty_batch[:3]):
        np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(
        _affine_value(offset_single, x, u, d), full_predictions[0], rtol=2e-6, atol=2e-7
    )
    np.testing.assert_allclose(
        _affine_batch_values(offset_batch, xs, us, ds),
        full_predictions,
        rtol=2e-6,
        atol=2e-7,
    )

    surrogate.context_component_mode = "jacobian_only"
    jacobian_predictions = np.stack(
        [surrogate.predict(x_i, u_i, d_i) for x_i, u_i, d_i in zip(xs, us, ds)]
    )
    jacobian_single = surrogate.linearize(x, u, d)
    jacobian_batch = surrogate.linearize_batch(xs, us, ds)
    np.testing.assert_allclose(
        jacobian_predictions, empty_predictions, rtol=2e-6, atol=2e-7
    )
    for got, wanted in zip(jacobian_single[:3], full_single[:3]):
        np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-7)
    for got, wanted in zip(jacobian_batch[:3], full_batch[:3]):
        np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-7)
    np.testing.assert_allclose(
        _affine_value(jacobian_single, x, u, d),
        empty_predictions[0],
        rtol=2e-6,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        _affine_batch_values(jacobian_batch, xs, us, ds),
        empty_predictions,
        rtol=2e-6,
        atol=2e-7,
    )


def test_full_mode_is_default_and_zero_context_ignores_component_mode():
    from algorithm.icl_surrogate import ICLSurrogate
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(41)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_pairs=4,
    )
    model = InContextTransformer(cfg)
    state = model.state_dict()
    x = np.array([0.05, 1e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])

    full_outputs = []
    for explicit in (False, True):
        clone = InContextTransformer(cfg)
        clone.load_state_dict(state)
        kwargs = {"context_component_mode": "full"} if explicit else {}
        surrogate = ICLSurrogate(clone, n_context=4, **kwargs)
        for idx in range(4):
            surrogate.update_context(x, u, d, x + (idx + 1) * 1e-3)
        full_outputs.append(
            (
                surrogate.predict(x, u, d),
                surrogate.linearize(x, u, d),
                surrogate.linearize_batch(
                    np.stack([x, x + 1e-3]),
                    np.stack([u, u + 1e-2]),
                    np.stack([d, d + 1e-3]),
                ),
            )
        )
    np.testing.assert_allclose(full_outputs[0][0], full_outputs[1][0])
    for implicit, explicit in zip(full_outputs[0][1], full_outputs[1][1]):
        np.testing.assert_allclose(implicit, explicit, rtol=2e-6, atol=2e-7)
    for implicit, explicit in zip(full_outputs[0][2], full_outputs[1][2]):
        np.testing.assert_allclose(implicit, explicit, rtol=2e-6, atol=2e-7)

    outputs = {}
    for mode in ("full", "offset_only", "jacobian_only"):
        clone = InContextTransformer(cfg)
        clone.load_state_dict(state)
        kwargs = {} if mode == "full" else {"context_component_mode": mode}
        surrogate = ICLSurrogate(clone, n_context=0, **kwargs)
        outputs[mode] = (surrogate.predict(x, u, d), surrogate.linearize(x, u, d))
        assert surrogate.context_component_mode == mode

    for mode in ("offset_only", "jacobian_only"):
        np.testing.assert_allclose(outputs[mode][0], outputs["full"][0])
        for got, wanted in zip(outputs[mode][1], outputs["full"][1]):
            np.testing.assert_allclose(got, wanted, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize(
    "target_representation",
    ["next_state_v0", "state_delta_v1", "physics_residual_v1"],
)
def test_batched_linearization_reuses_jacobian_outputs_without_changing_contract(
    target_representation,
):
    from algorithm.icl_surrogate import ICLSurrogate
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig

    torch.manual_seed(31)
    rng = np.random.default_rng(31)
    cfg = ICTConfig(
        dim_x=11,
        dim_y=4,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_pairs=4,
    )
    nominal = _AffineNominal() if target_representation == "physics_residual_v1" else None
    surrogate = ICLSurrogate(
        InContextTransformer(cfg),
        n_context=4,
        x_center=np.linspace(-0.2, 0.2, 11),
        x_scale=np.linspace(0.7, 1.7, 11),
        y_center=np.linspace(-0.1, 0.1, 4),
        y_scale=np.linspace(0.8, 1.4, 4),
        target_representation=target_representation,
        base_linearizer=nominal,
    )
    context_x = np.array([0.05, 1e-3, 18.0, 0.01])
    context_u = np.array([0.5, 1.0, 40.0])
    context_d = np.array([300.0, 7.4e-4, 8.0, 0.006])
    for idx in range(4):
        surrogate.update_context(
            context_x + idx * 1e-4,
            context_u,
            context_d,
            context_x + (idx + 1) * 1e-4,
        )

    xs = rng.normal(size=(3, 4))
    us = rng.normal(size=(3, 3))
    ds = rng.normal(size=(3, 4))
    vecs = torch.tensor(
        np.concatenate([xs, us, ds], axis=1), dtype=torch.float32
    )
    from torch.func import jacrev, vmap

    with torch.enable_grad():
        expected_j = (
            vmap(jacrev(surrogate._decoded_network_output))(vecs)
            .detach()
            .cpu()
            .numpy()
        )
    if target_representation == "state_delta_v1":
        expected_j[:, :, :4] += np.eye(4)[None, :, :]
    elif target_representation == "physics_residual_v1":
        expected_j[:, :, :4] += nominal.A[None, :, :]
        expected_j[:, :, 4:7] += nominal.B[None, :, :]
        expected_j[:, :, 7:] += nominal.E[None, :, :]

    expected_predictions = np.stack(
        [surrogate.predict(x, u, d) for x, u, d in zip(xs, us, ds)]
    )
    expected_a = expected_j[:, :, :4]
    expected_b = expected_j[:, :, 4:7]
    expected_e = expected_j[:, :, 7:]
    expected_c = expected_predictions - (
        np.einsum("nij,nj->ni", expected_a, xs)
        + np.einsum("nij,nj->ni", expected_b, us)
        + np.einsum("nij,nj->ni", expected_e, ds)
    )

    # The optimized batch path must not call the old per-point learned
    # prediction path after its batched Jacobian forward pass.
    def _unexpected_sequential_predict(*_args, **_kwargs):
        raise AssertionError("linearize_batch issued a redundant sequential prediction")

    surrogate.predict = _unexpected_sequential_predict
    actual = surrogate.linearize_batch(xs, us, ds)

    for got, wanted in zip(actual, (expected_a, expected_b, expected_e, expected_c)):
        np.testing.assert_allclose(got, wanted, rtol=2e-5, atol=2e-7)


def test_icl_surrogate_linearize():
    from algorithm.incontext_transformer import InContextTransformer, ICTConfig
    from algorithm.icl_surrogate import ICLSurrogate

    cfg = ICTConfig(dim_x=11, dim_y=4, d_model=32, n_layers=2, n_heads=2, max_pairs=16)
    sur = ICLSurrogate(InContextTransformer(cfg), n_context=8)
    x = np.array([0.05, 1e-3, 18.0, 0.01])
    u = np.array([0.5, 1.0, 40.0])
    d = np.array([300.0, 7.4e-4, 8.0, 0.006])
    for _ in range(8):
        sur.update_context(x, u, d, x)
    A, B, E, c = sur.linearize(x, u, d)
    assert A.shape == (4, 4) and B.shape == (4, 3)
