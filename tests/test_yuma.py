import numpy as np
import pytest

from yumalab.yuma import YumaParams, consensus_weights, epoch, normalize_rows


def test_consensus_is_stake_weighted_median():
    W = np.array([[0.6], [0.3], [0.1]])
    S = np.array([0.5, 0.3, 0.2])
    assert consensus_weights(W, S, 0.5)[0] == pytest.approx(0.6)
    assert consensus_weights(W, S, 0.6)[0] == pytest.approx(0.3)
    assert consensus_weights(W, S, 1.0)[0] == pytest.approx(0.1)


def test_hand_computed_epoch():
    # two miners, three validators; v2 (20% stake) disagrees on miner 0
    W = np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]])
    S = np.array([0.4, 0.4, 0.2])
    r = epoch(W, S)
    assert r.consensus == pytest.approx([0.5, 0.5])
    # v2's 1.0 on miner 0 is clipped to 0.5
    assert r.clipped[2] == pytest.approx([0.5, 0.0])
    assert r.validator_trust == pytest.approx([1.0, 1.0, 0.5])
    # rank = S @ clipped = [0.5, 0.4]
    assert r.rank == pytest.approx([0.5, 0.4])
    assert r.incentive == pytest.approx([5 / 9, 4 / 9])
    # trust: miner 0 support was 0.6, kept 0.5
    assert r.trust == pytest.approx([0.5 / 0.6, 1.0])


def test_minority_cabal_cannot_create_consensus():
    W = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    S = np.array([0.35, 0.35, 0.30])
    r = epoch(W, S)
    assert r.consensus[1] == 0.0
    assert r.incentive[1] == 0.0
    assert r.validator_trust[2] == 0.0


def test_majority_cabal_wins():
    W = np.array([[1.0, 0.0], [0.0, 1.0]])
    S = np.array([0.45, 0.55])
    r = epoch(W, S)
    assert r.incentive == pytest.approx([0.0, 1.0])


def test_sums_and_emission_split():
    rng = np.random.default_rng(3)
    W, S = rng.random((6, 10)), rng.random(6) + 0.1
    B = None
    for _ in range(5):
        r = epoch(W, S, B)
        B = r.bonds
        assert r.incentive.sum() == pytest.approx(1.0)
        assert r.dividends.sum() == pytest.approx(1.0)
        assert r.bonds.sum(axis=0) == pytest.approx(np.ones(10))
        total = r.miner_emission.sum() + r.validator_emission.sum() + r.owner_emission
        assert total == pytest.approx(1.0)


def test_bond_ema():
    W1 = np.array([[1.0, 0.0], [1.0, 0.0]])
    W2 = np.array([[1.0, 0.0], [0.0, 1.0]])
    S = np.array([0.6, 0.4])
    b1 = epoch(W1, S).bonds
    full = epoch(W2, S, b1, YumaParams(bond_alpha=1.0)).bonds
    assert full == pytest.approx(epoch(W2, S).bonds)
    slow = epoch(W2, S, b1, YumaParams(bond_alpha=0.1)).bonds
    assert slow[:, 0] == pytest.approx(b1[:, 0] * 0.9 + full[:, 0] * 0.1)


def test_zero_rows_and_bad_params():
    W = np.array([[0.0, 0.0], [1.0, 1.0]])
    assert normalize_rows(W)[0] == pytest.approx([0.0, 0.0])
    with pytest.raises(ValueError):
        YumaParams(kappa=0.0)
    with pytest.raises(ValueError):
        YumaParams(miner_share=0.5)
    with pytest.raises(ValueError):
        epoch(np.ones((2, 2)), np.ones(3))
