"""Follow-up additions: R-GCN's use of to_homogeneous(), the curator-artist shortcut relations,
the decoder without artist bias, follow-up run tags, the Holm correction and the
logistic-regression baseline."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import run_cell


@pytest.fixture(scope="module")
def snap_1960(gnn):
    return gnn["eval_snapshots"](gnn["data"], 1960, gnn["CFG"]["split"])[1]


def build(gnn, snap, mode="full", **model):
    cfg = copy.deepcopy(gnn["CFG"])
    cfg["model"].update(name="rgcn", curator_mode=mode, hidden=16, layers=1, **model)
    graph = gnn["GraphBuilder"](gnn["feats"], cfg["model"])(snap)
    return cfg, graph, gnn["make_model"](cfg["model"], graph, gnn["data"].num_curators)


@pytest.mark.parametrize("mode,extra", [("full", {}), ("none", {}), ("full", {"curator_shortcut": True})])
def test_to_homogeneous_matches_manual_offsets(gnn, snap_1960, mode, extra):
    # The stacking R-GCN used before switching to to_homogeneous(): per-type offsets in the
    # model's node order, and relation ids in the model's edge-type order.
    _, g, model = build(gnn, snap_1960, mode, **extra)
    enc = model.encoder
    offsets = dict(zip(enc.node_types, np.cumsum([0] + [g[t].num_nodes for t in enc.node_types])))
    edge_index = torch.cat([torch.stack([g[et].edge_index[0] + int(offsets[et[0]]),
                                         g[et].edge_index[1] + int(offsets[et[2]])])
                            for et in enc.edge_types], 1)
    edge_type = torch.cat([torch.full((g[et].edge_index.shape[1],), r, dtype=torch.long)
                           for r, et in enumerate(enc.edge_types)])
    homogeneous = g.to_homogeneous(node_attrs=[], edge_attrs=[], add_node_type=False)
    assert torch.equal(homogeneous.edge_index, edge_index)
    assert torch.equal(homogeneous.edge_type, edge_type)


def test_curator_artist_pairs_count_shared_history_shows(gnn, snap_1960):
    d = gnn["data"]
    pairs, shared = gnn["curator_artist_pairs"](snap_1960)
    curator_exh = gnn["incidence"](snap_1960.hist_curator, d.num_curators, d.num_exhibitions)
    artist_exh = gnn["incidence"](snap_1960.hist_artist, d.num_artists, d.num_exhibitions)
    expected = (curator_exh @ artist_exh.T).tocoo()
    got = dict(zip(zip(pairs[0], pairs[1]), shared))
    assert got == {(c, a): int(n) for c, a, n in zip(expected.row, expected.col, expected.data)}
    # Only history exhibitions count: the targets' own curators add nothing.
    no_targets = gnn["replace"](snap_1960, target_curator=snap_1960.target_curator[:, :0])
    assert np.array_equal(gnn["curator_artist_pairs"](no_targets)[0], pairs)


def test_shortcut_graph_relations(gnn, snap_1960):
    g = gnn["build_hetero"](snap_1960, gnn["feats"], shortcut=True)
    _, shared = gnn["curator_artist_pairs"](snap_1960)
    assert len(g.edge_types) == 8
    assert g[gnn["WORKED_WITH_ONCE"]].edge_index.shape[1] == (shared == 1).sum()
    assert g[gnn["WORKED_WITH_REPEAT"]].edge_index.shape[1] == (shared >= 2).sum()
    assert torch.equal(g[gnn["WORKED_WITH_ONCE_REV"]].edge_index,
                       g[gnn["WORKED_WITH_ONCE"]].edge_index.flip(0))
    assert len(gnn["build_hetero"](snap_1960, gnn["feats"]).edge_types) == 4


def test_decoder_without_artist_bias(gnn, snap_1960):
    _, g, with_bias = build(gnn, snap_1960)
    _, _, without = build(gnn, snap_1960, artist_bias=False)
    assert without.decoder.bias is None
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(with_bias) - n(without) == 16 + 1
    targets, candidates = torch.from_numpy(snap_1960.targets), torch.from_numpy(snap_1960.candidates)
    assert without(g, targets, candidates).shape == (len(targets), len(candidates))


def test_followup_runs_are_tagged_and_kept_apart(gnn, tmp_path, monkeypatch):
    monkeypatch.setitem(gnn, "RESULTS_DIR", tmp_path)
    cfg = copy.deepcopy(gnn["CFG"])
    cfg["model"].update(hidden=16, layers=1, epochs=2, eval_every=1, artist_bias=False)
    gnn["run_experiment"]("rgcn", "full", 1950, 0, cfg=cfg, variant="nobias")
    out = tmp_path / "followup"
    assert (out / "rgcn-nobias_full_T1950_s0_per_exh.csv").exists() and not (tmp_path / "gnn").exists()
    info = json.loads((out / "rgcn-nobias_full_T1950_s0_info.json").read_text())
    assert info["model"]["artist_bias"] is False
    match = gnn["RESULT_FILE"].fullmatch("rgcn-nobias_full_T1950_s0_per_exh.csv")
    assert match["tag"] == "rgcn-nobias_full"
    assert gnn["result_files"]("rgcn-nobias_full", 1950) == [out / "rgcn-nobias_full_T1950_s0_per_exh.csv"]
    # The main config has none of the follow-up keys, so the saved main runs still match it.
    assert not {"artist_bias", "curator_shortcut"} & set(gnn["CFG"]["model"])


def test_holm_and_bootstrap_p(gnn):
    ns = run_cell(gnn, "# Helpers for the Holm correction")
    # Sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2, so the last two are not rejected.
    assert list(ns["holm"]([0.01, 0.04, 0.03, 0.005])) == [True, False, False, True]
    assert not ns["holm"]([0.2, 0.3]).any()
    pairs = pd.DataFrame({"exh_id": np.repeat(np.arange(20), 3), "diff": 0.5})
    assert ns["cluster_bootstrap_p"](pairs) == 0.0
    assert ns["cluster_bootstrap_p"](pairs.assign(diff=0.0)) == 1.0


def test_pair_features_and_logreg(gnn, snap_1960):
    ns = run_cell(gnn, "# Hand-made pair features")
    d = gnn["data"]
    features = ns["PairFeatures"](d, gnn["feats"], gnn["CFG"]["baselines"]["recency_tau"])
    X = features(snap_1960)
    assert X.shape == (len(snap_1960.targets), len(snap_1960.candidates), 26)
    # Popularity is the log of the history exhibition count of each candidate.
    counts = np.bincount(snap_1960.hist_artist[1], minlength=d.num_artists)[snap_1960.candidates]
    assert np.allclose(np.expm1(X[0, :, 2]), counts, atol=1e-3)
    # Curator collaboration counts history shows shared with the target's curators.
    i = int(np.flatnonzero(np.isin(snap_1960.targets, snap_1960.target_curator[0]))[0])
    curators = snap_1960.target_curator[1][snap_1960.target_curator[0] == snap_1960.targets[i]]
    hist_cur = pd.DataFrame(snap_1960.hist_curator.T, columns=["exh_id", "curator"])
    hist_art = pd.DataFrame(snap_1960.hist_artist.T, columns=["exh_id", "artist"])
    shared = hist_cur[hist_cur["curator"].isin(curators)].merge(hist_art, on="exh_id")
    expected = shared.groupby("artist").size().reindex(snap_1960.candidates, fill_value=0)
    assert np.allclose(np.expm1(X[i, :, 0]), expected.to_numpy(), atol=1e-3)
    assert np.array_equal(X[i, :, 1] > 0, expected.to_numpy() > 0)
    # The ranker fits on a few training snapshots and scores every pair.
    train = gnn["train_snapshots"](d, 1960, gnn["CFG"]["split"])[-3:]
    ranker = ns["LogRegRanker"](features, 5, seed=0).fit(train)
    scores = ranker.score(snap_1960)
    assert scores.shape == X.shape[:2] and np.isfinite(scores).all()
