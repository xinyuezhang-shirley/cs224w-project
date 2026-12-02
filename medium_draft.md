# Six Degrees of MoMA: Link Prediction on Six Decades of Exhibitions

*Do curators help predict who gets shown at the Museum of Modern Art? A heterogeneous GNN study
with PyTorch Geometric*

By Shirley Zhang, Alexis Tuchinda, Sheryl Chen as part of the Stanford CS224W course project.

---

In 1960, the Museum of Modern Art opened *Portraits from the Museum Collection*, curated by
William S. Lieberman. Suppose you had to guess, before the show opened, which of the roughly 7,300
artists MoMA had already exhibited would be in it. A reasonable first guess is the artists MoMA had
shown most often. A graph neural network that knows which artists exhibited together, and in which
shows, does better than that guess, but it still ranks Max Beckmann **144th**.

Now tell the model who the curator is. Lieberman had already included Beckmann in six earlier MoMA
shows, most of them print exhibitions. With curators added to its graph, the same kind of model
moves Beckmann up to **42nd**, and Beckmann was in fact in the show.

Museums help build an artist's reputation. Being exhibited early at a prestigious institution
strongly predicts a long career [1], and the network of artists someone is shown with predicts
whether art history remembers them [2, 3]. Machine learning has also started to be applied to
curating exhibitions [4]. These studies see curators mostly through the artists they bring
together, even though each exhibition's list of artists is a decision made by a person. Our
project asks:

> **How much of an artist's future visibility at MoMA can be predicted from relationships with
> curators, beyond the artist's past exhibition record and co-exhibition network?**

We treat this as temporal link prediction on a graph of artists, exhibitions and curators, built
with PyTorch Geometric (PyG) [5]. Our best GNN beats the best hand-made heuristic, but only
modestly, and the part of its gain that comes from curators is small and not statistically
significant. The ablations and diagnostics below show why.

![Pipeline](figures/fig_pipeline.png)
*Figure 1. Our pipeline, from MoMA's records to a ranked list of artists for each new exhibition.*

## 1. The data: 60 years of MoMA exhibitions

MoMA publishes its **Exhibition History** for 1929 to 1989 as open data [6]. Each row records one
person's role in one exhibition, with dates and biographical fields such as nationality, gender and
birth year. After cleaning, the data has **1,787 exhibitions**, 1,204 of which (67%) list at least one curator.
MoMA lists 1,788, but two of its rows are identical and our exhibition key merges them. The
**11,273 artists** are the people and institutions credited with the Artist role at least once,
with 32,537 artist–exhibition records. MoMA's figure of 11,550 constituents covers every role, and
we count the **316 curators** (individuals with the role "Curator", with 1,483 records)
separately. MoMA's **Collection** data [7] tells us how many of each artist's works MoMA had
acquired before a given date. Both datasets are public under CC0.

![EDA overview](figures/eda_overview.png)
*Figure 2. Curator records get denser over time (left): 66% of 1950s exhibitions list a curator,
compared with 85% in the 1970s and 1980s. Most exhibitions are small, and half of all curators
curated only one show. The share of artist appearances that are MoMA debuts falls from 58% in the
1930s to 20% in the 1980s.*

Two facts shape the rest of the project. **Curator coverage is incomplete and grows over time**,
so any curator effect should be largest in later decades, and **the graph is very sparse**: 67% of
artists appear in only one exhibition, and only 0.75% of possible artist–curator pairs ever share a
show.

## 2. The task: predict who will be in a new exhibition

For a new exhibition, the model knows everything that happened at MoMA before a cutoff date,
plus the exhibition's own metadata (date, duration and title) and its **recorded curators**. It
ranks every artist who has exhibited at MoMA before, and the exhibition's actual artists are the
positive links. MoMA does not record when a curator was assigned, so this is a *retrospective*
prediction, not a forecast a museum could have made in advance.

![Graph schema](figures/fig_schema.png)
*Figure 3. The heterogeneous graph, shown on a small made-up example. Past exhibitions connect to
their curators and artists. The new exhibition (dashed ring) is connected only to its curator, and
its links to artists are what the model predicts.*

Random edge splits would let the model see the future, so we split by time. For each cutoff year T
(1950, 1960, 1970 and 1980), the **test** exhibitions open in [T, T+10), with the graph built from
everything before T, and **validation** exhibitions open in [T−5, T). Training uses rolling
pseudo-cutoffs t < T−5 with the exhibitions of [t, t+5) as targets, so every training example has
the same form as the test task.

![Temporal splits](figures/fig_splits.png)
*Figure 4. Training, validation and test windows for each cutoff. In every snapshot the model sees
the past and the target shows' curators and metadata, never the target shows' artists.*

As a sanity check, an R-GCN trained with the test labels leaked into message passing reached
MAP@20 = 0.189 and AUC = 0.99 on the 1960 cutoff, about twice the 0.091 of the honest R-GCN. The
model would clearly use target edges if they were there, and checks in the notebook confirm that
the real graphs never contain them.

Each exhibition ranks between about 4,900 candidates (1950 cutoff) and 10,300 (1980). The primary
metric is **MAP@20**, roughly how high the true artists sit in the top 20, averaged over
exhibitions, where random guessing scores 0.0005. The main evaluation set is the **748 curated
test exhibitions** with at least one returning artist. Artists making their MoMA debut have no
history to rank them by, so they form a separate cold-start task.

## 3. Models: from popularity to heterogeneous GNNs

Every model is scored on exactly the same candidates, splits and metrics. The **baselines** involve
no learning. **Popularity** ranks artists by their number of earlier MoMA exhibitions, and
**recency popularity** counts recent shows more. **Curator collaboration** counts how many past
shows the artist shared with this exhibition's curators, which is the curator hypothesis in its
simplest form. We also ran common neighbors, Adamic–Adar and **Node2Vec** [8] on a graph that links
any two people who appeared in the same exhibition.

### Building the graph in PyG

Each snapshot becomes a PyG `HeteroData` object, a graph with several node and edge types. Artists,
exhibitions and curators are separate node types, and each relation is stored in both directions
so messages can flow both ways. Only past exhibitions contribute artist edges, while the target
exhibitions contribute their features and their curator edges:

```python
ARTIST, EXHIBITION, CURATOR = "artist", "exhibition", "curator"
PARTICIPATES = (ARTIST, "participates", EXHIBITION)
HAS_ARTIST = (EXHIBITION, "has_artist", ARTIST)
CURATES = (CURATOR, "curates", EXHIBITION)
CURATED_BY = (EXHIBITION, "curated_by", CURATOR)


def build_hetero(snap, feats, include_curators=True, leak=False):
    """Heterogeneous artist-exhibition(-curator) HeteroData for one snapshot. Target exhibitions
    carry only their features and curator edges."""
    g = HeteroData()
    g[ARTIST].x = torch.from_numpy(feats.artist(snap))
    g[EXHIBITION].x = _exhibition_x(snap, feats)
    exh_artist = _artist_edges(snap, leak)
    g[PARTICIPATES].edge_index = exh_artist.flip(0)
    g[HAS_ARTIST].edge_index = exh_artist
    if include_curators:
        g[CURATOR].x = torch.from_numpy(feats.curator(snap))
        exh_curator = torch.from_numpy(snap.curator_edges)
        g[CURATES].edge_index = exh_curator.flip(0)
        g[CURATED_BY].edge_index = exh_curator
    return g
```

Each `edge_index` is a `[2, E]` tensor of (source, target) node ids, and `flip(0)` gives the
reverse relation. Node features use only information available at the cutoff. Artists have
demographics, exhibition history and the number of works MoMA had acquired so far (27 features),
exhibitions have their year, duration and a 32-dimensional MiniLM title embedding [13], and
curators have demographics and curating history.

### Homogeneous GNNs: message passing between artists

A GNN computes each node's embedding by repeatedly collecting "messages" from its neighbors. In
the homogeneous version, artists are linked if they exhibited together. **GraphSAGE** [9] updates
each artist by combining its own embedding with an aggregate of its neighbors' embeddings:

h_v^(k) = σ( W^(k) · [ h_v^(k−1) ‖ AGG({ h_u^(k−1) : u ∈ N(v) }) ] )

After k layers, an artist's embedding summarizes its k-hop neighborhood. **GAT** [10] instead
learns attention weights that decide how much each neighbor counts. This graph has no exhibition
nodes, so a small MLP embeds the new exhibition from its metadata:

```python
class HomogeneousEncoder(nn.Module):
    """GraphSAGE or GAT over the artist co-exhibition graph; MLP over exhibition metadata."""

    def __init__(self, in_dims, hidden, layers, dropout, conv="sage", heads=2):
        super().__init__()
        self.artist_in = nn.Linear(in_dims[ARTIST], hidden)
        if conv == "sage":
            make = lambda: SAGEConv(hidden, hidden)
        elif conv == "gat":
            make = lambda: GATConv(hidden, hidden // heads, heads=heads)
        else:
            raise ValueError(conv)
        self.convs = nn.ModuleList(make() for _ in range(layers))
        self.exhibition_mlp = nn.Sequential(
            nn.Linear(in_dims[EXHIBITION], hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden))
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        """Artist embeddings from the co-exhibition graph; exhibition embeddings from an
        MLP over exhibition features."""
        edge_index = g[ARTIST, "coexhibits", ARTIST].edge_index
        x = self.dropout(torch.relu(self.artist_in(g[ARTIST].x)))
        for conv in self.convs:
            x = x + self.dropout(torch.relu(conv(x, edge_index)))
        return x, self.exhibition_mlp(g[EXHIBITION].x)
```

PyG's `SAGEConv` and `GATConv` take the node embeddings and the edge index and return new
embeddings, and the residual connection (`x = x + ...`) keeps each artist's own features in view.

### Heterogeneous GNNs: one weight matrix per relation

On the heterogeneous graph, an exhibition receiving a message from its curator should be treated
differently from one receiving a message from an artist. **R-GCN** [11], our primary model, does
this by learning a separate weight matrix W_r for each relation r:

h_v^(k+1) = σ( W_0 h_v^(k) + Σ_r Σ_{u ∈ N_r(v)} (1 / c_{v,r}) W_r h_u^(k) )

PyG's `RGCNConv` runs on a single node list with an edge-type label per edge, so the encoder stacks
the node types into one matrix and offsets each relation's edge indices:

```python
class RGCNEncoder(nn.Module):
    """R-GCN: relation-specific weights on the heterogeneous graph, run on its homogeneous
    form, with residual connections."""
    def __init__(self, in_dims, edge_types, hidden, layers, dropout, num_ids=None):
        super().__init__()
        self.node_types = list(in_dims)
        self.edge_types = list(edge_types)
        self.proj = TypeProjection(in_dims, hidden, num_ids)
        self.convs = nn.ModuleList(
            RGCNConv(hidden, hidden, num_relations=len(self.edge_types)) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        """Artist and exhibition embeddings after message passing."""
        h_dict = self.proj(g.x_dict)
        offsets, start = {}, 0
        for t in self.node_types:
            offsets[t] = start
            start += h_dict[t].shape[0]
        x = torch.cat([h_dict[t] for t in self.node_types])

        edge_index, edge_type = [], []
        for rel, (src, name, dst) in enumerate(self.edge_types):
            ei = g[src, name, dst].edge_index
            edge_index.append(torch.stack([ei[0] + offsets[src], ei[1] + offsets[dst]]))
            edge_type.append(torch.full((ei.shape[1],), rel, dtype=torch.long, device=ei.device))
        edge_index, edge_type = torch.cat(edge_index, 1), torch.cat(edge_type)

        x = self.dropout(torch.relu(x))
        for conv in self.convs:
            x = x + self.dropout(torch.relu(conv(x, edge_index, edge_type)))
        out = {t: x[offsets[t]:offsets[t] + h_dict[t].shape[0]] for t in self.node_types}
        return out[ARTIST], out[EXHIBITION]
```

`TypeProjection` maps each node type's features to 64 dimensions and adds a learned embedding for
each curator, so that two curators with the same demographics can be told apart. On validation it
changed MAP@20 by only 0.001, but we kept it to give the curator models their best chance. **HeteroConv** instead wraps a separate GraphSAGE per
relation in PyG's `HeteroConv` module, which works on a `HeteroData` object's dictionaries
directly:

```python
class HeteroSAGEEncoder(nn.Module):
    """HeteroConv with a separate GraphSAGE operator per relation."""

    def __init__(self, in_dims, edge_types, hidden, layers, dropout, num_ids=None):
        super().__init__()
        self.proj = TypeProjection(in_dims, hidden, num_ids)
        self.convs = nn.ModuleList(
            HeteroConv({et: SAGEConv(hidden, hidden) for et in edge_types}, aggr="sum")
            for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        """Artist and exhibition embeddings after message passing."""
        h = {t: self.dropout(torch.relu(x)) for t, x in self.proj(g.x_dict).items()}
        for conv in self.convs:
            update = conv(h, g.edge_index_dict)
            h = {t: h[t] + self.dropout(torch.relu(update[t])) if t in update else h[t]
                 for t in h}
        return h[ARTIST], h[EXHIBITION]
```

The **Heterogeneous Graph Transformer** (HGT) [12] uses attention that depends on node and edge
types.

### Why three layers?

The new exhibition's only edge goes to its curator. After one layer, the exhibition's embedding
contains information from the curator, and after two, from the curator's earlier exhibitions. A
third layer reaches the artists in those exhibitions, which is the curator-collaboration signal,
now learned and weighted instead of counted. On the validation windows, three layers also beat two,
both with curators (0.122 against 0.120 MAP@20) and without (0.126 against 0.114).

![Message passing](figures/fig_message_passing.gif)
*Figure 5. Three rounds of message passing let a new exhibition "see" the artists its curator has
worked with (made-up example).*

### Scoring and training

A two-tower decoder passes exhibitions and artists through separate MLPs, takes their dot
product, and adds an artist bias that lets the model represent popularity directly. We train with
**Bayesian Personalized Ranking** (BPR) [14], which asks every true (exhibition, artist) pair to
score higher than 20 sampled artists who were not in the show. The loss is trimmed from the
notebook, which also has an unused BCE option:

```python
class TwoTowerDecoder(nn.Module):
    def forward(self, h_artist, h_exhibition):
        """Scores [exhibitions, artists] for the given embeddings."""
        return self.exhibition(h_exhibition) @ self.artist(h_artist).T + self.bias(h_artist).T


def ranking_loss(scores, labels, kind, num_neg, gen):
    """BPR loss with `num_neg` sampled negatives per true (exhibition, artist) pair.
    Each exhibition gets equal weight regardless of its number of artists."""
    t_idx, c_idx = labels.nonzero(as_tuple=True)
    if len(t_idx) == 0:
        return None
    neg = torch.randint(0, labels.shape[1], (len(t_idx), num_neg), generator=gen).to(labels.device)
    valid = (~labels[t_idx[:, None], neg]).float()
    pos_scores = scores[t_idx, c_idx]
    neg_scores = scores[t_idx[:, None], neg]
    per_pair = -(F.logsigmoid(pos_scores[:, None] - neg_scores) * valid).sum(1)
    per_pair = per_pair / valid.sum(1).clamp(min=1)
    n_pos = labels.sum(1).float()
    return (per_pair / n_pos[t_idx]).sum() / (n_pos > 0).sum()
```

The `valid` mask drops sampled "negatives" that are actually in the show, and the last line gives
each exhibition equal weight. Each epoch takes one Adam step per training snapshot, and we keep the
epoch with the best validation MAP@20.

## 4. The key experiment: take the curators away

If a model with curators beats a model without them, the specific curator of an exhibition could
be informative, or curator nodes could simply add connectivity between exhibitions that would
otherwise be far apart. To separate the two, we trained R-GCN on three versions of the graph:

| variant | what the model gets |
|---|---|
| **full** | the real curators |
| **none** | no curator nodes |
| **shuffled** | curators reassigned at random within the same decade |

Shuffling keeps every curator's number of shows and every exhibition's number of curators, so the
shape of the graph stays the same while the identities are wrong:

```python
    def with_shuffled_curators(self, seed):
        """Copy with curator -> exhibition assignments permuted within each decade. Every curator
        keeps its number of exhibitions and every exhibition its number of curators."""
        rng = np.random.default_rng(seed)
        edges = self.curator_edges.copy()
        decade = (self.exhibitions.loc[edges["exh_id"], "begin"].dt.year // 10).to_numpy()
        exh = edges["exh_id"].to_numpy().copy()
        for d in np.unique(decade):
            idx = np.flatnonzero(decade == d)
            exh[idx] = exh[rng.permutation(idx)]
        edges["exh_id"] = exh
        # A permutation can rarely pair a curator with the same exhibition twice.
        edges = edges.drop_duplicates().sort_values(["exh_id", "curator"]).reset_index(drop=True)
        return replace(self, curator_edges=edges)
```

We trained 10 seeds each of R-GCN with and without curators, 5 with shuffled curators and 3 of
every other model, 172 GNNs in total. Models are compared with a **two-level bootstrap** that
resamples both the test exhibitions and the training seeds, and full against none was fixed in
advance as our primary test.

## 5. Results

### The GNN beats the best heuristic, but only modestly

![Main results](figures/main_map20.png)
*Figure 6. MAP@20 on the 748 curated test exhibitions, averaged over the four decades. Bars show
the spread over training seeds.*

Popularity is already strong (MAP@20 = 0.072, or 0.078 when recent shows count more).
Artist-only GraphSAGE and GAT reach 0.084 and 0.086, R-GCN *without* curators 0.094, and R-GCN,
HeteroConv and HGT with curators all land between 0.096 and 0.097. Representing exhibitions
as nodes, instead of collapsing them into artist–artist edges, adds 0.009 MAP@20 (95% CI
[+0.003, +0.016]). Message passing adds 0.020 ([+0.012, +0.027]) over an MLP that sees the same
node features. Prior benchmarking found that heterogeneous GNNs do not always beat simpler
homogeneous ones [15], but here exhibition nodes clearly helped.

The best heuristic is curator collaboration at 0.089, against 0.097 for R-GCN averaged decade by
decade. Paired over all 748 exhibitions, which gives more weight to the 1970s where the heuristic
is weakest, R-GCN leads by 0.012 ([+0.001, +0.023]), an interval whose lower end is close to
zero.

### Do curators add anything on top?

![Seed-aware ablations](figures/fig_ablations_seed_aware.png)
*Figure 7. Differences in MAP@20 with 95% confidence intervals that resample both the test
exhibitions and the training seeds. Blue intervals exclude zero.*

**Our primary test compares R-GCN with and without curators.** The gain is 0.0042 MAP@20 (about
4%), with a 95% CI of [−0.001, +0.010], so it is suggestive but not significant. Resampling only
exhibitions would have given [+0.0005, +0.008], but single training runs vary about as much as the
gap itself, from 0.093 to 0.103 with curators and from 0.089 to 0.097 without.

The **shuffle test** is clearer. Real curators beat curators shuffled within the same decade by
0.0065 ([+0.001, +0.013]), while shuffled curators did no better than none, so the gain comes from
*who* curated *what* rather than extra connectivity. On exhibitions with *no* recorded curator, a
placebo, the curator model does no better than the model without curators (0.101 against 0.103).

Curator information can only help if an earlier show links the exhibition's curator to a true
artist, which is the case for only **54%** of curated test exhibitions (405 of 748). Where such a link exists, curators add **0.0096** MAP@20 ([+0.002, +0.018]), and real
curators beat shuffled ones by 0.011. Where it does not, both differences are about zero. The
curator heuristic shows the same split, gaining 0.034 over popularity with a link and doing
slightly worse without one.

![Curator link](figures/fig_curator_link.png)
*Figure 8. The same comparisons, split by whether one of the exhibition's curators had previously
exhibited one of its true artists. The true artists are used only to define this split, and the
models never see it.*

Deleting only the test exhibition's own curator edges from each of the 40 trained curator models
lowers the share of true artists in the top 50 from 0.245 to 0.240 (0.268 to 0.250 in the 1980s),
so the trained models use the target's curator only modestly.

### Degree bias: whom the models actually reach

To see why the curator gain stays small, we grouped the true (exhibition, artist) pairs by the
artist's number of earlier MoMA shows and checked how often each model put them in its top 50.

![Degree bias](figures/degree_bias.png)
*Figure 9. Left: artists with one earlier show are 70% of the candidates but 15% of the true pairs,
while artists with 11 or more are 3.5% of candidates and 46% of true pairs. Right: the share of
true pairs each model ranks in its top 50, by the artist's number of earlier MoMA shows.*

Popularity only ever ranks artists with 11 or more earlier shows in its top 50, and about 83% of
R-GCN's top-50 hits are in that group too. R-GCN's whole lead over the curator heuristic comes from
these well-known artists (hit@50 of 0.44 against 0.40). The heuristic is better for artists with
two to five earlier shows, so for them the curator path carries information that R-GCN does not
fully use, and artists with a single earlier show, 70% of the pool, are almost never reached by any
model. Adding curators raises R-GCN's hit rate by less than 0.011 in every group, and its rankings
with and without curators are nearly identical (Spearman correlation 0.95 over the true pairs). The
curator edges adjust a ranking of mostly well-known artists only at the margins.

### When and for whom

The curator effect appears only in the later decades:

| test decade | exhibitions with a recorded curator | R-GCN gain from curators |
|---|---|---|
| 1950s | 66% | −0.0002 |
| 1960s | 72% | −0.0002 |
| 1970s | 85% | +0.0038 |
| 1980s | 85% | +0.0111 |

The gain grows with curator coverage, but coverage and decade change together, so we cannot tell
whether curators mattered more in the 1980s or were just recorded better.

![Subgroups](figures/subgroups.png)
*Figure 10. Change in the share of true artists ranked in the top 50, for R-GCN with against
without curators (blue) and for the curator heuristic against popularity (gray), with 95% CIs.*

For R-GCN, the gain from curators is small in every group, about 0.007 or less, and significant
only for men. The heuristic moves groups much more. Popularity never ranks a returning woman artist in
the top 50, while curator collaboration raises women's hit rate by **0.155**. Women are a small
minority of the artists in major U.S. museum collections [16], and in MoMA's history the curators'
past working relationships carry information about them that exhibition counts miss.

### Case studies

![Case studies](figures/case_studies_T1960.png)
*Figure 11. Curator paths behind three of the largest gains from curator information: the target
exhibition, its curator, the artist's earlier MoMA shows with that curator, and the artist.*

All three are in the 1960 show from the introduction, with ranks averaged over ten seeds. Besides
Beckmann, knowing the curator moves Raoul Dufy, whom Lieberman had shown four times, from rank 190
to 48, and Constantin Brancusi from 112 to 25, along the three-hop paths of Figure 5. Not every gain
has such a path: Amedeo Modigliani moves from 135 to 44 in the same show with no earlier show under
Lieberman.

Debuting artists remain hard. Ranking only the artists who debut in the test decade, every model
stays near MAP@20 = 0.01, against 0.004 for random, and curators add nothing measurable, since
these artists have no earlier shows for a curator path to reach.

## 6. What we learned

Curators carry **real and specific information** about who gets shown at MoMA, as the shuffle
test, the placebo and the curator-link split show, but mostly where a curator returns to artists
they know. On top of a strong graph model, **the average gain is small**, and intervals that
ignored training seeds would have overstated it. The degree-bias analysis explains much of this:
most true pairs are artists MoMA had shown many times, both R-GCNs rank them in nearly the same
order, and for artists with few earlier shows the simple curator count does better than the GNN.
Exhibition nodes helped more than curators, and the three heterogeneous architectures performed
about the same, so **the choice of graph mattered more than the choice of model**.

This work has clear limits. The task is retrospective and conditions on the curator MoMA recorded,
which is missing for a third of exhibitions. A few feature statistics are fit on all years from
1929 to 1989, including those after the cutoff: the PCA for the title embeddings, the mean and
standard deviation of exhibition duration, and the 12 most common nationalities. They use no
labels, but they do use later information. An earlier configuration with two layers, no curator
embeddings and no collection features showed no curator effect at all, so the result depends on
the setup. Finally, all of this measures predictive information, not influence.

## Try it yourself

All of the code is in one Colab notebook, which downloads the data, runs the baselines, and loads
our 172 saved GNN runs (or retrains them if you set `TRAIN_GNNS = True`):
[six_degrees_of_moma.ipynb](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/six_degrees_of_moma.ipynb).
The repository is on [GitHub](https://github.com/xinyuezhang-shirley/cs224w-project).

## References

[1] Fraiberger, S. P., Sinatra, R., Resch, M., Riedl, C., & Barabási, A.-L. (2018). Quantifying
reputation and success in art. *Science*, 362(6416), 825–829.

[2] Braden, L. E. A. (2021). Networks created within exhibition: The curators' effect on
historical recognition. *American Behavioral Scientist*, 65(1), 25–43.

[3] Braden, L. E. A., & Teekens, T. (2020). Historic networks and commemoration: Connections
created through museum exhibitions. *Poetics*, 81, 101446.

[4] Covas, E. (2025). Curating art exhibitions using machine learning. arXiv:2506.19813.

[5] Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric.
*ICLR Workshop on Representation Learning on Graphs and Manifolds*.

[6] The Museum of Modern Art. MoMA Exhibition History, 1929–1989.
https://github.com/MuseumofModernArt/exhibitions

[7] The Museum of Modern Art. MoMA Collection. https://github.com/MuseumofModernArt/collection

[8] Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. *KDD*,
855–864.

[9] Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large
graphs. *NeurIPS*.

[10] Veličković, P., et al. (2018). Graph attention networks. *ICLR*.

[11] Schlichtkrull, M., et al. (2018). Modeling relational data with graph convolutional
networks. *ESWC*, 593–607.

[12] Hu, Z., Dong, Y., Wang, K., & Sun, Y. (2020). Heterogeneous graph transformer. *WWW*,
2704–2710.

[13] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT
networks. *EMNLP*.

[14] Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian
personalized ranking from implicit feedback. *UAI*, 452–461.

[15] Lv, Q., et al. (2021). Are we really making much progress? Revisiting, benchmarking, and
refining heterogeneous graph neural networks. *KDD*, 1150–1160.

[16] Topaz, C. M., et al. (2019). Diversity of artists in major U.S. museums. *PLOS ONE*, 14(3),
e0212852.

*All figures are our own.*
