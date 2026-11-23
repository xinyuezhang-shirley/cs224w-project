# Six Degrees of MoMA: Do Curators Predict Who Gets Shown?

*Link prediction on six decades of Museum of Modern Art exhibitions with heterogeneous graph
neural networks*

By Shirley Zhang, Alexis Tuchinda and Sheryl Chen as part of the Stanford CS224W course project.

---

In 1960, the Museum of Modern Art opened *Portraits from the Museum Collection*, curated by
William S. Lieberman. Suppose that, before the show opened, you had to guess which of the roughly
7,300 artists MoMA had already exhibited would hang on its walls. A sensible first guess is
"the famous ones": artists MoMA had shown many times before. A graph neural network that knows
which artists have exhibited together, and in which shows, does better. Ask that model about Max
Beckmann and it ranks him **144th**.

Now tell the model who the curator is. Lieberman had already put Beckmann in six earlier MoMA
shows, mostly print exhibitions. The same kind of model, now with curators in its graph, moves
Beckmann up to **42nd**. Beckmann was in the show.

Museums do not just reflect artistic reputation; they help make it [1]. Being exhibited early at a
prestigious institution strongly predicts a long-term career [1], and the network of artists you
are shown with predicts whether art history remembers you [2, 3]. Those studies see curators only
indirectly, through the artists they bring together. Yet who appears in an exhibition is a
decision, made by a person. In this post we ask:

> **How much of an artist's future visibility at MoMA can be predicted from relationships with
> curators, beyond the artist's past exhibition record and co-exhibition network?**

We turn this into a graph machine learning problem, temporal link prediction on a heterogeneous
graph of artists, exhibitions and curators, and test it with careful ablations. The short answer:
**curators carry real, specific predictive signal, but only where a curator has worked with the
show's artists before, and on average the gain on top of a good graph model is small and not
statistically significant.** Along the way we found
that modeling exhibitions as nodes matters more than adding curators, that the effect is
concentrated in the decades where MoMA recorded its curators most completely, and that ranking
artists who have never shown at MoMA before is still very hard.

All code runs in four Colab notebooks (links at the end), built with PyTorch Geometric (PyG)
[12].

![Pipeline](figures/fig_pipeline.png)
*Our pipeline: from MoMA's records to a ranked list of artists for each new exhibition.*

## 1. The data: 60 years of MoMA exhibitions

MoMA publishes its **Exhibition History** for 1929 to 1989 as open data [6]. Each row is one
(exhibition, person, role) record: who took part in which exhibition, as artist, curator,
designer, installer or juror, with dates and some biographical fields (nationality, gender, birth
year). After cleaning we have:

- **1,787 exhibitions**, 1,204 of which (67%) have at least one recorded curator;
- **11,273 artists** with 32,537 artist–exhibition records;
- **316 curators** with 1,483 curator–exhibition records.

We also use MoMA's **Collection** data [7] to count, for each artist, how many works MoMA had
acquired *before* a given date. Both datasets are public under CC0.

A few cleaning decisions matter for the graph:

- **Exhibition identity.** ExhibitionID is missing for about 430 rows, and the number "No#" is
  shared by about 50 different shows. We therefore key exhibitions on (number, title, begin date).
- **Who counts as a curator.** Only individuals with the role "Curator". Institutions listed as
  curators, and installers, designers and jurors, are kept out of the curator node type.
- **Missing demographics** are encoded explicitly as "unknown" rather than dropped.

![EDA overview](figures/eda_overview.png)
*Curator records get denser over time (left): 66% of 1950s exhibitions have one, 85% of 1970s and
1980s exhibitions. Most exhibitions are small and most curators curate only one or two shows. The share of
artist appearances that are MoMA debuts falls from 58% in the 1930s to 20% in the 1980s.*

Two facts from this exploration shape everything that follows. First, **curator coverage is
incomplete and grows over time**, so any curator effect should be largest in later decades.
Second, **the graph is sparse**: 67% of artists appear in only one exhibition, and only 0.75% of
all possible artist–curator pairs ever co-occur.

## 2. The task: predict who will be in a new exhibition

We frame the question as **temporal link prediction**. For a new exhibition, we know:

- everything that happened at MoMA before a cutoff date: all past exhibitions, their artists and
  their curators;
- the new exhibition's own metadata (date, duration, title) and its **recorded curator(s)**.

The model must rank all artists who have exhibited at MoMA before by how likely they are to take
part. The new exhibition's actual artists are the positive links.

![Graph schema](figures/fig_schema.png)
*The heterogeneous graph. Past exhibitions connect to their curators and artists. The new
exhibition (dashed ring) is connected only to its curator; its links to artists are what we
predict.*

Because MoMA does not record when a curator was assigned, this is a *retrospective* prediction:
we ask what the recorded curator tells us, not whether a museum could have forecast the show a
year in advance.

### Splits that respect time

Random edge splits would leak the future into the past, so we split by time. For each cutoff
year T in 1950, 1960, 1970 and 1980:

- **test** exhibitions open in [T, T+10), with the graph built from everything before T;
- **validation** exhibitions open in [T−5, T), with the graph built from everything before T−5;
- **training** uses rolling pseudo-cutoffs t < T−5: the graph before t, with the exhibitions of
  [t, t+5) as targets.

![Temporal splits](figures/fig_splits.png)
*Every snapshot has the same shape. The model always sees the past, plus the target shows'
curators and metadata, and never the target shows' artists.*

Every training example therefore looks exactly like the test task. As a sanity check, we trained
one model with the test labels deliberately leaked into message passing. It reaches MAP@20 = 0.20
and AUC = 0.99, about twice the honest models' MAP. The gap confirms that the real setup does not
leak.

### Measuring success

For each exhibition the model produces a ranked list of candidates (about 4,900 artists for the
1950 cutoff, about 10,300 for 1980). We report:

- **MAP@20** (primary): roughly, how high the true artists sit in the top 20, averaged over
  exhibitions. Random guessing scores 0.0005.
- **Recall@K**: the share of true artists in the top K.
- **NDCG@20, AUC and AP** as supporting metrics.

The main evaluation set is the **748 curated test exhibitions** across the four decades with at
least one returning artist. Artists making their MoMA debut cannot be ranked by history at all, so
we evaluate them separately as a cold-start task.

## 3. Models: from popularity to heterogeneous GNNs

We compare three levels of models, all scored with exactly the same candidates, splits and
metrics.

**Baselines (no learning).**

- **Popularity**: rank artists by how many MoMA exhibitions they have had. Preferential attachment
  ("the famous get more famous") is a strong baseline in art, so beating it is the first bar.
- **Recency-weighted popularity**: the same, but recent shows count more.
- **Curator collaboration**: how many past shows the artist shared with this exhibition's
  curators. This is the curator hypothesis in its simplest, most transparent form.
- **Common neighbors, Adamic–Adar and Node2Vec** [8] on the artist–curator co-occurrence graph.

**Homogeneous GNNs.** Artists are connected if they exhibited together. **GraphSAGE** [9] averages
over a node's neighbors:

h_v^(k) = σ( W^(k) · [ h_v^(k−1) ‖ AGG({ h_u^(k−1) : u ∈ N(v) }) ] )

**GAT** [10] instead learns attention weights over neighbors. There are no exhibition nodes in
this graph, so a small MLP embeds the new exhibition from its metadata.

**Heterogeneous GNNs.** Artists, exhibitions and curators are separate node types connected by
four relations: *participates*, *has_artist*, *curates* and *curated_by*. Our primary model is
**R-GCN** [11], which learns a separate weight matrix for every relation type r:

h_v^(k+1) = σ( W_0 h_v^(k) + Σ_r Σ_{u ∈ N_r(v)} (1 / c_{v,r}) W_r h_u^(k) )

so "this exhibition was curated by c" and "this artist took part in e" are transformed
differently. We also try **HeteroConv** (a separate GraphSAGE per relation, combined with PyG's
`HeteroConv` [12]) and the **Heterogeneous Graph Transformer** (HGT) [13], which uses
type-dependent attention.

### Building the graph in PyG

Each snapshot becomes a PyG `HeteroData` object. Only past exhibitions contribute artist edges;
the target exhibitions contribute their features and their curator edges (simplified from the
Colab):

```python
from torch_geometric.data import HeteroData

def build_hetero(snap, feats, include_curators=True):
    g = HeteroData()
    g["artist"].x = torch.from_numpy(feats.artist(snap))         # demographics, history, collection
    g["exhibition"].x = exhibition_x(snap, feats)                 # year, duration, title embedding
    exh_artist = torch.from_numpy(snap.hist_artist)               # (exhibition, artist): PAST shows only
    g["artist", "participates", "exhibition"].edge_index = exh_artist.flip(0)
    g["exhibition", "has_artist", "artist"].edge_index = exh_artist
    if include_curators:
        g["curator"].x = torch.from_numpy(feats.curator(snap))
        exh_curator = torch.from_numpy(snap.curator_edges)        # past shows + the target shows
        g["curator", "curates", "exhibition"].edge_index = exh_curator.flip(0)
        g["exhibition", "curated_by", "curator"].edge_index = exh_curator
    return g
```

Node features are computed only from information available at the cutoff:

- **artists**: gender, nationality, birth year, the number of prior exhibitions, years since the
  first and the most recent one, and the works MoMA had acquired so far (27 features);
- **exhibitions**: year, log duration, and a 32-dimensional embedding of the title from a
  sentence transformer (MiniLM [15], reduced with PCA);
- **curators**: demographics and curating history.

### Letting the model recognize curators

One design choice turned out to matter. A curator's features (gender, nationality, number of
shows) say little about *which* curator they are, so two curators can look identical. We add a
learned embedding per curator on top of the projected features, initialized at zero so that a
curator never seen in training starts from features alone:

```python
class TypeProjection(nn.Module):
    """Project each node type to `hidden` dims; curators also get a learned identity embedding."""
    def __init__(self, in_dims, hidden, num_ids):
        super().__init__()
        self.lins = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dims.items()})
        self.ids = nn.ModuleDict({t: nn.Embedding(n, hidden) for t, n in num_ids.items()})
        for emb in self.ids.values():
            nn.init.zeros_(emb.weight)

    def forward(self, x_dict):
        return {t: self.lins[t](x) + (self.ids[t].weight if t in self.ids else 0)
                for t, x in x_dict.items()}
```

### Three layers: from a curator to the artists they know

Why three layers? Consider the information the new exhibition needs. Its only edge is to its
curator. After one layer, the exhibition's embedding contains the curator. After two, it contains
the curator's earlier exhibitions. After three, it contains the artists in those exhibitions,
which is exactly the "curator collaboration" signal, now learned and weighted rather than counted.

![Message passing](figures/fig_message_passing.gif)
*How three rounds of message passing let a new exhibition "see" the artists its curator has
worked with.*

The R-GCN encoder runs PyG's `RGCNConv` over all node types at once, with residual connections
(lightly simplified):

```python
from torch_geometric.nn import RGCNConv

class RGCNEncoder(nn.Module):
    def __init__(self, in_dims, edge_types, hidden=64, layers=3, dropout=0.2, num_ids=None):
        super().__init__()
        self.node_types, self.edge_types = list(in_dims), list(edge_types)
        self.proj = TypeProjection(in_dims, hidden, num_ids or {})
        self.convs = nn.ModuleList(RGCNConv(hidden, hidden, num_relations=len(edge_types))
                                   for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        h = self.proj(g.x_dict)
        # Stack all node types into one matrix; remember where each type starts.
        offsets = dict(zip(self.node_types, np.cumsum([0] + [len(h[t]) for t in self.node_types])))
        x = torch.cat([h[t] for t in self.node_types])
        edge_index, edge_type = [], []
        for rel, (src, name, dst) in enumerate(self.edge_types):
            ei = g[src, name, dst].edge_index
            edge_index.append(torch.stack([ei[0] + offsets[src], ei[1] + offsets[dst]]))
            edge_type.append(torch.full((ei.shape[1],), rel))
        edge_index, edge_type = torch.cat(edge_index, 1), torch.cat(edge_type)

        x = self.dropout(torch.relu(x))
        for conv in self.convs:                          # relation-specific message passing
            x = x + self.dropout(torch.relu(conv(x, edge_index, edge_type)))
        out = {t: x[offsets[t]:offsets[t] + len(h[t])] for t in self.node_types}
        return out["artist"], out["exhibition"]
```

### Scoring and training

A two-tower decoder turns embeddings into scores: an MLP for exhibitions, an MLP for artists, a
dot product, and a per-artist bias:

```python
class TwoTowerDecoder(nn.Module):
    def forward(self, h_artist, h_exhibition):
        # [exhibitions, artists] score matrix
        return self.exhibition(h_exhibition) @ self.artist(h_artist).T + self.bias(h_artist).T
```

We train with **Bayesian Personalized Ranking** (BPR) [14]: every true (exhibition, artist) pair
should score higher than 20 sampled artists who were not in the show.

```python
def bpr_loss(scores, labels, num_neg=20):   # simplified; the Colab weights exhibitions equally
    t_idx, c_idx = labels.nonzero(as_tuple=True)                  # true (exhibition, artist) pairs
    neg = torch.randint(0, labels.shape[1], (len(t_idx), num_neg))
    valid = (~labels[t_idx[:, None], neg]).float()                # drop accidental positives
    diff = scores[t_idx, c_idx][:, None] - scores[t_idx[:, None], neg]
    return -(F.logsigmoid(diff) * valid).sum() / valid.sum()
```

Each epoch takes one Adam step per rolling training snapshot (learning rate 0.005, 64 hidden
dimensions, 3 layers, dropout 0.2). We keep the epoch with the best validation MAP@20 and stop
after 10 evaluations without improvement.

## 4. The key experiment: take the curators away

A model with curators beating a model without them could mean two different things:

1. the specific curator of an exhibition is informative ("Lieberman tends to show printmakers"),
   or
2. curator nodes simply add connectivity, letting messages travel between exhibitions that would
   otherwise be far apart.

To separate them, we train R-GCN on three versions of the graph:

| variant | what the model gets |
|---|---|
| **full** | the real curators |
| **none** | no curator nodes at all |
| **shuffled** | curators randomly reassigned to exhibitions *within the same decade* |

Shuffling keeps every curator's number of shows and every exhibition's number of curators, so the
graph's shape is preserved, but the identities are wrong. If shuffled curators help as much as
real ones, the gain is just connectivity. The shuffle is a few lines of pandas:

```python
def with_shuffled_curators(self, seed):
    rng = np.random.default_rng(seed)
    edges = self.curator_edges.copy()
    decade = (self.exhibitions.loc[edges["exh_id"], "begin"].dt.year // 10).to_numpy()
    exh = edges["exh_id"].to_numpy().copy()
    for d in np.unique(decade):                  # permute exhibitions within each decade
        idx = np.flatnonzero(decade == d)
        exh[idx] = exh[rng.permutation(idx)]
    edges["exh_id"] = exh
    return replace(self, curator_edges=edges.drop_duplicates())
```

Because single training runs vary, we train **10 seeds** each of R-GCN with and without curators,
5 with shuffled curators, and 3 of every other model. In total that is 172 trained GNNs. We
compare models with a **two-level bootstrap** that resamples both the test exhibitions and the
training seeds. We fixed the full-versus-none comparison as our primary test in advance; everything
else is secondary.

## 5. Results

### Graphs beat popularity, and exhibitions should be nodes

![Main results](figures/main_map20.png)
*MAP@20 on the 748 curated test exhibitions, averaged over the four decades. Bars show the spread
over training seeds.*

Popularity is a strong baseline: ranking by past exhibitions alone gives MAP@20 = 0.072, and
weighting recent shows more gives 0.078. Learned graph models beat both:

- artist-only GraphSAGE and GAT reach 0.084 and 0.086;
- R-GCN on the heterogeneous graph *without* curators reaches 0.094;
- with curators, R-GCN, HeteroConv and HGT all land at 0.096 to 0.097. The choice of
  heterogeneous architecture matters much less than the choice of graph.

Two comparisons isolate where the gains come from. Representing exhibitions as nodes, instead of
collapsing them into artist–artist edges, adds +0.009 MAP@20. Message passing adds +0.020 over an
MLP that sees exactly the same node features. Prior benchmarking found that heterogeneous GNNs do
not necessarily beat simpler homogeneous ones [5]. Here, explicitly representing exhibitions
clearly helps.

A transparent two-line heuristic is worth noting too. Ranking artists by how often they have
shown with the exhibition's curator (0.089) beats popularity, GraphSAGE and GAT.

### Do curators add anything on top?

![Seed-aware ablations](figures/fig_ablations_seed_aware.png)
*Differences in MAP@20 with 95% confidence intervals that resample both the test exhibitions
and the training seeds.*

**Our primary test is R-GCN with curators against R-GCN without them.** The gain is +0.0042 MAP@20
(0.098 vs 0.094, about 4%), with a 95% CI of [−0.001, +0.010]. That is suggestive, but not
significant.

This is where seeds mattered. If we had only resampled exhibitions, the CI would have been
[+0.001, +0.008], a confident "yes". But single training runs vary about as much as the gap
itself: from 0.093 to 0.103 with curators and from 0.089 to 0.097 without. With five seeds per
model we first saw a cleaner-looking result. Doubling to ten shrank the estimate from +0.0055 to
+0.0042.

The **shuffle test** is clearer:

- real curators beat curators shuffled within the same decade by +0.0065 ([+0.001, +0.013]);
- shuffled curators are no better than no curators at all.

So when curators help, it is because of *who* curated *what*, not because curator nodes add
connectivity to the graph. A placebo check agrees: on the exhibitions with *no* recorded curator,
the curator model does no better than the model without curators (0.101 vs 0.103).

### Curators help where they have worked with the artists before

Why is the average gain so small? Curator information can only help if there is a path from the
exhibition's curator to a true artist through an earlier show. That turns out to be true for only
**54%** of curated test exhibitions. In the rest, the curator is new to MoMA's records or has
never worked with any of the returning artists.

![Curator link](figures/fig_curator_link.png)
*The same comparisons, split by whether one of the exhibition's curators had previously exhibited
one of its true artists. (We use the true artists only to define the split; the models never see
it.)*

The picture is sharp:

- where such a link exists, curators add **+0.0096** MAP@20 ([+0.002, +0.018]), and real curators
  beat shuffled ones by +0.011;
- where it does not, both differences are essentially zero.

The simple curator heuristic behaves the same way: +0.034 over popularity with a link, slightly
worse than popularity without one. The curator signal is real but sparse. It lives in the half of
exhibitions where a curator returns to artists they know.

We also took each of the 40 trained curator models and deleted *only* the test exhibition's own
curator edges before re-scoring it. The share of true artists in the top 50 drops from 0.245 to
0.240 overall, and from 0.268 to 0.250 in the 1980s. The models lean on the target's curator, but
modestly.

### When and for whom

The curator effect is a late-century phenomenon:

| test decade | exhibitions with a recorded curator | R-GCN gain from curators |
|---|---|---|
| 1950s | 66% | −0.0002 |
| 1960s | 72% | −0.0002 |
| 1970s | 85% | +0.0038 |
| 1980s | 85% | +0.0111 |

It grows as MoMA's curator records become more complete. Because coverage and decade move
together, we cannot tell whether curators mattered more in the 1980s or are just better recorded.

![Subgroups](figures/subgroups.png)
*Change in the share of true artists ranked in the top 50, for R-GCN with vs without curators
(blue) and for the curator heuristic vs popularity (gray).*

For R-GCN, the gain from curators is small in every group: about +0.007 for established artists
and for men (significant only for men), and indistinguishable from zero for emerging artists and
for women. The transparent
heuristic tells a more striking story. Ranking by curator collaboration instead of popularity
lifts women's hit rate by **+0.155**, because popularity almost never puts them in the top 50, and
lifts American artists by +0.10, at the expense of Western Europeans (−0.035). Studies of museum
collections find that women are a small minority of the artists represented [4]. Our heuristic
suggests that, in MoMA's history, specific curators' working relationships were one route by which
women artists returned.

### Case studies

Back to the opening example. Averaged over ten training seeds, these are the artists whose rank
improves most when the model knows the curator, among those it then places in its top 50:

![Case studies](figures/case_studies_T1960.png)
*Curator paths behind the largest gains: the target exhibition, its curator, the artist's earlier
MoMA shows with that curator, and the artist.*

All three are in *Portraits from the Museum Collection* (1960). Lieberman had already shown Max
Beckmann in six exhibitions, mostly of prints, and Raoul Dufy in four. Knowing the curator moves
Beckmann from rank 144 to 42, Dufy from 190 to 48 and Constantin Brancusi from 112 to 25. These are
exactly the three-hop paths the message-passing GIF above illustrates.

### Debuts remain hard

Ranking the artists who make their MoMA debut in the test decade is much harder. Every model stays
near MAP@20 = 0.01, against 0.004 for random. Graph models beat a feature-only MLP
(+0.002, [+0.001, +0.004]), but curators add nothing measurable here. A curator's history cannot
point to an artist who has no history.

## 6. What we learned

- **Curators carry specific, real signal about who gets shown.** It is concentrated where a
  curator returns to artists they have worked with, and in the decades where MoMA recorded curators
  most completely.
- **The average gain on top of a strong graph model is small**, and confidence intervals that
  ignore training seeds overstate it. For small effects, train many seeds and resample them.
- **Representation matters more than architecture.** Modeling exhibitions as nodes gave a larger
  and more robust gain than adding curators. R-GCN, HeteroConv and HGT performed about the same.
- **Let the model recognize identities.** Without a learned embedding per curator, curators look
  alike and an earlier version of our setup found no curator effect at all.

There are limits to what this can show. The task is retrospective: it conditions on the curator
MoMA recorded, which is missing for a third of exhibitions, and it cannot say when a curator was
chosen. Everything here measures predictive information, not influence: a curator who returns to
the same artists may be following taste, a department's holdings or the market, not creating
reputations.

## Try it yourself

Everything runs in four self-contained Colab notebooks. Each installs its own dependencies and
downloads the data:

1. [Data and EDA](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/notebooks/01_data_eda.ipynb):
   cleaning, curator coverage and sparsity (about 1 minute).
2. [Baselines](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/notebooks/02_baselines.ipynb):
   popularity, curator collaboration, common neighbors, Adamic–Adar and Node2Vec (about 12
   minutes).
3. [GNNs](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/notebooks/03_gnn.ipynb):
   every model, the leakage check and the curator ablations. The full grid takes hours on a CPU;
   set `FETCH_RESULTS = True` to load our saved runs instead.
4. [Analysis](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/notebooks/04_analysis.ipynb):
   every table and figure in this post, in a couple of minutes.

The code is also on [GitHub](https://github.com/xinyuezhang-shirley/cs224w-project).

## References

[1] Fraiberger, S. P., Sinatra, R., Resch, M., Riedl, C., & Barabási, A.-L. (2018). Quantifying
reputation and success in art. *Science*, 362(6416), 825–829.

[2] Braden, L. E. A. (2021). Networks created within exhibition: The curators' effect on
historical recognition. *American Behavioral Scientist*, 65(1), 25–43.

[3] Braden, L. E. A., & Teekens, T. (2020). Historic networks and commemoration: Connections
created through museum exhibitions. *Poetics*, 81, 101446.

[4] Topaz, C. M., et al. (2019). Diversity of artists in major U.S. museums. *PLOS ONE*, 14(3),
e0212852.

[5] Lv, Q., et al. (2021). Are we really making much progress? Revisiting, benchmarking, and
refining heterogeneous graph neural networks. *KDD*, 1150–1160.

[6] The Museum of Modern Art. MoMA Exhibition History, 1929–1989.
https://github.com/MuseumofModernArt/exhibitions

[7] The Museum of Modern Art. MoMA Collection.
https://github.com/MuseumofModernArt/collection

[8] Grover, A., & Leskovec, J. (2016). node2vec: Scalable feature learning for networks. *KDD*,
855–864.

[9] Hamilton, W. L., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large
graphs. *NeurIPS*.

[10] Veličković, P., et al. (2018). Graph attention networks. *ICLR*.

[11] Schlichtkrull, M., et al. (2018). Modeling relational data with graph convolutional
networks. *ESWC*, 593–607.

[12] Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric.
*ICLR Workshop on Representation Learning on Graphs and Manifolds*.

[13] Hu, Z., Dong, Y., Wang, K., & Sun, Y. (2020). Heterogeneous graph transformer. *WWW*,
2704–2710.

[14] Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). BPR: Bayesian
personalized ranking from implicit feedback. *UAI*, 452–461.

[15] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT
networks. *EMNLP*.

*All figures are our own.*
