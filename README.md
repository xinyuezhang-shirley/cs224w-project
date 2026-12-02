# Six Degrees of MoMA

**Open [`six_degrees_of_moma.ipynb`](six_degrees_of_moma.ipynb) to run the project:
[Open in Colab](https://colab.research.google.com/github/xinyuezhang-shirley/cs224w-project/blob/main/six_degrees_of_moma.ipynb).**
It is a single notebook with all of the code behind the blog post, from downloading the data to
every table and figure.

This is a Stanford CS224W project by Shirley Zhang, Alexis Tuchinda and Sheryl Chen. It studies
temporal link prediction on MoMA's Exhibition History (1929–1989): given an exhibition's recorded
curators, its metadata and the exhibition network before a cutoff year, rank the artists who have
shown at MoMA before by how likely they are to take part. The main question is how much curator
relationships add beyond an artist's past exhibition record.

## Running the notebook

Run all cells from top to bottom. From an empty folder, the whole notebook took about 4 minutes
on a laptop CPU, most of it for Node2Vec. Colab's CPUs are slower, so allow more time there. A GPU
is optional and only speeds up training.

- `TRAIN_GNNS = False` (the default) downloads the saved results of all 172 GNN runs from this
  repository instead of training them, which takes hours on a CPU. The saved results are the
  per-exhibition metrics, true-artist ranks, validation histories and test-time curator removal
  results. Model weights (`.pt` files) are not in the repository.
- `TRAIN_GNNS = True` retrains every run with the same code. Retrained models can differ slightly
  in floating point from the saved ones, even on the same machine.
- The baselines are recomputed on every run and reproduce the saved results exactly.
- `USE_DRIVE = True` keeps data and results in `MyDrive/moma-project` on Colab across sessions.
- Figures for the blog post are written to `figures/`.

## Repository layout

| path | contents |
|---|---|
| `six_degrees_of_moma.ipynb` | the notebook: data, splits, baselines, GNNs, training, analysis and blog figures |
| `medium_draft.md` | draft of the Medium post |
| `figures/` | every figure used in the post, written by the notebook |
| `results/` | saved outputs of every run (`eda/`, `baselines/`, `gnn/`, `analysis/`) |
| `tests/` | tests that execute the notebook's own code cells |
| `old_version_notebooks/` | the older four-notebook version of the same code, kept for reference |

## Running locally and testing

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
jupyter lab six_degrees_of_moma.ipynb
python -m pytest          # 38 tests, under a minute once the data is cached
```

The tests execute the notebook's code cells up to the training runs (see `tests/conftest.py`), so
they test exactly what runs in Colab. They cover cleaning on a hand-made example and the real table
sizes, the absence of temporal leakage in every split, time-aware features, metrics on
hand-computed examples, the bootstrap, each baseline, a forward and backward pass of every model,
and saving and resuming runs. One test checks that the shared cells of the older four notebooks are
still identical to each other.

## Data

- **Exhibitions**: [MoMA Exhibition History](https://github.com/MuseumofModernArt/exhibitions),
  pinned to commit `5e1ce97`. After cleaning there are 1,787 exhibitions, 11,273 artists and 316
  curators. MoMA's README lists 1,788 exhibitions; two of its rows are identical (a 1987 gallery
  listing with no participants), and our exhibition key merges them. The 11,273 artists are the
  constituents credited with the Artist role at least once, including institutions. MoMA's figure
  of 11,550 constituents counts every role.
- **Collection**: [MoMA Collection](https://github.com/MuseumofModernArt/collection)
  `Artworks.csv`, used only for acquisition dates and pinned to commit `51a140d` (October 27,
  2026), because the repository updates weekly. 4,423 of the exhibited artists have works in the
  collection, matched by MoMA ConstituentID.

## Design decisions

- **Exhibition identity.** ExhibitionID is missing for about 430 rows, and the number "No#" covers
  about 50 different exhibitions, so exhibitions are keyed on (number, title, begin date).
  Constituents without a ConstituentID are keyed by display name.
- **Roles.** An individual with `ExhibitionRole == "Curator"` becomes a curator node (316 curators,
  recorded on 1,204 exhibitions). Institutions listed as curators, installers, designers, judges,
  arrangers and preparers count as "other" and are not modeled. The mapping is `CFG["roles"]`.
- **Snapshots.** A snapshot contains all edges of exhibitions that began before `history_end`, plus
  the curator edges and metadata of its target exhibitions. Target artist edges are labels only.
  Candidates are the artists with at least one exhibition in the history, and history and
  collection features are recomputed from each snapshot's visible past.
- **Splits for cutoff T** (T ∈ 1950, 1960, 1970, 1980). Validation targets are [T−5, T) with
  history before T−5, and test targets are [T, T+10) with history before T. Training uses rolling
  pseudo-cutoffs t < T−5 with targets in [t, t+5), so every training example has the same form as
  the test task.
- **Primary evaluation subset.** Test exhibitions with a recorded curator and at least one
  returning artist.
- **Cold start.** The same test exhibitions rank only the artists who debut at MoMA in the test
  decade. Knowing who debuts somewhere in the decade is an oracle assumption; predicting where is
  the task.
- **Curator ablations.** `none` drops the curator node type, and `shuffled` permutes
  curator→exhibition assignments within each decade, which keeps every curator's and every
  exhibition's degree. Exhibition features exclude curator counts, so `none` cannot recover
  curator information through them.
- **Seeds.** R-GCN with and without curators (the primary comparison) uses 10 seeds, R-GCN with
  shuffled curators 5, and the other models 3. The notebook reports a paired bootstrap over test
  exhibitions and a seed-aware two-level bootstrap that also resamples training seeds; the
  seed-aware CIs are the ones to quote.
- **Unused options.** `CFG` still contains the `bce` loss, `max_group` subsampling and the `tfidf`
  title encoder. No reported run uses them, and they stay so that the saved runs keep matching the
  config.
