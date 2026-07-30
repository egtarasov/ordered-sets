# Top-k Lazy FCA: Ranking Local Pattern-Structure Candidate Classifiers

A big research-oriented homework for the **Ordered Sets for Data Analysis**
course.

This is a standalone project on lazy classification with Formal Concept Analysis
and pattern structures. The main idea is to generate local candidate classifiers
for a query object, score them with several interestingness metrics, and keep
only a small set of useful candidates for prediction and explanation.

Pattern structures are not limited to numerical data. Object descriptions may be
sets of binary attributes, interval vectors, sets of tags, textual features,
sequences, graphs, or mixed product descriptions with several components.
Interval pattern structures are a convenient first example, but they are not a
mandatory choice.

## Task Description

You need to solve a binary classification task on an open dataset. The main
method is Lazy FCA / Lazy Pattern-Structure Classification with ranked local
candidate classifiers.

For every query object:

1. Choose a description language: binary attributes, intervals, sets, textual
   features, graphs, or mixed descriptions.
2. Generate local candidate classifiers or premise candidates.
3. Compute candidate characteristics: support, purity, counterexamples, locality,
   description size, and other ranking metrics.
4. Choose a top-k candidate selection strategy.
5. Predict the query class using the selected candidates.
6. Study how quality and interpretability change for different values of k and
   different selection strategies.

Main research question:

```text
Can a large set of local candidate classifiers be replaced by a small top-k set
while preserving classification quality and producing inspectable local evidence?
```

## Learning Goals

After completing the project, you should be able to:

1. Formulate classification through object descriptions and a meet operation.
2. Implement lazy generation of candidate classifiers.
3. Distinguish a candidate classifier or premise candidate from a strict formal
   FCA hypothesis.
4. Compute supporters and opposers for a candidate.
5. Use interestingness measures for candidate ranking.
6. Compare different top-k selection strategies.
7. Analyze the tradeoff between F1-score, runtime, and explanation compactness.

## To-do List

### Basic solution

- [ ] Find an open dataset for binary classification.
- [ ] Describe the data types and choose a suitable description space.
- [ ] Perform EDA: dataset size, feature types, missing values, class balance,
      feature distributions or frequencies.
- [ ] Create a train/test split with a fixed `random_state`.
- [ ] Implement the meet operation for the selected description type.
- [ ] Implement local candidate generation for a query object.
- [ ] Implement at least two candidate-ranking metrics.
- [ ] Implement at least one top-k selection strategy.
- [ ] Run experiments for `k = 1, 3, 5, 10`.
- [ ] Compare the method with standard machine-learning baselines.
- [ ] Prepare a PDF report and a short presentation.

### Good solution

- [ ] Compare a shared candidate pool with per-class candidate pools.
- [ ] Add random top-k pruning as a ranking baseline.
- [ ] Implement at least five ranking metrics.
- [ ] Repeat the experiment over several train/test splits.
- [ ] Plot F1-score as a function of k.
- [ ] For 3-5 test objects, show the retained top-k candidates and explain them.
- [ ] Compare explanation compactness with a decision tree, kNN, Random Forest,
      or XGBoost.

### Excellent solution

- [ ] Test the method on two or three datasets.
- [ ] Speed up candidate coverage computation.
- [ ] Add constraints on description size: intent length, interval width,
      subgraph size, sequence length, or number of tokens.
- [ ] Study ranking stability under different train/test splits.
- [ ] Propose your own ranking metric.
- [ ] Add abstention when top-k candidates provide weak or contradictory
      evidence.

## Submission

The repository must be standalone. It should not require code from other student
projects unless that dependency is explicitly documented.

Your repository should contain:

- working code;
- one main notebook with a reproducible experiment;
- a PDF report;
- a short presentation;
- `README.md` or `README_EN.md` with reproduction instructions;
- `requirements.txt` or `pyproject.toml`.

The report should explain every important design choice: dataset selection,
description language, missing-value handling, evaluation metric, ranking metrics,
retained-candidate budget k, top-k selection strategy, comparison with baselines,
and interpretability analysis.

## Recommended Repository Structure

```text
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   └── 03_topk_lazy_fca.ipynb
├── src/
│   ├── data.py
│   ├── descriptions.py
│   ├── pattern_structure.py
│   ├── candidate_generation.py
│   ├── ranking_metrics.py
│   ├── topk_selection.py
│   ├── baselines.py
│   └── evaluation.py
├── reports/
│   ├── report.pdf
│   └── presentation.pdf
├── requirements.txt
└── README.md
```

## Description Spaces

You may choose one of several variants.

### Binary Descriptions

If an object is represented by a set of binary attributes, the meet operation is
set intersection:

```text
d_1 meet d_2 = d_1 intersection d_2
```

This option is closest to classical FCA. It is suitable for binarized tabular
data, one-hot encoded categories, texts represented as bag-of-words, or tag
sets.

### Interval Descriptions

For a numerical object `x = (x_1, ..., x_d)`, you may use an interval pattern
structure:

```text
delta(x) = ([x_1, x_1], ..., [x_d, x_d])
```

For a query object `q` and a source object `s`:

```text
d(q, s)_j = [min(q_j, s_j), max(q_j, s_j)]
```

This is the smallest interval box containing `q` and `s`. It is suitable for
medical, financial, biometric, and other numerical datasets.

### Set-Valued and Textual Descriptions

If an object is described by tokens, tags, categories, or keywords, use set
intersection. For text, the description may be a set of important words or
n-grams after filtering rare features. A candidate then explains the decision
through common textual components.

### Sequences and Graphs

For sequences, you may use common subsequences, event patterns, or simplified
n-gram representations. For graphs, you may use common subgraphs or simpler
projections: vertex labels, edge labels, short paths, or small graph fragments.
These variants are computationally harder, so constraints on description size
are especially important.

### Mixed Descriptions

You may define a product pattern structure: one component may be interval-based,
another categorical, another set-valued. The meet operation is computed
component-wise. The report must describe every component and its generalization
order.

## Candidate Generation

Let the training set be:

```text
T = {(x_i, y_i)}_{i=1}^n, y_i in {0, 1}
```

For a query object `q` and a training source object `s`, build a local candidate
classifier:

```text
z(q, s, c) = (delta(q) meet delta(s), c)
```

where `c` is the class of `s`. In a more general variant, the source may be a
small group of same-class objects:

```text
z(q, S, c) = (delta(q) meet meet_{s in S} delta(s), c)
```

Group-based candidates are usually more general and may have larger support,
but they are harder to generate. You may sample groups randomly, use nearest
neighbors, or build groups from objects with similar descriptions.

For a candidate `z` with class `c`, compute:

```text
tp(z) = number of class-c training objects covered by z
fp(z) = number of non-class-c training objects covered by z
fn(z) = number of class-c training objects not covered by z
tn(z) = number of non-class-c training objects not covered by z
```

Class-c covered objects are the candidate's **supporters**. Covered objects from
other classes are **opposers** or counterexamples.

## Top-k Selection Strategies

You are not required to use one fixed selection strategy. Choose one or several
strategies and justify the choice.

### Shared Candidate Pool

All candidates from all classes are merged and ranked together. Advantage:
strong candidates compete directly. Drawback: on imbalanced data, one class may
occupy most of the top-k list.

### Per-Class Candidate Pools

Select top-k or top-r candidates separately for every class, then aggregate the
selected candidates. Advantage: every class is represented. Drawback: weak
class-specific candidates may be retained only because of the quota.

### Class-Normalized Ranking

Normalize a candidate score relative to the score distribution inside its class,
for example by rank percentile. This helps compare classes whose raw scores have
different scales.

### Two-Stage Selection

First filter candidates within every class, for example keep top-20 per class.
Then put the remaining candidates into a shared pool. This is often a compromise
between class balance and direct candidate competition.

### Abstention Option

The classifier may abstain when top-k candidates are too weak, too contradictory,
or below a minimum purity threshold. If you use abstention, report the abstention
rate separately.

## Ranking Metrics

You must implement several ranking metrics. Below are recommended options.

### Candidate Precision

```text
precision(z) = tp(z) / (tp(z) + fp(z))
```

This measures class purity of the covered region.

### Support

```text
support(z) = tp(z) / P_c
```

where `P_c` is the number of training objects of class `c`.

### Lift

```text
lift(z) = precision(z) / prior(c)
```

This compares candidate purity with the class prior.

### Locality

Locality depends on the selected description space. For intervals, you may
penalize wide intervals. For sets, you may use Jaccard similarity between the
candidate and the query. For text, cosine similarity between TF-IDF vectors may
be appropriate. For graphs, locality may be based on normalized common-fragment
size or retained label counts.

### Hybrid Scores

You may combine purity and locality:

```text
score(z) = precision(z) * locality(z)
```

For interval descriptions, locality can be query similarity; the resulting score
may be called query-weighted precision. This is only one example of a hybrid
metric, not a required choice.

### Custom Metrics

You may propose your own metric, for example:

```text
score(z) = precision(z) * locality(z) * log(1 + tp(z))
```

or add a penalty for overly broad, long, or complex descriptions.

## Experimental Protocol

Minimum protocol:

- one open dataset;
- stratified train/test split;
- fixed `random_state`;
- main classification metric: F1-score;
- additional metrics: accuracy, precision, recall;
- retained-candidate budgets: `k = 1, 3, 5, 10`;
- at least two ranking metrics;
- at least one top-k selection strategy;
- comparison with kNN, logistic regression, decision tree, and Random Forest or
  XGBoost.

Extended protocol:

- 3-10 train/test splits;
- confidence intervals or standard deviations;
- several datasets or several description spaces;
- comparison of shared and per-class pools;
- random top-k pruning;
- runtime analysis;
- generated-candidate and retained-candidate counts.

## Interpretability Analysis

For selected test objects, show:

- original object description;
- predicted class;
- selected top-k strategy;
- retained top-k candidates;
- for each candidate: class, `tp`, `fp`, `precision`, `support`, locality, final
  score;
- candidate description in a readable form;
- natural-language interpretation of why the candidate supports its class;
- whether there are supporters and opposers, and how they differ.

If you use interval pattern structures, show the intervals. If you use sets or
texts, show common attributes, words, or n-grams. If you use graphs, show the
common subgraph or a readable projection of it.

## Baseline Models

Recommended baselines:

- k-nearest neighbors;
- logistic regression;
- SVM;
- decision tree;
- random forest;
- XGBoost or CatBoost.

The comparison must be fair: identical train/test splits, identical labels, and
the same evaluation metric. If different models require different preprocessing,
describe it explicitly.

## Typical Mistakes

- Using accuracy only on an imbalanced dataset.
- Calling every candidate classifier a formal FCA hypothesis.
- Claiming that a shared pool is the only correct selection strategy.
- Not comparing the selected strategy with an alternative.
- Selecting the best k on the test set and presenting it as a validated
  hyperparameter.
- Reporting only F1-score without retained-candidate counts.
- Presenting dozens of rules and calling the result interpretable.
- Forgetting random top-k pruning as a baseline.
- Not fixing random seeds.

## Check Questions

1. What is a candidate classifier in Lazy FCA?
2. How does a candidate classifier differ from a formal hypothesis?
3. Which description types can be used in pattern structures?
4. How does a shared candidate pool differ from per-class candidate pools?
5. Why is random top-k a useful baseline?
6. How does interpretability change as k increases?
7. Which ranking metrics are suitable for imbalanced datasets?
8. What does `fp = 0` mean for a candidate?
9. When can a singleton candidate be a useful explanation?
10. How can you test ranking stability?

## Recommended References

- B. Ganter, R. Wille. *Formal Concept Analysis: Mathematical Foundations*.
- B. Ganter, S. O. Kuznetsov. *Pattern Structures and Their Projections*.
- S. O. Kuznetsov. *Pattern Structures for Analyzing Complex Data*.
- S. O. Kuznetsov. *Fitting Pattern Structures to Knowledge Discovery in Big
  Data*.
- A. Masyutin, Y. Kashnitsky, S. O. Kuznetsov. *Lazy Classification with
  Interval Pattern Structures: Application to Credit Scoring*.
- M. Kaytoue, S. O. Kuznetsov, A. Napoli. *Revisiting Numerical Pattern Mining
  with Formal Concept Analysis*.