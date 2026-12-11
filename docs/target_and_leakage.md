# Prediction Target and Leakage Rules

This note defines the modeling question, the offline label, and the information that is allowed at recommendation time. It is the reference for chronological evaluation in `notebooks/07_model_evaluation_final.ipynb` and for future method work.

## Research question

Can a recommender provide relevant and varied movies without relying only on popular titles or failing for new users?

## Outcome / target label

Offline evaluation treats recommendation as a **ranking** problem for each user:

| Item | Definition |
|---|---|
| Candidate task | Rank movies the user has not yet rated in the training window |
| Positive / relevant item | A held-out movie with rating **≥ 4.0** |
| Negative / non-relevant item | A held-out movie with rating **< 4.0**; unrated movies are treated as non-relevant for metric calculation, not as confirmed dislikes |
| Primary ranking cutoff | Top-10 recommendations |

The 4.0 threshold follows common MovieLens relevance practice: ratings of 4 or 5 stars are treated as evidence the user liked the movie. Half-star values such as 3.5 are **not** counted as relevant under this rule.

This label is a **proxy for relevance**, not a direct measure of satisfaction with the recommender interface.

## Fair time-based split

For each user with enough ratings:

1. Sort that user’s ratings by `timestamp`, then `movieId` for stable ties.
2. Place earlier ratings in **train**.
3. Place later ratings in **validation** or **test**.
4. Build user profiles, item similarities, and matrix-factorization factors using **only training-period ratings**.
5. Score candidates and compare them with the later held-out ratings.

This is a per-user split, not a shared global time cutoff. Training ratings from other users may occur after a particular user’s held-out ratings. The protocol does not establish a fully time-consistent simulation of live recommendations.

Default project protocol (approximately 70/15/15):

| Split | Role | Allowed use |
|---|---|---|
| Train | Fit profiles / similarities / model parameters | Yes |
| Validation | Choose settings such as SVD dimensionality | Yes |
| Final test | Report final metrics once | No tuning after inspection |

If a setting was chosen after looking at test metrics, that result must be labeled exploratory and should not be presented as an untouched final estimate.

## What may be used at prediction time

Allowed when scoring recommendations for a user at time *t*:

- That user’s ratings with timestamp **&lt; t** (or from the training split in offline tests)
- Movie metadata available independently of the holdout labels (`title`, `genres`)
- Aggregate statistics computed from **training ratings only** (for example rating counts or weighted rating)
- Tags with timestamp **&lt; t**, if tags are used as features or explanations
- Collaborative / matrix-factorization signals fit on training ratings only

Not allowed:

- The user’s holdout rating for the movie being predicted
- Any rating, tag, or aggregate that was computed using future ratings relative to the split
- Test-set tuning of thresholds, rank cutoffs, or model weights
- Using the fact that a movie appears in the holdout as a feature

## Data leakage checklist

Before trusting an evaluation number, confirm:

1. **No train/test rating overlap** for the same `(userId, movieId)`.
2. **No future ratings in training features.** Item popularity, mean rating, similarities, and latent factors must come from train only.
3. **Already-seen movies are excluded** from that user’s recommendation list.
4. **Tag leakage is avoided.** If a tag timestamp is after the split point, it must not inform training features for that prediction.
5. **Validation and test roles stay separate.** Hyperparameters chosen on validation are frozen before final test reporting.
6. **Cold-start handling is explicit.** New users or thin profiles may use popularity fallback, but that rule should be documented and measured separately.

## Leakage risks specific to this project

| Risk | Why it matters | Mitigation |
|---|---|---|
| Global popularity computed on all ratings | Inflates scores with future popularity | Compute popularity from train ratings only during evaluation |
| Hybrid weight tuned on test | Overstates final quality | Tune on validation; keep an untouched final test |
| App session ratings mixed into offline metrics | Online demo behavior is not the offline split | Keep application session ratings separate from chronological evaluation |
| Using sparse tags without timestamps | Tags can be applied after a rating | Filter tags by timestamp when they enter features or explanations |
| Evaluating only heavy users | Hides failure modes for new users | Report a low-history user slice |

## Relationship to the interactive app

The web application is designed to ask a live user for genres and ratings, then returns a Top-10 list. That is a **decision-support demo**, not the offline label itself.

For the demo to stay consistent with these rules:

- Recommendations should depend only on the preferences the user has entered so far in the session.
- Explanations should cite ratings or tags that were actually available as inputs.
- Offline metrics remain the evidence for method comparison; the app shows how recommendations behave for a person.

## Metrics that match the target

Because the target is Top-10 relevance ranking, primary offline measures are:

- Recall@10
- Ranking quality (NDCG@10)
- Catalog coverage
- Novelty and diversity
- Separate results for low-history users (20 or fewer training ratings; not a test of completely new users)

Precision@10 and hit rate remain useful supporting measures. Offline scores still do not prove that users enjoy the recommendations.
