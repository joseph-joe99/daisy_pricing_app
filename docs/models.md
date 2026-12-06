# GLMs and GBMs

## Building models

- **GLMs** are built from a formula (the default is in `daisy/data/glm_formula.csv`, and the GLMs tab takes a
  formula with one term per line). Terms use Patsy and Python syntax; the GLM engine is our own IRLS fit.
- The GLMs tab's **Builder** tab builds the formula without typing it: drag features (or click them) into the model
  terms, then choose each term's form: linear, categorical `C()`, B-spline `bs()`, natural cubic `cr()`, cyclic
  `cc()`, polynomial, log, square root, square, clip to a minimum and maximum (`np.clip`), or centred `center()`.
  A categorical term can also pick **selected levels**. Each selected level gets its own coefficient, the other levels
  are grouped as `(other)`, and the first selected level is the baseline.
- The **Formula** tab exports the formula as text (`glm_formula.txt`), one term per line. To import, choose a text
  file with one term per line (`#` comments are allowed). The formula goes into the Formula box. The Builder does not
  read imported text, so its terms stay as they were until you change them there.
  Add interactions as `a:b`, `a*b` or `a/b`, and turn the intercept off. The formula is written to the **Formula**
  tab as you build. Edits made directly in the Formula tab are not read back into the Builder.
- **GBMs** are LightGBM models. Each build setting in the GBMs sidebar has a hover message explaining it, and the
  GBM parameters table shows the same messages. Monotonicity and interaction groups come from the feature
  specification.
- The GBMs tab's **Tuning** tab searches max depth, the learning rate, leaves, min data in leaf, row and column sampling, and
  L1/L2 (leaves are capped at 2^depth when a depth is set) with Bayesian optimisation (Optuna, TPE). It uses the training rows only. **Validation** chooses how a trial is scored: **Cross-validation** (default) splits the training rows into **CV folds** (default 5) and builds one GBM per fold, each with early stopping on its own fold, scoring the mean validation loss over the folds; **Single split** holds out one **Validation share** (default 20%) instead. **Fold assignment** is chosen from a dropdown:
  - **Random** (seeded): each row goes to a random fold.
  - **Keep groups together**: every row sharing a value in the **Column** (for example a policy number) goes to the same fold.
  - **Stratified by response**: rows are spread so each fold has about the same mix of response values (useful for rare claims). Continuous responses are split into 10 bands first.
  - **Blocks by time**: the **Column** (a date or number) is cut into contiguous blocks, so each fold is a period of time. This is not forward-chaining: each block is validated with the other periods used for training.
  - **From a fold column**: each distinct value of the **Column** is one fold (at most 20). The Folds setting is ignored.
  The test rows are never used. Each trial is a full GBM build with early stopping, and the settings on the tab at the start are the first trial. A trial's score is the mean validation loss across its folds, each taken at that fold's best iteration. The trial with the lowest score wins, and its settings replace the tab's settings. Early stopping in each fold uses that fold's held-out rows, and the lowest of many scores is picked, so the winning score is a little optimistic.
  **Restore previous settings** brings the old ones back. The search method is Bayesian (TPE) or random. **Search
  ranges** sets the low and high end of each setting, and the depths to try. **Timeout** stops the search after this many
  seconds (a trial already running finishes first). Whether it finishes, times out or fails, the best settings found are
  saved as a zip in the project's `tuning_results/` folder. **Stop and save** ends a run after its current trial and saves the best so far; so does closing the browser tab or pressing Ctrl+C in the terminal. While a run is in progress, a checkpoint with the best so far is kept in the same folder, with the best settings (JSON), every trial (CSV) and the validation loss plot (HTML).
- Each model shows metrics, a lift chart with its Lorenz curve, predictions, and importance.
The gamma objective needs a response above 0 on every row. If a gamma GBM or GLM finds rows with a zero, negative or
missing response or weight, the app asks whether to build it without those rows. Agreeing leaves those rows out of that
model's training, test and metrics only; the data itself is not changed, and the model is named "(response > 0)". Rows with a zero weight are left out of that model too, and the dialog gives one count of the rows left out.

## Response and weight

When a weight is chosen, "Response and weight" says what the response is:

- **Total response, per unit of weight (frequency and severity models, default):** the response is a total (for
  example ClaimCount or total claim amount) and the model is fitted on response / weight, with the weight as a prior
  weight. Predictions are returned as totals, so for a frequency model they are expected claim counts. Works with any
  link.
- **Average response (already per unit):** the response is already per unit of weight, and the weight is a prior
  weight. Predictions are per unit.

The weight must be above 0 on every row: a build stops if the weight column has a zero or negative value, so remove
those rows from the data first. Models saved with the removed log-offset basis (`total`) are refused with a message
to rebuild them.

PoDE, RMSE, Within % and GINI follow the model's setting. Metrics, the lift chart and the model overview use the
weight the model was built with, so they do not change when the sidebar weight changes. The 1-way, SHAP and map
charts use the sidebar weight.

PoDE is the proportion of deviance explained on the model's own objective (gamma deviance for a gamma model,
Tweedie deviance at the model's variance power, and so on). A GLM's AIC follows the standard glm definition. For a
Poisson with a weight, the AIC is on the totals (response x weight, e.g. claim counts), and it is shown as NaN for a
weighted binomial and for quasi and Tweedie models.

## GBMs with an offset

LightGBM does not start from the average when it is given an offset, so Daisy fits the overall level first: with a
log link, log(total response / total offset) on the training rows. This level is stored as `offset_base`, shown as
"starting level (link scale)" in the GBM parameters, included in the SHAP base value, and written to
`metadata.json` in the model bundle.

An **Offset** column is an expected total (for example an expected claim count that includes the exposure). Daisy
divides it by the weight to get the per-unit starting value, so it is used together with the weight rather than
replacing it.

## Ratebooks

**Ratebook (.xlsx)** writes a base prediction and one sheet of relativities per feature. A ratebook multiplies
relativities together, so it is only offered for log-link models. Numeric features are tabulated at the min, max
and banding from the feature specification, up to 2,000 levels per feature. Beyond that the bands widen by a whole
multiple of the banding, so the levels still fall on the specified banding.

Scoring a ratebook (see [scoring](scoring.md)) multiplies the base prediction by the relativity of each feature's
level, and by the interaction factor for each interacting pair (see below). Numeric features use the band that starts
at the nearest ratebook level at or below the value, and unseen levels use a relativity of 1.

### How a ratebook is produced

Each feature is tabulated on its own, with every other feature held at its base level:

1. **Base level.** The base level comes from the feature specification if one is set. Otherwise a numeric feature
   uses its median, and a categorical feature uses its most common level.
2. **Levels.** Numeric features run from the specification's min to max in steps of its banding (the data's min and
   max fill in a missing bound, and a banding is guessed when none is set). Categorical features use their observed
   levels, sorted.
3. **Prediction.** The model predicts a base row, where every feature is at its base level, to give the base
   prediction. It then predicts a grid of rows for each feature, varying only that feature across its levels.
4. **Relativity.** Each level's relativity is its prediction divided by the base prediction.

For an additive log-link GLM without interactions this is exact, because the prediction is a product of the feature
relativities. For a GBM it is an approximation: interactions between features are not captured, so the ratebook can
differ from the model's prediction for rows that combine features.

### Interactions in a GLM ratebook

A GLM term that uses two features (for example `x * C(g)`) is written as an **interaction sheet**, named `x x g`, with
one row per pair of levels:

`factor(a, b) = prediction(a, b) / (base prediction x relativity(a) x relativity(b))`

The factor is 1 where the features do not interact. Scoring multiplies the base prediction by the one-way relativities
and by the factor for the pair of levels each row matches, so the ratebook reproduces the GLM on the grid of levels.
Between grid levels a numeric value takes the nearest band, as it does for the one-way relativities.

A term that uses three or more features cannot be written this way, so the export refuses the model. A pair sheet has
one row per combination of levels, so the export refuses any pair with more than 250,000 combinations; widen the
banding of one of the features to reduce it.

## SHAP relativities

The **SHAP Relativities** tab of a GBM shows the average effect of each band of one feature on the prediction.

1. **SHAP values.** When the GBM is built, LightGBM computes a SHAP value for each feature on each row, on the link
   scale. The "SHAP values" setting chooses how many rows get them: 10k (a sample), All or None. The rows sampled are
   kept with the model. Linear-tree models have no SHAP values.
2. **Rows.** The tab uses the SHAP rows that pass the current filters and have a weight above 0.
3. **Bands.** A numeric feature is banded with the Banding value, which starts from the specification's banding. A
   categorical feature uses its levels.
4. **Centring.** The SHAP values are centred on their weighted average over the rows used, so the average effect is
   zero on the link scale.
5. **Relativity.** For a log-link model, each centred value is turned into a relativity with exp(). Each band shows the
   weighted mean of those relativities, with its weight and count. For other links the centred values are shown as
   they are, labelled "Mean centered SHAP".

Because the centring uses the weighted average of the SHAP values, not of the relativities, the weighted average of
the relativities is not guaranteed to be exactly 1. With a 10k sample, the figures are estimates from that sample.

## Model bundles and model files

**Model bundle (.zip)** contains `model.pkl`, the complete GBM, and `metadata.json`. **Load model bundle...** on the GBMs tab reads a saved bundle (or `model.pkl`) back in, with its tables and plots. The loaded data must be the same rows as the model was built on, and the response and weight must match the app's settings; otherwise it is refused with the reason. The `model.txt` in the bundle is
the raw LightGBM booster: for a model trained with an offset, add `offset_base` from `metadata.json` to its raw
score. Only open model files you trust, because loading a pickle can run code.

## Keep only this model

In Charts, **Keep only this model** removes every other GLM and GBM from the session to save memory, after a
confirmation. Overlays built on the removed models are removed too. No files on disk are deleted.
