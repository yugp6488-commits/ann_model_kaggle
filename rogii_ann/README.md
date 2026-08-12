# ROGII Wellbore Geology Prediction

Train and infer with:

```powershell
python -m rogii_ann.run --data-dir data --mode full
```

Outputs are written under `artifacts/`: `best_ann.pt`, figures, metrics, and
`submission.csv`. Use `--mode eda` to render the exploratory report only.

The training validation is a whole-well split: the final 30% of every
validation well is hidden, matching the competition's prediction-start setup.
