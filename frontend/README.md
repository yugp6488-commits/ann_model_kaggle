# ROGII Prediction Frontend

This is a standalone website-style frontend for reviewing model predictions.

## Open it

Double-click `index.html`, or use VS Code **Live Server** for the best local
experience. No Node.js installation is required.

## Use it with the model output

1. Train the model to create `artifacts_advanced/submission.csv`.
2. Open `frontend/index.html`.
3. Click **Upload submission CSV** and select that `submission.csv` file.
4. Select a test well and use **Inspect depth** to review a prediction point.
5. Click **Export CSV** to download the uploaded submission.

The website is an inspection dashboard. The actual ANN inference remains in
`rogii_ann/predict.py`, ensuring prediction logic stays reproducible in Python.
