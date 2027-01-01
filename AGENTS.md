# Repository push instructions

Before committing and pushing repository changes, check these generated model files:

- `backtest/pqs_quarterly/2027Q1.rejected.json`
- `backtest/_ict_quality_model_v30301.joblib`

If either file exists and has changed, include its latest version in the commit and push. Include the JSON file even when it is untracked. Stage these paths explicitly, review the staged file list, and leave unrelated temporary files and archives out of the commit.

`git push` sends commits only. Commit updated files before pushing `origin main`.
