# Big Picture: Streamlit app (P3)

Python Streamlit version of our R Shiny app. It has four tabs: PCA, Data 1, Data 2 and AI.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a new GitHub repository, for example `p3-big-picture`. It can be public or private.
2. Upload everything in this folder, including `data/`. The app reads all of its data from `data/`, so the deployed app will not run without it.
3. Go to https://share.streamlit.io and sign in with GitHub. Choose **Create app**, then **Deploy a public app from GitHub**.
4. Fill in the form:
   - Repository: your repo
   - Branch: `main`
   - Main file path: `app.py`
5. Under **Advanced settings**, set the Python version to 3.11 or 3.12.
6. Click **Deploy**. The first build takes a few minutes.
7. Copy the app URL (`https://....streamlit.app`) into the submission.

Do not push changes after the deadline (Dec 7, 23:59). Every push redeploys the app.

## Files

| File | Role |
|---|---|
| `app.py` | Page setup and the four tabs |
| `common.py` | Data loader (`load_rds`), CSS and table/plot helpers |
| `tab_pca.py` | PCA tab |
| `tab_data1.py`, `data1_*.py` | Data 1 tab (Steps 0–6) |
| `tab_data2.py` | Data 2 tab (Steps 0–6) |
| `tab_ai.py` | AI tab (reads `data/ai_content.json`) |
| `data/rds/` | R results exported from the Shiny app's `.rds` files |
| `data/shoes.npy`, `data/selfcheck/` | Shoe catalogue (2000 images in one file) and self-check photos for the PCA tab |

The submission zip (P3_TeamName.zip) must contain code only, so leave `data/` out of the zip. Keep `data/` in the GitHub repo.
