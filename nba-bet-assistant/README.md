# NBA Bet Assistant

Quick Streamlit app to explore NBA data via `nba_api`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Notes
- First API calls may be slow due to stats.nba.com rate limiting.
- Use team abbreviations like `LAL`, `BOS`, `GSW`. Season format `2024-25`.

