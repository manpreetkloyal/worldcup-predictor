# 🏆 World Cup Match Predictor

A machine learning demo that predicts football match outcomes (Home Win / Draw / Away Win) using historical international match data — built and deployed in one sitting to coincide with the 2026 FIFA World Cup Final.

**🔗 Live App:** https://worldcup-predictor-tz9ctpydjcsxjsif63vfrj.streamlit.app/

## Overview

This project trains a RandomForest classifier on 49,000+ historical international football matches (1872–2026) to predict match outcome probabilities based on team identity and recent form. It's deployed as an interactive Streamlit app.

**This is a demo/portfolio project, not a serious prediction tool.** Football outcomes are inherently hard to predict — professional betting markets with live team news, injuries, and player-level data still only reach ~55-60% accuracy. This project is meant to demonstrate an end-to-end ML pipeline, not compete with those systems.

## Dataset

- Source: [International football results, 1872–2017](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) (Kaggle)
- ~49,500 matches across all international competitions
- Used the most recent 8,000 matches for training (recent form is more relevant than 19th-century matches)

## Features

- Home/away team (label-encoded)
- Rolling average goals scored (last 10 matches per team)
- Rolling average goals conceded (last 10 matches per team)
- Rolling win rate (last 10 matches per team)

## Model

- **Algorithm:** RandomForestClassifier (Scikit-learn)
- **Accuracy:** 50.9% on held-out test data
- **Baseline comparison:** Always predicting "home win" achieves ~49% (majority class) - random 3-class guessing is ~33%
- Model beats the naive baseline, but modestly — reflecting how genuinely difficult outcome prediction is with limited features

## Tech Stack

- **Data processing:** Pandas
- **Model:** Scikit-learn (RandomForestClassifier)
- **Deployment:** Streamlit + Streamlit Community Cloud
- **Training environment:** Google Colab

## Known Limitations

- No neutral-venue handling — the model treats every match as if one team has home advantage, even when the actual match (like a World Cup Final) is on neutral ground
- Uses only team-level historical stats — no player data, injuries, FIFA rankings, or tournament-stage context
- Random train/test split rather than time-based split (a time-based split would better simulate real forecasting conditions)
- Team encoding uses LabelEncoder, which can imply false ordinal relationships between teams

## Future Improvements

- [ ] Add `neutral` venue as a feature
- [ ] Time-based train/test split instead of random split
- [ ] Incorporate FIFA rankings or Elo ratings
- [ ] Hyperparameter tuning (GridSearchCV)
- [ ] One-hot or embedding-based team encoding instead of LabelEncoder

## Screenshot

<img width="1046" height="522" alt="image" src="https://github.com/user-attachments/assets/8e6a4470-27b8-40a3-af19-c17c4bbc2c50" />


---

Built by [Manpreet](https://www.linkedin.com/in/manpreet-kaur-loyal-34096b360) as a weekend project timed with the World Cup 2026 Final.
