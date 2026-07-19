import streamlit as st
import joblib

model = joblib.load('model.pkl')
le = joblib.load('encoder.pkl')
latest_form = joblib.load('latest_form.pkl')

st.title("🏆 World Cup Match Predictor")
st.caption("Demo ML project trained on 49k+ historical international football results — not a serious outcome guarantee!")

teams = sorted(list(le.classes_))
home = st.selectbox("Home Team", teams, index=teams.index('Spain') if 'Spain' in teams else 0)
away = st.selectbox("Away Team", teams, index=teams.index('Argentina') if 'Argentina' in teams else 1)

if st.button("Predict"):
    h_enc, a_enc = le.transform([home])[0], le.transform([away])[0]
    h_gf, h_ga, h_wr = latest_form[home]
    a_gf, a_ga, a_wr = latest_form[away]

    X_pred = [[h_enc, a_enc, h_gf, h_ga, h_wr, a_gf, a_ga, a_wr]]
    probs = model.predict_proba(X_pred)[0]
    result_map = dict(zip(model.classes_, probs))

    st.subheader("Prediction")
    st.write(f"🏠 {home} win: {result_map.get('home_win', 0)*100:.1f}%")
    st.write(f"🤝 Draw: {result_map.get('draw', 0)*100:.1f}%")
    st.write(f"✈️ {away} win: {result_map.get('away_win', 0)*100:.1f}%")