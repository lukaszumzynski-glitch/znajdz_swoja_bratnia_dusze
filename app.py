import json
import streamlit as st
import pandas as pd
from pycaret.clustering import load_model, predict_model
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots




st.title('Znajdź Swoją Bratnią Duszę')
st.image('51gaO1nbhPL._UF1000,1000_QL80_.jpg')

MODEL_NAME = 'welcome_survey_clustering_pipeline_v1'

DATA = 'welcome_survey_simple_v2.csv'

CLUSTER_NAMES_AND_DESCRIPTIONS = 'welcome_survey_cluster_names_and_descriptions_v1.json'

@st.cache_data
def get_model():
    return load_model(MODEL_NAME)

@st.cache_data
def get_cluster_names_and_descriptions():
    with open(CLUSTER_NAMES_AND_DESCRIPTIONS, "r", encoding='utf-8') as f:
        return json.loads(f.read())
# dodajemy nową funkcję używa modelu json  

@st.cache_data
def get_all_participants():
    model = get_model()
    all_df = pd.read_csv(DATA, sep=';')
    df_with_clusters = predict_model(model, data=all_df)

    return df_with_clusters


with st.sidebar:
    st.header("Powiedz nam coś o sobie")
    st.markdown("Pomożemy Ci znaleść osoby, które mają podobne zainteresowania")
    age = st.selectbox("Wiek", ['<18', '25-34', '45-54', '35-44', '18-24', '>=65'])
    edu_level = st.selectbox("Wykształcenie", ['Podstawowe', 'Średnie', 'Wyższe'])
    fav_animals = st.selectbox("Ulubione zwierzęta", ['Brak ulubionych', 'Psy', 'Koty', 'Inne', 'Koti i Psy'])
    fav_place = st.selectbox("Ulubione miejsce", ['Nad wodą', 'W lesie', 'W górach', 'Inne'])
    gender = st.radio("Płeć", ['Mężczyzna', 'Kobieta'])


    person_df = pd.DataFrame([
        {
            'age': age,
            'edu_level': edu_level,
            'fav_animals': fav_animals,
            'fav_place': fav_place,
            'gender': gender
        }
    ])

model = get_model()
all_df = get_all_participants()
cluster_names_and_descriptions = get_cluster_names_and_descriptions()


predicted_cluster_id = predict_model(model, data=person_df)["Cluster"].values[0]
predicted_cluster_data = cluster_names_and_descriptions[predicted_cluster_id]

st.header(f"Najbliżej Ci do grupy {predicted_cluster_data['name']}")
st.markdown(predicted_cluster_data['description'])

same_cluster_df = all_df[all_df["Cluster"] == predicted_cluster_id]


st.metric("Liczba twoich znajomych", len(same_cluster_df))

st.header("Osoby z grupy")
age_counts = same_cluster_df["age"].value_counts().reset_index()
age_counts.columns = ["Wiek", "Liczba osób"]

fig = px.pie(
    age_counts,
    names="Wiek",
    values="Liczba osób",
    title="Rozkład wieku w grupie",
)

fig.update_layout(width=800, height=600)  

fig.update_traces(textposition="inside", textinfo="percent+label")

st.plotly_chart(fig)

### Wykształcenie
edu_counts = same_cluster_df["edu_level"].value_counts().reset_index()
edu_counts.columns = ["Wykształcenie", "Liczba osób"]

fig = px.pie(
    edu_counts,
    names="Wykształcenie",
    values="Liczba osób",
    title="Rozkład wykształcenia w grupie",
)

fig.update_traces(textposition="inside", textinfo="percent+label")

fig.update_layout(width=800, height=600)

st.plotly_chart(fig)

### ulubione zwierzę
animal_counts = same_cluster_df["fav_animals"].value_counts().reset_index()
animal_counts.columns = ["Ulubione zwierzęta", "Liczba osób"]

fig = px.pie(
    animal_counts,
    names="Ulubione zwierzęta",
    values="Liczba osób",
    title="Rozkład ulubionych zwierząt w grupie",
)

fig.update_layout(width=800, height=600)

fig.update_traces(textposition="inside", textinfo="percent+label")

st.plotly_chart(fig)

### ulubione miejsce
place_counts = same_cluster_df["fav_place"].value_counts().reset_index()
place_counts.columns = ["Ulubione miejsce", "Liczba osób"]

fig = px.pie(
    place_counts,
    names="Ulubione miejsce",
    values="Liczba osób",
    title="Rozkład ulubionych miejsc w grupie",
)

fig.update_layout(width=800, height=600)

fig.update_traces(textposition="inside", textinfo="percent+label")

st.plotly_chart(fig)


### rozkład płci
gender_counts = same_cluster_df["gender"].value_counts().reset_index()
gender_counts.columns = ["Płeć", "Liczba osób"]

fig = px.pie(
    gender_counts,
    names="Płeć",
    values="Liczba osób",
    title="Rozkład płci w grupie",
)


fig.update_layout(width=800, height=600)


fig.update_traces(textposition="inside", textinfo="percent+label")

st.plotly_chart(fig)

### podsumowanie grupy
st.header("Podsumowanie Grupy")

age_counts = same_cluster_df["age"].value_counts().reset_index()
age_counts.columns = ["Wiek", "Liczba osób"]

edu_counts = same_cluster_df["edu_level"].value_counts().reset_index()
edu_counts.columns = ["Wykształcenie", "Liczba osób"]

animal_counts = same_cluster_df["fav_animals"].value_counts().reset_index()
animal_counts.columns = ["Ulubione zwierzęta", "Liczba osób"]

place_counts = same_cluster_df["fav_place"].value_counts().reset_index()
place_counts.columns = ["Ulubione miejsce", "Liczba osób"]

gender_counts = same_cluster_df["gender"].value_counts().reset_index()
gender_counts.columns = ["Płeć", "Liczba osób"]



fig = make_subplots(
    rows=2, cols=3,
    specs=[
        [{'type': 'xy'}, {'type': 'domain'}, {'type': 'domain'}],
        [{'type': 'domain'}, {'type': 'domain'}, {'type': 'domain'}]
    ],
    subplot_titles=(
        "Rozkład wieku",
        "Rozkład wykształcenia",
        "Rozkład ulubionych zwierząt",
        "Rozkład ulubionych miejsc",
        "Rozkład płci",
        ""
    )
)


fig.add_trace(go.Histogram(x=same_cluster_df.sort_values("age")["age"]), row=1, col=1)


fig.add_trace(go.Pie(
    labels=edu_counts["Wykształcenie"],
    values=edu_counts["Liczba osób"],
    textposition="inside",
    textinfo="percent+label"
), row=1, col=2)

fig.add_trace(go.Pie(
    labels=animal_counts["Ulubione zwierzęta"],
    values=animal_counts["Liczba osób"],
    textposition="inside",
    textinfo="percent+label"
), row=1, col=3)

fig.add_trace(go.Pie(
    labels=place_counts["Ulubione miejsce"],
    values=place_counts["Liczba osób"],
    textposition="inside",
    textinfo="percent+label"
), row=2, col=1)

fig.add_trace(go.Pie(
    labels=gender_counts["Płeć"],
    values=gender_counts["Liczba osób"],
    textposition="inside",
    textinfo="percent+label"
), row=2, col=2)


fig.update_layout(
    height=800,
    width=1200,
    title_text="Analiza demograficzna grupy"
)

st.plotly_chart(fig)

if 'saved_text' not in st.session_state:
    st.session_state.saved_text = ""

st.set_page_config(layout="wide")
st.title("Wiadomość dla grupy")
st.write("Wpisz tekst poniżej i naciśnij 'Zapisz', aby zapisać go w aplikacji.")


with st.container():
    
    user_input = st.text_area(
        label="Opis:",
        value=st.session_state.saved_text,
        height=200,
        help="Wprowadź swój opis tutaj."
    )

    
    if st.button("Zapisz"):
       
        if user_input:
            st.session_state.saved_text = user_input
            st.success("Informacja została zapisana!")
        else:
            st.warning("Pole tekstowe jest puste. Wpisz coś, aby zapisać.")

st.markdown("---")
st.header("Zapisana informacja:")

if st.session_state.saved_text:
    st.write(st.session_state.saved_text)
else:
    st.info("Brak zapisanych informacji.")