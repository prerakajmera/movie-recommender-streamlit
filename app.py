import pandas as pd
df = pd.read_csv("tmdb_5000_credits.csv")  # rename your CSV if needed
df.head()
import ast
def extract_cast(text):
    cast_list = ast.literal_eval(text)
    return " ".join([actor['name'] for actor in cast_list[:5]])  # top 5 actors

df['cast_names'] = df['cast'].apply(extract_cast)
def extract_director(text):
    crew_list = ast.literal_eval(text)
    for member in crew_list:
        if member['job'] == 'Director':
            return member['name']
    return ""

df['director'] = df['crew'].apply(extract_director)
df['content'] = df['cast_names'] + " " + df['director']
df = df[['movie_id', 'title', 'content']]
df.head()
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words='english')
vectors = tfidf.fit_transform(df['content'])
from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(vectors)
def recommend(movie_title, n=5):
    if movie_title not in df['title'].values:
        return "Movie not found!"
    
    idx = df[df['title'] == movie_title].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
    
    return [df.iloc[i[0]].title for i in scores]
import streamlit as st

st.title("🎬 Mini Netflix Recommender")

movie = st.selectbox("Choose a movie", df['title'].values)

if st.button("Recommend"):
    recs = recommend(movie)
    for r in recs:
        st.write("👉", r)
