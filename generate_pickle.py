import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

movies = {
    "title": ["Avatar", "Titanic", "Inception"],
    "overview": [
        "A marine on an alien planet",
        "A romantic ship story",
        "Dream inside dream"
    ]
}

df = pd.DataFrame(movies)

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['overview'])

indices = pd.Series(df.index, index=df['title']).drop_duplicates()

pickle.dump(df, open('df.pkl', 'wb'))
pickle.dump(indices, open('indices.pkl', 'wb'))
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
pickle.dump(tfidf_matrix, open('tfidf_matrix.pkl', 'wb'))

print("Pickle files created successfully!")