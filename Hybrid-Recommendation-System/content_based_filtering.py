
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class content_based_recommendiction_system:


    def __init__(self, dataset_path):


        #These store information.
        self.dataset_path = dataset_path
        self.movies = None
        self.tfidf_matrix = None
        self.movie_indices = None
        self.similarity_matrix = None


    def loaddata(self):
         self.movies = pd.read_csv(
            self.dataset_path,
            sep="::",
            engine="python",
            encoding="latin-1",
            names=["movieId", "title", "genres"])

    def prepross(self):
        self.movies["genres"]=(self.movies["genres"].fillna("").str.replace("|"," ",regex=False).str.strip())

    def build_model(self):
        self.tfidf=TfidfVectorizer()
        self.tfidf_matrix=self.tfidf.fit_transform(self.movies["genres"])

    def create_movie_mapping(self):
        self.movie_indices=pd.Series(
            self.movies.index,
            index=self.movies["title"]
        ).drop_duplicates()

    def fit(self):
        self.loaddata()
        self.prepross()
        self.build_model()
        self.create_movie_mapping()



    def recommend(self,movie_name,top_n=10):
        movie_index=self.movie_indices[movie_name]

        #calculate cosine
        scores=cosine_similarity(
            self.tfidf_matrix[movie_index],
            self.tfidf_matrix

        ).flatten()

        scores=list(enumerate(scores))

        scores=sorted(
            scores,
            key=lambda x:x[1],
            reverse=True
        )
          # Remove selected movie
        scores = [
            (index, score)
            for index, score in scores
            if index != movie_index
        ]


        top_movies=scores[:top_n]

        for index,score in top_movies:
            print(
                self.movies.iloc[index]["title"],
                ":",
                round(score,3)

            )


if __name__ == "__main__":
    recommender = content_based_recommendiction_system(
        r"D:\F1 PREDICTION\machine learning projects\hybrid recommendiction system\ml-1m\movies.dat"
    )

    recommender.fit()
    recommender.recommend("Toy Story (1995)", 10)
