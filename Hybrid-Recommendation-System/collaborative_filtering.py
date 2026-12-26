import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class collaberative_based_recommendiction:


    def __init__(self,rating_path,movies_path):

        self.rating_path = rating_path
        self.movies_path = movies_path

        self.ratings = None
        self.movies = None

        self.user_item_matrix = None
        self.normalized_matrix = None
        self.item_similarity = None

    def load_data(self):
        self.ratings = pd.read_csv(
        self.rating_path,
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"]
        )
        
        self.movies = pd.read_csv(
        self.movies_path,
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movieId", "title", "genres"]
        )




    def create_user_item_matrix(self):
        self.user_item_matrix=self.ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating"
        ).fillna(0)


    def calculate_similarities(self):
        item_user_matrix=self.user_item_matrix.T  #transpose matrix
        self.item_similarity=cosine_similarity(item_user_matrix)


        self.item_similarity=pd.DataFrame(
            self.item_similarity,
            index=item_user_matrix.index,
            columns=item_user_matrix.index
        )

    
    def recommend(self, user_id, top_n=10):

     if user_id not in self.user_item_matrix.index:
        raise ValueError("User ID not found.")

     user_ratings = self.user_item_matrix.loc[user_id]

     rated_movies = user_ratings[user_ratings > 0]

     scores = pd.Series(
        0.0,
        index=self.user_item_matrix.columns
      )

     similarity_totals = pd.Series(
         0.0,
         index=self.user_item_matrix.columns
     )

     for movie_id, rating in rated_movies.items():

         similarities = self.item_similarity[movie_id]

         scores += similarities * rating
         similarity_totals += similarities.abs()

     predicted_scores = (
        scores / similarity_totals.replace(0, np.nan)
      )

     predicted_scores = predicted_scores.drop(
        index=rated_movies.index
     )

     top_movies = predicted_scores.nlargest(top_n)

     recommendations = self.movies[
         self.movies["movieId"].isin(top_movies.index)
     ].copy()

     recommendations["score"] = recommendations["movieId"].map(
        top_movies
     )

     recommendations = recommendations.sort_values(
        by="score",
        ascending=False
     )

     return recommendations[["movieId", "title", "score"]]





   
    def fit(self):

        self.load_data()
        self.create_user_item_matrix()
        self.calculate_similarities()

        print("Collaborative Filtering system is ready!")





# Main execution
if __name__ == "__main__":

    recommender = collaberative_based_recommendiction(
        r"D:\F1 PREDICTION\machine learning projects\hybrid recommendiction system\ml-1m\ratings.dat",
        r"D:\F1 PREDICTION\machine learning projects\hybrid recommendiction system\ml-1m\movies.dat"
    )

    recommender.fit()

    recommender.recommend(user_id=1, top_n=10)


