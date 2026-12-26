import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from collaborative_filtering import collaberative_based_recommendiction
from content_based_filtering import content_based_recommendiction_system


class hybrid_recommendiction_system:
    def __init__(self,ratings_path,movies_path,alpha=0.4):
        self.movies_path=movies_path
        self.ratings_path=ratings_path
        self.alpha=alpha

        self.cf=collaberative_based_recommendiction(ratings_path,movies_path)
        self.cb=content_based_recommendiction_system(movies_path)



    def normalized_score(self,scores):
        min_score=scores.min()
        max_score=scores.max()

        if min_score==max_score:
            return pd.Series(1.0,index=scores.index)

        return ((scores-min_score)/(max_score-min_score))


    def get_content_recommendiciton(self,user_id):
        user_ratings=self.cf.user_item_matrix.loc[user_id]
        rated_movies=user_ratings[user_ratings>=4]

        movie_ids = self.cb.movies["movieId"].tolist()

        movie_id_to_index={
            movie_id:index
            for index,movie_id in enumerate(movie_ids)
        }

        scores = np.zeros(len(movie_ids))
        similarity_totals = np.zeros(len(movie_ids))


        for movie_id, rating in rated_movies.items():

            if movie_id not in movie_id_to_index:
                continue

            movie_index = movie_id_to_index[movie_id]

            similarities = cosine_similarity(
                self.cb.tfidf_matrix[movie_index],
                self.cb.tfidf_matrix
            ).flatten()

            # Weight similarity by the user's rating
            weight = rating / 5.0

            scores += similarities * weight
            similarity_totals += similarities

        content_scores = np.divide(
            scores,
            similarity_totals,
            out=np.zeros_like(scores),
            where=similarity_totals != 0
        )

        recommendations = pd.DataFrame({
            "movieId": movie_ids,
            "content_score": content_scores
        })

        # Remove movies already rated by the user
        recommendations = recommendations[
            ~recommendations["movieId"].isin(rated_movies.index)
        ]

        return recommendations

    


    def fit(self):

        self.cf.fit()
        self.cb.fit()

        print("Hybrid Recommendation System is ready!")




    def recommend(self,user_id,top_n=10):
        if user_id not in self.cf.user_item_matrix.index:
            raise ValueError("user id not found")


        
        cd_recommendation=self.get_content_recommendiciton(user_id)
        cf_recommendiction = self.cf.recommend(
        user_id,
        top_n=len(self.cf.user_item_matrix.columns)
         )

        cf_recommendiction=cf_recommendiction[["movieId","score"]].rename(
            columns={"score":"collaborative_score"}
        )
        combined=pd.merge(
            cd_recommendation,
            cf_recommendiction,
            on="movieId",
            how="outer"
        )



        #fill the missing vaLUES
        combined[["content_score","collaberative_score"]]=combined[["content_score","collaborative_score"]].fillna(0)
         #normalise
        combined["content_score"] = self.normalized_score(
            combined["content_score"])
        combined["collaborative_score"] = self.normalized_score(
            combined["collaborative_score"])



        # Calculate hybrid score
        combined["hybrid_score"] = (
            self.alpha * combined["content_score"] +
            (1 - self.alpha) * combined["collaborative_score"]
        )

        # Add movie titles
        combined = combined.merge(
            self.cb.movies[["movieId", "title"]],
            on="movieId",
            how="left"
        )

        # Sort recommendations
        combined = combined.sort_values(
            by="hybrid_score",
            ascending=False
        )

        # Return Top N
        final_recommendations = combined.head(top_n)

        print(f"\nHybrid Recommendations for User {user_id}\n")

        print(
            final_recommendations[
                ["title", "content_score",
                 "collaborative_score", "hybrid_score"]
            ].to_string(index=False)
        )

        return final_recommendations





if __name__ == "__main__":

    recommender = hybrid_recommendiction_system(

        ratings_path=r"D:\F1 PREDICTION\machine learning projects\hybrid recommendiction system\ml-1m\ratings.dat",

        movies_path=r"D:\F1 PREDICTION\machine learning projects\hybrid recommendiction system\ml-1m\movies.dat",

        alpha=0.4
    )

    recommender.fit()

    recommender.recommend(
        user_id=1,
        top_n=10
    )
        






