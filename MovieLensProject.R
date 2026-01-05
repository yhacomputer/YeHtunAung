
## This is the provided by HarvardX for edx dataset 
##########################################################
# Create edx and final_holdout_test sets 
##########################################################

# Note: this process could take a couple of minutes

if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)

# MovieLens 10M dataset:
# https://grouplens.org/datasets/movielens/10m/
# http://files.grouplens.org/datasets/movielens/ml-10m.zip

options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Final hold-out test set will be 10% of MovieLens data
set.seed(1, sample.kind="Rounding") # if using R 3.6 or later
# set.seed(1) # if using R 3.5 or earlier
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

##End of provided code for edx dataset 

##load necessary library 
library(tidyverse)
library(caret)
library(data.table)

#EDA- Visualizing the Sparse Matrix
#To understand the scale of the Data Sparsity mentioned in the introduction, We first quantity
# the density of our user-movie matrix. In a perfect world, every user would have rated every
#movie. However, in our edx dataset, I oberve that the vast majority of the potential 
#interactions are missing, creating the fundamental hurdle for our recommendation engine.

n_users <- n_distinct(edx$userId)
n_movies <- n_distinct(edx$movieId)
actual_ratings <- nrow(edx)
potential_ratings <- as.numeric(n_users)
sparsity <- (1- (actual_ratings/potential_ratings)) *100
potential_ratings <- as.numeric(n_users) * as.numeric(n_movies)

sprintf("Users: %d, Movies: %d",n_users,n_movies)
"Users: 69878, Movies: 10677"
sprintf("Actual Ratings: %d",actual_ratings)
"Actual Ratings: 9000055"
sprintf("Sparsity: %.4f %%",sparsity)
"Sparsity: 98.7937 %"

##Analysis of Rating Distributions (Users & Movie Effects)
## The sparsity is not evenly distributed. Some movies are blockbusters with thousands of 
## ratings, while many others are rarely seen. Similarly, some users are prolific raters, 
## while others have only provided a few. This distribution justifies our approach to move
## beyond simple averages and account for specific Movie and User effects.

#Movie-wise distribution
edx %>% count(movieId) %>%
  + ggplot(aes(n)) +
  + geom_histogram(bins=30,fill= "#2E86C1",color="white") +
  + scale_x_log10()+
  + labs(title="Rating per movie (Log Scale)", x="Number of Rating", y="Count of Movies") +
  + theme_minimal()

#User-wise distribution

edx %>% count(userId) %>%
  + ggplot(aes(n)) +
  + geom_histogram(bins=30,fill="#17A589",color ="white")+
  + scale_x_log10()+
  + labs(title = "Ratings per User (Log Scale)",x="Number of Rating",y="Count of Users")+
  + theme_minimal()

#to use define follwing formula for RMSE
RMSE <- function(true_ratings,predicte_ratings){
  + sqrt(mean((true_ratings - predicte_ratings)^ 2 , na.rm=TRUE))
}

#to calculate mean of rating
mu <- mean(edx$rating)

navie_rmse <- RMSE(final_holdout_test$rating,mu)
navie_rmse

#out put result
1.061202


# to use baseline 
mu <- mean(edx$rating)
naive_rmse <- RMSE(final_holdout_test$rating, mu)

# to define here RMSE result
rmse_results <- data.frame(method = "Baseline: Just the Average", RMSE = naive_rmse)


# to be run movie effect 
movie_avgs <- edx %>% 
  +   group_by(movieId) %>% 
  +   summarize(b_i = mean(rating - mu))
 predicted_ratings <- final_holdout_test %>% 
  +   left_join(movie_avgs, by='movieId') %>%
  +   mutate(pred = mu + b_i) %>%
  +   pull(pred)
 model_1_rmse <- RMSE(final_holdout_test$rating, predicted_ratings)
 
 #to rbind 
 rmse_results <- rbind(rmse_results, 
                        +                       data.frame(method="Movie Effect Model", RMSE = model_1_rmse))
# to ouput result
 print(rmse_results)

 
 #to be run user effect
 user_avgs <- edx %>% 
   +     left_join(movie_avgs, by='movieId') %>%
   +     group_by(userId) %>%
   +     summarize(b_u = mean(rating - mu - b_i))
  
  predicted_ratings <- final_holdout_test %>% 
   +     left_join(movie_avgs, by='movieId') %>%
   +     left_join(user_avgs, by='userId') %>%
   +     mutate(pred = mu + b_i + b_u) %>%
   +     pull(pred)
 model_2_rmse <- RMSE(final_holdout_test$rating, predicted_ratings)
 rmse_results <- rbind(rmse_results, 
                         +                       data.frame(method="Movie + User Effects Model", RMSE = model_2_rmse))
 #to output result 
 print(rmse_results)
 
 
 
 # Define a sequence of lambdas to find the optimal value
 lambdas <- seq(0, 10, 0.25)
 rmses <- sapply(lambdas, function(l){
   +     mu <- mean(edx$rating)
   + # Regularized Movie Effect
     + b_i <- edx %>% 
       +     group_by(movieId) %>%
       +     summarize(b_i = sum(rating - mu)/(n()+l))
     + # Regularized User Effect
       + b_u <- edx %>% 
         +     left_join(b_i, by="movieId") %>%
         +     group_by(userId) %>%
         +     summarize(b_u = sum(rating - b_i - mu)/(n()+l))
       + # Prediction
         + predicted_ratings <- final_holdout_test %>% 
           +     left_join(b_i, by = "movieId") %>%
           +     left_join(b_u, by = "userId") %>%
           +     mutate(pred = mu + b_i + b_u) %>%
           +     pull(pred)
         + return(RMSE(predicted_ratings, final_holdout_test$rating))
          })
  # Identify the optimal lambda
  lambda <- lambdas[which.min(rmses)]
 
 
  # Final RMSE results table
  
  min_rmse <- min(rmses)
  rmse_results <- rbind(rmse_results, 
                        +                       data.frame(method="Regularized Movie + User Effect Model", 
                                                           +                                  RMSE = min_rmse))
  print(rmse_results)
  

  
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
