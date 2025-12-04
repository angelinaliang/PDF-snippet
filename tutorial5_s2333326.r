library(tictoc) # Load tictoc to enable timing runtime
library(boot) # For cv.glm()
tic() # Start the clock
set.seed(1)
# Read data
gmd2015 <- readRDS("gmd2015.rds")
# --- Answer to Question 1 ---
# prepare data
plot_data <- gmd2015[, c("id", "infl")]
plot_data_clean <- na.omit(plot_data) # clean data
# sort by inflation
plot_data_sorted <- plot_data_clean[order(plot_data_clean$infl), ]
# plot bar chart
par(mar = c(7, 4.5, 4, 2) + 0.1) 
barplot(
  height = plot_data_sorted$infl,       # hight of bar
  names.arg = plot_data_sorted$id,     # set tabs of each bar
  las = 2,                             # show vertical
  main = "Inflation in 2015 by Country (Sorted)", # title
  ylab = "Inflation (%)",              # yaxes label
  xlab = "Country",                    # xaxes label
  cex.names = 0.7,                     
  col = ifelse(plot_data_sorted$infl < 0, "#ea5545", "#27aeef") # different color for deflation
)
# add y=0 line
abline(h = 0, col = "gray40", lty = 1)

# --- Answer to Question 4 ---
# Construct the PCR Dataset
target_infl <- gmd2015$infl
# We need the first 10 Principal Components
pc_scores_10 <- pca_gmd$x[, 1:10]
# Create a new dataframe for the regression
pcr_data <- data.frame(infl = target_infl, pc_scores_10)
# Fit the OLS Regression
pcr_model <- lm(infl ~ ., data = pcr_data)
# Report Estimated Coefficients
model_summary <- summary(pcr_model)
print(model_summary)
# Identify the Coefficient with the Smallest P-value
# Extract the coefficients table
coef_table <- model_summary$coefficients
# Exclude the Intercept and look at p-values
p_values <- coef_table[-1, 4] 
# Find the name of the PC with the minimum p-value
most_sig_pc <- names(which.min(p_values))
min_p_val <- min(p_values)
print(paste("The predictor with the smallest p-value is:", most_sig_pc))
print(paste("P-value:", format(min_p_val, scientific = TRUE)))
# Interpret the Corresponding Principal Component
# Get the loadings for the significant PC
pc_loadings <- pca_gmd$rotation[, most_sig_pc]
# Showing top 10 contributing variables
top_contributors <- sort(abs(pc_loadings), decreasing = TRUE)[1:10]
print(paste("Top contributing variables to", most_sig_pc, ":"))
print(pc_loadings[names(top_contributors)])
# Visual: Barplot of loadings for this PC
par(mar = c(5, 7, 4, 2)) # Increase left margin for variable names
barplot(head(sort(pc_loadings, decreasing = TRUE), 5), 
        horiz = TRUE, las = 1, 
        main = paste("Top + Loadings for", most_sig_pc), col="blue")
barplot(head(sort(pc_loadings, decreasing = FALSE), 5), 
        horiz = TRUE, las = 1, 
        main = paste("Top - Loadings for", most_sig_pc), col="red")

# --- Answer to Question 7 ---
# Setup
rownames(gmd2015) <- gmd2015$id
data_cv <- gmd2015[, -which(names(gmd2015) == "id")]
set.seed(1)
n <- nrow(data_cv)
K <- 5
folds <- sample(rep(1:K, length.out = n))
# Store the average MSE for each number of PCs (1 to 10)
mse_by_pc <- numeric(10)
# Loop over Number of PCs (Model Selection)
print("Running CV for PC counts 1 to 10...")
for (n_pc in 1:10) {
  # Vector to store MSE for the 5 folds for this specific n_pc
  fold_mses <- numeric(K)
  # Inner Loop: 5-Fold CV
  for (k in 1:K) {
    test_indices <- which(folds == k)
    train_data <- data_cv[-test_indices, ]
    test_data  <- data_cv[test_indices, ]
    train_y <- train_data$infl
    test_y  <- test_data$infl
    train_X <- train_data[, -which(names(train_data) == "infl")]
    test_X  <- test_data[, -which(names(test_data) == "infl")]
    # PCA on training only
    pca_train <- prcomp(train_X, scale. = TRUE)
    # Construct Datasets with 'n_pc' components
    train_scores <- data.frame(infl = train_y, pca_train$x[, 1:n_pc, drop=FALSE])
    test_scores_matrix <- predict(pca_train, newdata = test_X)
    test_scores <- data.frame(test_scores_matrix[, 1:n_pc, drop=FALSE])
    # PCR Model
    pcr_model <- lm(infl ~ ., data = train_scores)
    preds <- predict(pcr_model, newdata = test_scores)
    fold_mses[k] <- mean((test_y - preds)^2)
  }
  # Average MSE for this n_pc
  mse_by_pc[n_pc] <- mean(fold_mses)
}
# Find the Minimum
min_mse <- min(mse_by_pc)
optimal_pc_count <- which.min(mse_by_pc)
print(paste("Optimal number of PCs:", optimal_pc_count))
print(paste("Minimum Out-of-Sample MSE:", round(min_mse, 4)))
# Plot MSE vs Number of PCs
plot(1:10, mse_by_pc, 
     type = "b", 
     pch = 19, 
     col = "blue",
     main = "PCR Model Selection: OOS MSE vs. Number of PCs",
     xlab = "Number of Principal Components",
     ylab = "Estimated Out-of-Sample MSE",
     xaxt = "n")
# Add integers 1-10 to x-axis
axis(1, at = 1:10)
# Highlight the minimum
points(optimal_pc_count, min_mse, col = "red", pch = 19, cex = 1.5)
text(optimal_pc_count, min_mse, labels = paste("Min @", optimal_pc_count), pos = 3, col="red")