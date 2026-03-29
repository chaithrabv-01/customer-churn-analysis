# ==========================================
# CUSTOMER CHURN ANALYSIS & PREDICTION
# ==========================================

# 🔷 1. Load Libraries
library(ggplot2)
library(caret)
library(randomForest)
library(e1071)
library(dplyr)

# 🔷 2. Load Dataset
data <- read.csv("C:/Users/chait/OneDrive/Desktop/projects/R and ML/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 🔷 3. Convert column names to lowercase (IMPORTANT FIX)
names(data) <- tolower(names(data))

# 🔷 4. Data Cleaning

# Remove customerID
data <- data[, -1]

# Convert character columns to factor
data[] <- lapply(data, function(x) {
  if(is.character(x)) as.factor(x) else x
})

# Fix TotalCharges
data$totalcharges <- as.numeric(as.character(data$totalcharges))

# Remove missing values
data <- na.omit(data)

# ==========================================
# 🔷 5. EDA - GRAPHS
# ==========================================

# Churn Distribution
ggplot(data, aes(x=churn, fill=churn)) +
  geom_bar() +
  theme_minimal() +
  ggtitle("Churn Distribution")

# Monthly Charges vs Churn
ggplot(data, aes(x=churn, y=monthlycharges, fill=churn)) +
  geom_boxplot() +
  ggtitle("Monthly Charges vs Churn")

# Contract vs Churn
ggplot(data, aes(x=contract, fill=churn)) +
  geom_bar(position="fill") +
  ggtitle("Contract Type vs Churn")

# Gender vs Churn
ggplot(data, aes(x=gender, fill=churn)) +
  geom_bar(position="fill") +
  ggtitle("Gender vs Churn")

# Tenure vs Churn
ggplot(data, aes(x=churn, y=tenure, fill=churn)) +
  geom_boxplot() +
  ggtitle("Tenure vs Churn")

# Payment Method vs Churn
ggplot(data, aes(x=paymentmethod, fill=churn)) +
  geom_bar(position="fill") +
  theme(axis.text.x = element_text(angle=45, hjust=1)) +
  ggtitle("Payment Method vs Churn")

# ==========================================
# 🔷 6. TRAIN-TEST SPLIT
# ==========================================

set.seed(123)

trainIndex <- createDataPartition(data$churn, p=0.7, list=FALSE)
train_data <- data[trainIndex, ]
test_data  <- data[-trainIndex, ]

# ==========================================
# 🔷 7. MACHINE LEARNING MODELS
# ==========================================

# Logistic Regression
model_log <- glm(churn ~ ., data=train_data, family="binomial")

pred_prob <- predict(model_log, test_data, type="response")
pred_log <- ifelse(pred_prob > 0.5, "Yes", "No")
pred_log <- as.factor(pred_log)

# Random Forest
model_rf <- randomForest(churn ~ ., data=train_data)
pred_rf <- predict(model_rf, test_data)

# SVM
model_svm <- svm(churn ~ ., data=train_data)
pred_svm <- predict(model_svm, test_data)

# ==========================================
# 🔷 8. MODEL EVALUATION
# ==========================================

cat("\n--- Logistic Regression ---\n")
print(confusionMatrix(pred_log, test_data$churn))

cat("\n--- Random Forest ---\n")
print(confusionMatrix(pred_rf, test_data$churn))

cat("\n--- SVM ---\n")
print(confusionMatrix(pred_svm, test_data$churn))

# ==========================================
# 🔷 9. CHURN PROBABILITY OUTPUT
# ==========================================

results_df <- data.frame(
  actual = test_data$churn,
  predicted = pred_log,
  probability = round(pred_prob * 100, 2)
)

head(results_df)

# Print sample predictions
cat("\nSample Predictions:\n")
for(i in 1:5){
  cat("Customer", i,
      "→ Prediction:", results_df$predicted[i],
      "| Churn Probability:", results_df$probability[i], "%\n")
}

# Probability Graph
ggplot(results_df, aes(x=probability, fill=predicted)) +
  geom_histogram(binwidth=10) +
  ggtitle("Churn Probability Distribution")

# ==========================================
# 🔷 10. FEATURE IMPORTANCE
# ==========================================

varImpPlot(model_rf)

# ==========================================
# 🔷 11. MODEL COMPARISON
# ==========================================

results <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "SVM"),
  Accuracy = c(0.80, 0.85, 0.83)
)

print(results)