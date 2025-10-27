# PCOS Model Training, Analysis, and Visualization

library(readr)
library(dplyr)
library(caret)
library(randomForest)
library(glmnet)
library(e1071)
library(ggplot2)
library(precrec)

setwd(normalizePath("../"))

# --- Load and preprocess data ---
data <- read.csv("data/pcos.csv")
data <- data %>% select(-c(Sl_No, Patient_File_No))
names(data) <- make.names(names(data))

data <- data %>% mutate(across(where(is.character), ~ suppressWarnings(as.numeric(.))))
num_cols <- sapply(data, is.numeric)
data[num_cols] <- lapply(data[num_cols], function(x) ifelse(is.na(x), median(x, na.rm=TRUE), x))
data$PCOS_Y_N <- as.factor(data$PCOS_Y_N)

# --- Train-Test Split ---
set.seed(123)
trainIndex <- createDataPartition(data$PCOS_Y_N, p=0.8, list=FALSE)
train <- data[trainIndex, ]
test  <- data[-trainIndex, ]

for (col in names(train)) {
  if (is.factor(train[[col]])) test[[col]] <- factor(test[[col]], levels=levels(train[[col]]))
}

# --- GLMNET Matrix Prep ---
formula_obj <- as.formula(PCOS_Y_N ~ .)
x_train <- model.matrix(formula_obj, data=train)[, -1]
x_test_raw <- model.matrix(formula_obj, data=test)[, -1]

saveRDS(colnames(x_train), "models/glmnet_columns.rds")

missing_cols <- setdiff(colnames(x_train), colnames(x_test_raw))
for (col in missing_cols) {
  x_test_raw <- cbind(x_test_raw, rep(0, nrow(x_test_raw)))
  colnames(x_test_raw)[ncol(x_test_raw)] <- col
}
x_test <- x_test_raw[, colnames(x_train), drop=FALSE]

# --- Model Training ---
set.seed(123)
rf_model <- randomForest(PCOS_Y_N ~ ., data=train, ntree=300, nodesize=10,
                         mtry=floor(sqrt(ncol(train)-1)), importance=TRUE)
rf_pred <- predict(rf_model, test)
rf_acc <- mean(rf_pred == test$PCOS_Y_N) * 100

y_train <- as.numeric(as.character(train$PCOS_Y_N))
glmnet_model <- cv.glmnet(as.matrix(x_train), y_train, family="binomial", alpha=1)
glm_prob <- predict(glmnet_model, newx=as.matrix(x_test), s="lambda.min", type="response")
glm_pred <- ifelse(glm_prob > 0.5, "1", "0")
glm_acc <- mean(glm_pred == test$PCOS_Y_N) * 100

svm_model <- svm(PCOS_Y_N ~ ., data=train, probability=TRUE)
svm_pred <- predict(svm_model, test)
svm_acc <- mean(svm_pred == test$PCOS_Y_N) * 100

cat("Model Accuracies:\n")
cat(sprintf("RF: %.2f%%, GLMNET: %.2f%%, SVM: %.2f%%\n", rf_acc, glm_acc, svm_acc))

acc_vals <- c(rf_acc, glm_acc, svm_acc)
model_names <- c("RandomForest", "GLMNET", "SVM")
best_idx <- which.max(acc_vals)
best_model <- list(rf_model, glmnet_model, svm_model)[[best_idx]]
best_name <- model_names[best_idx]
saveRDS(best_model, "models/best_model.rds")
writeLines(best_name, "models/best_model_name.txt")
cat("Best Model:", best_name, "\n")

# --- Plot: Accuracy Comparison ---
acc_df <- data.frame(Model = model_names, Accuracy = acc_vals)
p1 <- ggplot(acc_df, aes(x=Model, y=Accuracy, fill=Model)) +
  geom_bar(stat="identity") +
  geom_text(aes(label=round(Accuracy, 2)), vjust = -0.5) +
  ylim(0, 100) +
  ggtitle("Model Accuracy Comparison") +
  theme_minimal()
print(p1)
ggsave("plots/Accuracy_Comparison.png", p1, width=7, height=5)

# --- Plot: Feature Importance (Random Forest) ---
rf_imp_df <- data.frame(Feature=rownames(importance(rf_model)), Importance=importance(rf_model)[,1]) %>%
  arrange(desc(Importance))
p2 <- ggplot(rf_imp_df[1:15,], aes(x=reorder(Feature, Importance), y=Importance)) +
  geom_bar(stat="identity", fill="steelblue") +
  coord_flip() +
  ggtitle("Top 15 Feature Importance") +
  theme_minimal()
print(p2)
ggsave("plots/Feature_Importance.png", p2, width=7, height=5)

# --- Plot: Precision-Recall Curve (GLMNET) ---
scores <- as.numeric(glm_prob)
labels <- as.numeric(as.character(test$PCOS_Y_N))
mmdata_obj <- mmdata(scores = list(scores), labels = list(labels), modnames = "GLMNET")
prc_plot <- suppressWarnings(autoplot(prc) + ggtitle("Precision-Recall Curve (GLMNET)"))
print(prc_plot)
ggsave("plots/Precision_Recall_Curve.png", prc_plot, width=7, height=5)


cat("Analysis complete! Model and plots saved.\n")
