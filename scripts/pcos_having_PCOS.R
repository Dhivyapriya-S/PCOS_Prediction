library(randomForest)
library(e1071)
library(glmnet)

setwd(normalizePath("../"))

model <- readRDS("models/best_model.rds")
model_name <- readLines("models/best_model_name.txt")
cols <- readRDS("models/glmnet_columns.rds")

patient <- data.frame(
  Age_yrs=24, Weight_Kg=65, Height_Cm=155, BMI=27, Blood_Group=3,
  Pulse_rate_bpm=75, RR_breaths_min=18, Hb_g_dl=11, Cycle_R_I=3, Cycle_length_days=35,
  Marraige_Status_Yrs=2, Pregnant_Y_N=0, No_of_abortions=0, I_beta_HCG_mIU_mL=5, II_beta_HCG_mIU_mL=8,
  FSH_mIU_mL=4, LH_mIU_mL=9, FSH_LH=0.44, Hip_inch=40, Waist_inch=36, Waist_Hip_Ratio=0.9,
  TSH_mIU_L=6, AMH_ng_mL=8, PRL_ng_mL=22, Vit_D3_ng_mL=20, PRG_ng_mL=9, RBS_mg_dl=100,
  Weight_gain_Y_N=1, hair_growth_Y_N=1, Skin_darkening_Y_N=1, Hair_loss_Y_N=0, Pimples_Y_N=1,
  Fast_food_Y_N=1, Reg_Exercise_Y_N=0, BP_Systolic_mmHg=120, BP_Diastolic_mmHg=80, Follicle_No_L=10,
  Follicle_No_R=11, Avg_F_size_L_mm=18, Avg_F_size_R_mm=17, Endometrium_mm=9
)
patient[] <- lapply(patient, as.numeric)

if(model_name == "RandomForest" || model_name == "SVM"){
  result <- predict(model, patient)
} else {
  x_patient <- model.matrix(~., patient)[, -1, drop=FALSE]
  missing <- setdiff(cols, colnames(x_patient))
  for(col in missing) {
    x_patient <- cbind(x_patient, rep(0, nrow(x_patient)))
    colnames(x_patient)[ncol(x_patient)] <- col
  }
  x_patient <- x_patient[, cols, drop=FALSE]
  prob <- predict(model, newx=as.matrix(x_patient), s="lambda.min", type="response")
  result <- ifelse(prob > 0.5, "1", "0")
}

cat("\nPrediction Result: The patient is",
    ifelse(as.numeric(result) == 1, "likely to have PCOS.", "not likely to have PCOS."), "\n")
