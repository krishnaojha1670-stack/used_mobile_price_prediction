# import libraries
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
import pickle 
from sklearn.model_selection import train_test_split , RandomizedSearchCV  
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score




# data gathering 
df = pd.read_csv('data/used_smartphones_price.csv')


# eda 
# this data is already clean and ready for model training, so we will not do much eda here, but we will just check the data types and unique values of the columns to understand the data better.
# df.info()



# one hot encoding for categorical variables
df = pd.get_dummies(df, columns=[
    'brand', 'model_tier', 'has_warranty', 'usage_intensity'
], drop_first=True)

bool_cols = df.select_dtypes(include='bool').columns
df[bool_cols] = df[bool_cols].astype(int)


# data split 
x = df.drop('resale_price', axis=1)
y = df['resale_price']

# train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

#model training
model = RandomForestRegressor(random_state=42)

# hyperparameter tuning
hyper_parameter = {
    'n_estimators': np.arange(100, 401, 50),
    'max_depth': [None, 10, 15, 20],
    'min_samples_split': np.arange(2, 15),
    'min_samples_leaf': np.arange(1, 10),
    'max_features': ['sqrt', 'log2', None],
    'criterion': ['squared_error', 'absolute_error']
}

rscv_model = RandomizedSearchCV(
    model,
    hyper_parameter,
    n_iter=20,
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
rscv_model.fit(x_train , y_train)


# best hyperparameters
model = rscv_model.best_estimator_

# fit model with best hyperparameters
model.fit(x_train , y_train)


# model evaluation
y_pred_train = model.predict(x_train)
print("Train MAE:", mean_absolute_error(y_train, y_pred_train))
print("Train R2:", r2_score(y_train, y_pred_train))
print("Train MSE:", mean_squared_error(y_train, y_pred_train))

y_pred_test = model.predict(x_test)
print("Test MAE:", mean_absolute_error(y_test, y_pred_test))
print("Test R2:", r2_score(y_test, y_pred_test))
print("Test MSE:", mean_squared_error(y_test, y_pred_test))

# save model
with open('model/model.pkl', 'wb') as f:
    pickle.dump(model, f)

# save columns
with open('model/columns.pkl', 'wb') as f:
    pickle.dump(x.columns, f)


