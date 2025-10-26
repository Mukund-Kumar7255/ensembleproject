import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

data=pd.read_csv(r'C:\Users\H\Downloads\archive(5)\Iris.csv')
df=pd.DataFrame(data)
print(df)
print(df.isnull().sum())
# df.drop('Id',axis=1,inplace=True)
X = df.drop(columns=['Id','Species'])
y = df['Species']
print(df.dtypes)
df.drop(columns='Id')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)

voting_clf = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb)],
    voting='soft'
)

voting_clf.fit(X_train, y_train)

if not os.path.exists('model'):
    os.makedirs('model')
joblib.dump((voting_clf,X.columns.to_list()), 'model/iris_ensemble_model.pkl')
print("Model trained and saved as 'iris_ensemble_model.pkl'")

accuracy = voting_clf.score(X_test, y_test)
print("Model Accuracy:", accuracy)
