import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

data = pd.read_csv("data/student_data.csv")
print(data)

x = data[["study_hours","attendance","sleep_hours"]]
y = data["result"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

model = RandomForestClassifier(
    n_estimators = 100,
    random_state=42
)
model.fit(x_train,y_train)

print("MODEL TRAINING COMPLETED")

y_pred = model.predict(x_test)
print("predicted result :\n",y_pred)
print("actual result :\n",y_test.values)

accuracy = accuracy_score(y_test,y_pred)
precision = precision_score(y_test,y_pred,pos_label="Pass")
recall = recall_score(y_test,y_pred,pos_label="Pass")
f1 = f1_score(y_test,y_pred,pos_label="Pass")
cm = confusion_matrix(y_test,y_pred,labels=["Fail","Pass"])

print("\naccuracy percentage :",accuracy)
print("precision score     :",precision)
print("recall score        :",recall)
print("f1 score            :",f1)
print("confusion matrix    :\n",cm)

new_student = pd.DataFrame({
               "study_hours":[6],
               "attendance":[76],
               "sleep_hours":[8]
               })

predictions = model.predict(new_student)

print("\nThe predicted result of the new student is ",predictions)

print("\nthe importance of each feature are :")
importance= model.feature_importances_

for feature,score in zip(x.columns,importance):
    print(feature,":",score*100,"%")