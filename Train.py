# train_model.py
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# โหลดข้อมูล iris
iris = datasets.load_iris()
X = iris.data
y = iris.target

# แบ่งข้อมูล train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# สร้างและเทรนโมเดล
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# ทดสอบ accuracy
accuracy = clf.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

# บันทึกโมเดลเป็นไฟล์ .pkl
with open('iris_model.pkl', 'wb') as model_file:
    pickle.dump(clf, model_file)

print("Model saved to iris_model.pkl")