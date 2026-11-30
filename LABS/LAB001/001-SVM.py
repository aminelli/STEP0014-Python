# pip install scikit-learn

from sklearn import svm

X = [
    [170,70,10],
    [160,60,12],
    [180,80,8],
    [175,75,9]
]

y = [1, 0, 1, 0]

clf = svm.SVC()

clf.fit(X, y)

# Predizione
pred = clf.predict([[172,72,11]])

print(pred)
