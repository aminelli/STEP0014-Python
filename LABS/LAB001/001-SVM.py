# pip install scikit-learn

from sklearn import svm

# Addestramento del modello SVM

# Feature set (X) 
X = [
    [170,70,10],
    [160,60,12],
    [180,80,8],
    [175,75,9]
]

#target (y)
y = [1, 0, 1, 0]

# Creazione del classificatore SVM
clf = svm.SVC()

# Addestramento del classificatore SVM
clf.fit(X, y)

# Predizione di un nuovo campione
pred = clf.predict([[172,72,11]])

print(pred)
