import matplotlib
import numpy as np;
import matplotlib.pylab as plt
import pandas as pd
import sklearn as svm
import sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report, accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm
from sklearn.linear_model import SGDClassifier, LinearRegression
from sklearn.linear_model import LogisticRegression

train = pd.read_csv('~/data/shelter-busan/train.csv')

train['year'] = pd.DatetimeIndex(train['datetime']).year
train['month'] = pd.DatetimeIndex(train['datetime']).month
train['day'] = pd.DatetimeIndex(train['datetime']).day

sns.countplot(train)
fig, ax= plt.subplots(ncols=3, nrows=2)
sns.scatterplot(train['year'], ax=ax[0,0])
sns.scatterplot(train['month'], ax=ax[0,1])
sns.scatterplot(train['day'], ax=ax[0,2])
sns.scatterplot(train['hour'], ax=ax[1,0])
sns.scatterplot(train['minute'], ax=ax[1,1])
sns.scatterplot(train['second'], ax=ax[1,2])
plt.show()


# 풍속/풍량			시간대별
# 이안류    			시간대별
# 기압/기온			시간대별
# 강우량			일별
# 재난경보 카운트        월별
# 지진발생카운트 		월별
# 지반침하위험도		지역별
# 작년 일평균 지진 발생수  <-- 모수
# 예측 일평균 / 모수 --> 발생확률
X = train[['date', 'wind', 'wave', 'temp', 'rain', 'warn',
       'erqkMonth']].values
y = train["count"].values

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=15)

model = LinearRegression()

model.fit(X_train, y_train)
predictions = model.predict(X_test)


LEARNING_RATE = 0.99
r = 100000
#np_x = np.delete(np_x, 8, axis=1)   #3153.8699                  3930.6088       3100.9387              3930
#np_x = np.delete(np_x, 7, axis=1)   #3211.1227  3290.9454       4047                            3302
#np_x = np.delete(np_x, 6, axis=1)

X_train, X_test, y_train, y_test = train_test_split(x,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=15)

W = np.random.rand(len(x[1]))
b = np.random.rand()
losses = []

def model(X, W, b):
    predictions = 0
    for i in range(len(W)):
        predictions += X[:, i] * W[i]
    predictions += b
    return predictions

def MSE(a, b):
    mse = ((a - b) ** 2).mean()  # 두 값의 차이의 제곱의 평균
    return mse
def loss(X, W, b, y):
    predictions = model(X, W, b)
    L = MSE(predictions, y)
    return L




def gradient(X, W, b, y):
    N = len(y)
    y_pred = model(X, W, b)
    dW = 1 / N * 2 * X.T.dot(y_pred - y)
    db = 2 * (y_pred - y).mean()
    return dW, db

for i in range(1, r):
    dW, db = gradient(X_train, W, b, y_train)
    W -= LEARNING_RATE * dW
    b -= LEARNING_RATE * db
    L = loss(X_train, W, b, y_train)
    losses.append(L)
    if i % 1000 == 0:
        print('Iteration %d : Loss %0.4f' % (i, L))
prediction = model(X_test, W, b)
mse = loss(X_test, W, b, y_test)
plt.scatter(X_test[:, 0], y_test)
plt.scatter(X_test[:, 0], prediction)
plt.show()