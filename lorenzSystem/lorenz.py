import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from simulation import generate

model = LinearRegression()
inputDim = 3
reservoirSize = 400
outputDim = 3
data = generate()
trainX = data[:-1]
trainX = np.array(trainX)
trainY = data[1:]
trainY = np.array(trainY)
trainR = []
weightIN = np.random.random((inputDim, reservoirSize)) * 2 - 1

for i in range(5000):
    rStates = np.tanh(trainX[i] @ weightIN)
    trainR.append(rStates.reshape(-1))

trainR = np.array(trainR)
# print(trainR.shape)
# print(trainY.shape)
model.fit(trainR, trainY)

testX = generate()
testX = testX[:-1]
testStates = [np.tanh(testX[x] @ weightIN) for x in range(5000)]
pred = model.predict(testStates)
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot([s[0] for s in pred], [s[1] for s in pred], [s[2] for s in pred])
plt.show()
