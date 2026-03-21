import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from simulation import generate

model = LinearRegression()
inputDim = 3
reservoirSize = 2000
outputDim = 3
data = generate()
trainX = data[:-1]
trainX = np.array(trainX)
trainY = data[1:]
trainY = np.array(trainY)
trainR = []
weightIN = np.random.random((inputDim, reservoirSize)) * 2 - 1
W_res = np.random.random((reservoirSize, reservoirSize)) * 2 - 1

rStates = np.zeros(reservoirSize)

for i in range(5000):
    rStates = np.tanh(trainX[i] @ weightIN + rStates @ W_res)
    trainR.append(rStates.reshape(-1))

trainR = np.array(trainR)
# print(trainR.shape)
# print(trainY.shape)
model.fit(trainR, trainY)

pred = [[1, 1, 1]]
testState = np.zeros(reservoirSize)

for i in range(5000):
    testX = pred[-1]
    testState = np.tanh(testX @ weightIN + testState @ W_res)
    prediction = model.predict([testState])
    pred.append(prediction[0])


fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot([s[0] for s in pred], [s[1] for s in pred], [s[2] for s in pred])
plt.show()
