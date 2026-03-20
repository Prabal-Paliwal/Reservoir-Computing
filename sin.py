import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

model = LinearRegression()
inputDim = 1
reservoirSize = 15
outputDim = 1
trainX = []
trainR = []
weightIN = np.random.random((inputDim, reservoirSize)) * 2 - 1


for i in range(1000):
    input = np.random.random((1, 1)) * 10

    rStates = np.tanh(input @ weightIN)
    trainX.append(input.reshape(-1))
    trainR.append(rStates.reshape(-1))


trainR = np.array(trainR)
trainX = np.array(trainX)
trainY = np.sin(trainX)
model.fit(trainR, trainY)

test = [x / 10 for x in range(100)]
testX = []
for i in test:
    input = np.array([i])
    weighted = np.tanh(input @ weightIN)
    testX.append(weighted.reshape(-1))

testX = np.array(testX)
test = np.array(test)
pred = model.predict(testX)
actualValue = np.sin(test)
plt.plot(test.flatten(), actualValue.flatten(), color="black", linewidth=5)
plt.plot(test.flatten(), pred.flatten(), color="green")
plt.show()
