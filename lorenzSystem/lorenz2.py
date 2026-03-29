import numpy as np
from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt
from simulation import generate
import networkx as nx

# ridge regression model
model = Ridge(1e-7)

# params
opt_params = {
    "alpha": 0.40541789976441767,
    "beta": -3.3604586815838333,
    "d": 0.02733641374206911,
    "eig_rho": 4.784655643265215,
    "gamma": 0.27493187656003343,
    "noise_a": -6.937428552866119,
}
eig_rho = opt_params["eig_rho"]
gamma = opt_params["gamma"]
alpha = opt_params["alpha"]
beta = 10 ** opt_params["beta"]
d = opt_params["d"]
noise_a = 10 ** opt_params["noise_a"]

# dimensions
inputDim = 3
reservoirSize = 200
outputDim = 3

# data
data = generate()
trainX = data[:-1]
OriginalX = np.array(trainX)
trainX = OriginalX + noise_a * np.random.normal(0, 1, OriginalX.shape)
trainY = data[1:]
OriginalY = np.array(trainY)
trainY = OriginalY + noise_a * np.random.normal(0, 1, OriginalY.shape)
trainR = []

# adding noise to the train data
noise = noise_a * np.random.randn(*trainX[: len(trainX), :].shape)
trainX[: len(trainX), :] += noise

# weight matrixes
weightIN = np.random.uniform(-gamma, gamma, (reservoirSize, outputDim))
W_res = np.random.random((reservoirSize, reservoirSize)) * 2 - 1
G = nx.erdos_renyi_graph(reservoirSize, d, 42, False)
for u, v in G.edges():
    G.edges[u, v]["weight"] = np.random.normal(0.0, 1.0)
A = nx.adjacency_matrix(G).todense()
rho = max(np.linalg.eig(A)[0])
A = (eig_rho / abs(rho)) * A

# state matrix
rStates = np.zeros(reservoirSize)

# reservoir states generations
for i in range(5000):
    rStates = (1 - alpha) * rStates + alpha * np.tanh(
        np.dot(A, rStates) + np.dot(weightIN, trainX[i, :])
    )
    trainR.append(rStates.reshape(-1))

# training the model
trainR = np.array(trainR)
model.fit(trainR, trainY)

# prediction
pred = [[1, 1, 1]]
testState = np.zeros(reservoirSize)

for i in range(5000):
    testX = pred[-1]
    testState = (1 - alpha) * testState + alpha * np.tanh(
        np.dot(A, testState) + np.dot(weightIN, trainX[i, :])
    )
    prediction = model.predict([testState])
    pred.append(prediction[0])


# plotting
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot([s[0] for s in pred], [s[1] for s in pred], [s[2] for s in pred])
plt.title("Lorenz System Prediction with Reservoir Computing")
plt.show()
