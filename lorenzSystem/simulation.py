import matplotlib.pyplot as plt


def NextState(state, sigma=10, rho=28, beta=8 / 3, dt=0.01):
    x, y, z = state[-1]
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    next_x = x + dx * dt
    next_y = y + dy * dt
    next_z = z + dz * dt
    return [next_x, next_y, next_z]


def generate(steps=5000):
    state = [[1, 1, 1]]
    for i in range(steps):
        state.append(NextState(state))
    return state


state = generate()

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
plt.title("Lorenz Attractor")
ax.plot([s[0] for s in state], [s[1] for s in state], [s[2] for s in state])
# plt.show()
