import pickle
import os

print(os.listdir())

# reservoir hyperparameters from "https://github.com/Zheng-Meng/Reservoir-Computing-and-Hyperparameter-Optimization/tree/main"
pkl_file = open("./lorenzSystem/save_opt/rc_opt_chaos_lorenz.pkl", "rb")
opt_results = pickle.load(pkl_file)
pkl_file.close()
opt_params = opt_results["params"]
print(opt_params)
