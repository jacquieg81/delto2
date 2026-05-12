from scipy.io import loadmat
import numpy as np

data = loadmat("export2.mat")
print(data.keys())

np.savez("ll_model2.npz",
         W1=data["IW"],
         b1=data["b1"].flatten(),
         W2=data["LW"],
         b2=data["b2"].flatten(),
         delays=data["inputDelays"].flatten())

print("✅ Done")