# Lone e1 pair under the two-low flux rule (decode_pair_plane_r2, init 2): fraction of
# 8 trials that annihilate, and mean time of those that do, over (v_a, v_f), seps 16 and 32.
# data/e1scan_r2/va{va}_vf{vf}_s{sep}.txt, wmax 512, tmax 200 sep.
import numpy as np
import matplotlib.pyplot as plt
from figsave import save
VA = ["1", "1.25", "1.5", "2", "2.5", "3"]
VF = ["1", "1.5", "2", "2.5", "3", "4", "6"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, s in zip(axs, (16, 32)):
    P = np.zeros((len(VA), len(VF))); T = np.full_like(P, np.nan)
    for i, va in enumerate(VA):
        for j, vf in enumerate(VF):
            d = np.loadtxt(f"data/e1scan_r2/va{va}_vf{vf}_s{s}.txt", ndmin=2)
            ok = d[:, 0] == 0
            P[i, j] = ok.mean()
            if ok.any(): T[i, j] = d[ok, 1].mean()
    im = a.imshow(P, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(VA)):
        for j in range(len(VF)):
            txt = f"{T[i,j]:.0f}" if not np.isnan(T[i, j]) else "×"
            a.text(j, i, txt, ha="center", va="center", fontsize=9, color="white" if P[i, j] > 0.6 else "0.2")
    a.set_xticks(range(len(VF)), VF); a.set_yticks(range(len(VA)), VA)
    a.set_xlabel("$v_f^0$"); a.set_title(f"sep {s} ($\\ell$ = {1.5*s:.0f})")
axs[0].set_ylabel("$v_a^0$")
fig.colorbar(im, ax=axs, label="fraction annihilated (8 trials)", shrink=0.9)
fig.suptitle("lone e1 pair, two-low rule: numbers are mean decoding time; × = none annihilated (string runs away)", fontsize=11)
save(fig, "e1scan_r2", dpi=140, bbox_inches="tight")
