"""fg_preproc: Suprio's held-out preview table (backups/suprio_requests/2026-12-08_heldout_and_Zng_targets.pdf page 1,
transcribed): held-out MSE(ln|M|^2) of single stage-1 runs (20 epochs, seed 42), arm A = F_R, arm B = F_g, slim and
LLoCa. With one run per cell there is no seed spread; the only spread to read is how far the two architectures disagree
on the F_g effect, r = ln(MSE_B / MSE_A), across the 15 processes.

    python analysis/fg_preproc/suprio_table.py
"""
import numpy as np

# process: (half-width F_R, half-width F_g, slim A, slim B, LLoCa A, LLoCa B)
ROWS = {
    "bbx_hh": (0.44, 0.00, 32.4, 0.804, 0.566, 0.107),
    "bbx_hhh": (0.46, 0.14, 16.8, 0.345, 0.977, 2.33),
    "gb_bhh": (0.57, 0.21, 7.48, 0.304, 2.94, 0.448),
    "uux_zhh": (0.31, 0.32, 0.459, 0.326, 0.751, 1.36),
    "dux_wmhh": (0.30, 0.34, 1.15, 2.11, 9.98, 2.01),
    "uux_htamtap": (1.34, 0.32, 0.0476, 0.00284, 0.0133, 0.00121),
    "dux_htamvtx": (1.53, 0.63, 0.037, 0.00669, 0.0038, 0.000746),
    "udx_wpwpwm": (2.07, 0.74, 0.412, 0.566, 3.93, 0.573),
    "uux_zzz": (1.11, 0.39, 1.62, 28.1, 4.43, 2.88),
    "gg_udxwm": (0.29, 0.29, 0.00674, 0.00414, 0.0105, 0.000141),
    "gg_btxwp": (1.77, 1.19, 76.7, 6.07, 9.89, 1.85),
    "gg_ttxh": (0.86, 0.79, 11.9, 2.82, 2.43, 4.5),
    "gg_ttxz": (0.37, 0.20, 0.559, 2.93, 0.971, 0.81),
    "gg_ttxa": (2.03, 1.12, 2.81, 2.36, 0.393, 0.82),
    "ssx_hemep": (1.33, 0.34, 0.00844, 0.0011, 0.000134, 1.69e-05),
}


def read():
    n = list(ROWS)
    a = np.array([ROWS[k] for k in n])
    rs, rl = np.log(a[:, 3] / a[:, 2]), np.log(a[:, 5] / a[:, 4])
    d = rs - rl
    out = {"names": n, "r_slim": rs, "r_lloca": rl, "diff": d,
           "sd_diff": float(d.std(ddof=1)), "mad_diff": float(1.4826 * np.median(np.abs(d - np.median(d)))),
           # a held-out MSE far above the half-width squared cannot come from the per-event shape alone
           "rmse_over_hw": {k: (float(np.sqrt(ROWS[k][3]) / ROWS[k][1]) if ROWS[k][1] else None) for k in n}}
    return out


if __name__ == "__main__":
    o = read()
    for k, rs, rl, d in zip(o["names"], o["r_slim"], o["r_lloca"], o["diff"]):
        print(f"{k:12s} ln(B/A) slim {rs:+.2f}  LLoCa {rl:+.2f}  slim-LLoCa {d:+.2f}  sqrt(MSE_B slim)/hw_g "
              f"{o['rmse_over_hw'][k] if o['rmse_over_hw'][k] is None else round(o['rmse_over_hw'][k], 1)}")
    i = o["names"].index("uux_zzz")
    others = np.delete(o["diff"], i)
    print("sd of slim-LLoCa over the 15: %.2f (robust %.2f); without ZZZ: %.2f; ZZZ's %.2f = %.1f sd of the others"
          % (o["sd_diff"], o["mad_diff"], others.std(ddof=1), o["diff"][i], (o["diff"][i] - others.mean()) / others.std(ddof=1)))
    print("ln(B/A) slim: ZZZ %.2f; the others' range %.2f to %.2f" % (o["r_slim"][i], np.delete(o["r_slim"], i).min(),
                                                                   np.delete(o["r_slim"], i).max()))
