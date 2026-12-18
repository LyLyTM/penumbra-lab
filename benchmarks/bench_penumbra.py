"""Benchmark tables for penumbra-lab. Run: python benchmarks/bench_penumbra.py"""
import numpy as np

from penumbra_lab.core import (
    batch_union,
    brute_force_min_k,
    cauchy_slack,
    certify,
    certify_rows,
    gen_keys_queries,
    optimal_k,
    output_error,
    point_est,
    quantize_keys,
    scores,
    shadow_ub,
    stale_shadow,
    tree_ub,
)

TAU = 0.9


def frac(S, UB, tau=TAU):
    return certify_rows(S, UB, tau)["exact_frac"]


def main():
    K, Q, labels = gen_keys_queries(seed=0)          # n=4096 d=64 share=0.5
    S = scores(K, Q)

    print("== 1. Exact fraction vs tau (oracle / shadow bits / tree chunk) ==")
    print("tau   oracle  sh2     sh3     sh4     sh6     tree16  tree64  tree256")
    for tau in (0.5, 0.8, 0.9, 0.95, 0.99):
        row = [frac(S, S, tau)]
        row += [frac(S, shadow_ub(K, Q, b), tau) for b in (2, 3, 4, 6)]
        row += [frac(S, tree_ub(K, Q, labels, chunk=c), tau)
                for c in (16, 64, 256)]
        print(f"{tau:<5} " + "  ".join(f"{x:.4f}" for x in row))

    print("\n== 2. Bits: exact frac, shadow-score cost, total (tau=0.9) ==")
    print("cost model: exact_frac + (bits/16) for scoring all shadows,")
    print("storage = bits/16 of fp16 keys (+1 fp16 error norm per key)")
    print("bits  exact   shadow_cost  total   storage_rel  err_norm")
    for b in (1, 2, 3, 4, 5, 6, 8):
        e = frac(S, shadow_ub(K, Q, b))
        err = quantize_keys(K, b)[1].mean()
        print(f"{b:<5} {e:.4f}  {b/16:.4f}       {e + b/16:.4f}  "
              f"{b/16 + 1/64:.4f}       {err:.3f}")

    print("\n== 3. Cauchy slack |q.e|/(||q|| ||e||) vs d ==")
    print("d     mean    p50     p99     1/sqrt(d)  mean*sqrt(d)")
    for d in (8, 16, 32, 64, 128, 256):
        st = cauchy_slack(d=d, seed=1)
        print(f"{d:<5} {st['mean']:.4f}  {st['p50']:.4f}  {st['p99']:.4f}  "
              f"{st['inv_sqrt_d']:.4f}     {st['mean']*np.sqrt(d):.3f}")

    print("\n== 4. Exact frac vs d (shadow4, tau=0.9; oracle alongside) ==")
    for d in (16, 32, 64, 128, 256):
        Kd, Qd, _ = gen_keys_queries(d=d, seed=0)
        Sd = scores(Kd, Qd)
        print(f"d={d:<4} oracle={frac(Sd, Sd):.4f}  "
              f"shadow4={frac(Sd, shadow_ub(Kd, Qd, 4)):.4f}  "
              f"ratio={frac(Sd, shadow_ub(Kd, Qd, 4))/frac(Sd, Sd):.2f}")

    print("\n== 5. Exact frac vs N (shadow4 / oracle, tau=0.9) ==")
    for n in (512, 1024, 4096, 16384, 65536):
        Kn, Qn, _ = gen_keys_queries(n=n, clusters=max(8, n // 64), seed=0)
        Sn = scores(Kn, Qn)
        print(f"N={n:<6} oracle={frac(Sn, Sn):.4f}  "
              f"shadow4={frac(Sn, shadow_ub(Kn, Qn, 4)):.4f}")

    print("\n== 5b. Exact frac vs N, clusters fixed at 64 (counts in keys) ==")
    for n in (512, 1024, 4096, 16384, 65536):
        Kn, Qn, _ = gen_keys_queries(n=n, clusters=64, seed=0)
        Sn = scores(Kn, Qn)
        fo, fs = frac(Sn, Sn), frac(Sn, shadow_ub(Kn, Qn, 4))
        print(f"N={n:<6} oracle={fo:.4f} ({fo*n:.0f})  shadow4={fs:.4f} ({fs*n:.0f})")

    print("\n== 6. Cluster tightness share (tree64 vs shadow4, tau=0.9) ==")
    for share in (0.1, 0.3, 0.5, 0.7, 0.9, 0.98):
        Ks, Qs, lab = gen_keys_queries(share=share, seed=0)
        Ss = scores(Ks, Qs)
        print(f"share={share:<5} oracle={frac(Ss, Ss):.4f}  "
              f"shadow4={frac(Ss, shadow_ub(Ks, Qs, 4)):.4f}  "
              f"tree64={frac(Ss, tree_ub(Ks, Qs, lab, chunk=64)):.4f}  "
              f"tree64rand={frac(Ss, tree_ub(Ks, Qs, lab, chunk=64, semantic=False)):.4f}")

    print("\n== 7. Query scale / temperature (shadow4, tau=0.9) ==")
    for qs in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        Kq, Qq, _ = gen_keys_queries(qscale=qs, seed=0)
        Sq = scores(Kq, Qq)
        print(f"qscale={qs:<4} oracle={frac(Sq, Sq):.4f}  "
              f"shadow4={frac(Sq, shadow_ub(Kq, Qq, 4)):.4f}")

    print("\n== 8. Unsound / probabilistic bounds (bits=4, tau=0.9) ==")
    print("bound            exact   viol_rate  min_mass  mean_mass")
    st = certify_rows(S, point_est(K, Q, 4), TAU)
    print(f"point-est        {st['exact_frac']:.4f}  {st['violation_rate']:.3f}"
          f"      {st['min_mass']:.4f}    {st['true_mass']:.4f}")
    for z in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 8.0):
        st = certify_rows(S, shadow_ub(K, Q, 4, z=z), TAU)
        tag = " (=deterministic)" if z == 8.0 else ""
        print(f"z={z:<4}           {st['exact_frac']:.4f}  "
              f"{st['violation_rate']:.3f}      {st['min_mass']:.4f}    "
              f"{st['true_mass']:.4f}{tag}")

    print("\n== 8b. z-bound violation rate over 512 queries (bits=4) ==")
    Kz, Qz, _ = gen_keys_queries(nq=512, seed=0)
    Sz = scores(Kz, Qz)
    for z in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 8.0):
        ub = point_est(Kz, Qz, 4) if z == 0 else shadow_ub(Kz, Qz, 4, z=z)
        st = certify_rows(Sz, ub, TAU)
        print(f"z={z:<4} exact={st['exact_frac']:.4f}  viol={st['violation_rate']:.3f}"
              f"  min_mass={st['min_mass']:.4f}")

    print("\n== 9. Clipping the quantizer range (bits=4, tau=0.9) ==")
    print("clip  exact   err_norm_mean  err_norm_p99")
    for clip in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        err = quantize_keys(K, 4, clip=clip)[1]
        print(f"{clip:<5} {frac(S, shadow_ub(K, Q, 4, clip=clip)):.4f}  "
              f"{err.mean():.3f}          {np.quantile(err, 0.99):.3f}")

    print("\n== 10. Stale shadow: keys drift after shadow is built (bits=4) ==")
    print("drift  exact   viol_rate  min_mass | inflated err: exact  viol")
    for drift in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3):
        a = stale_shadow(K, Q, 4, drift, seed=2)
        b = stale_shadow(K, Q, 4, drift, seed=2, inflate=True)
        print(f"{drift:<6} {a['exact_frac']:.4f}  {a['violation_rate']:.3f}"
              f"      {a['min_mass']:.4f}   | {b['exact_frac']:.4f}  "
              f"{b['violation_rate']:.3f}")

    print("\n== 11. Batch union of exact sets (bits=4, tau=0.9) ==")
    for nq in (1, 2, 4, 8, 16, 32, 64):
        _, Qb, _ = gen_keys_queries(nq=nq, seed=3)
        # reuse same keys: regenerate with same seed gives same K only if
        # nq does not affect K draws (it does not: K drawn first)
        Kb, _, _ = gen_keys_queries(nq=nq, seed=3)
        st = batch_union(Kb, Qb, 4)
        print(f"batch={nq:<3} per_row={st['per_row']:.4f}  union={st['union']:.4f}"
              f"  union/per_row={st['union']/max(st['per_row'],1e-9):.2f}")

    print("same-cluster batch=64 (queries aligned to one cluster):")
    Kb, Qb, lab = gen_keys_queries(nq=64, seed=3)
    cen = Kb[lab == 0].mean(axis=0)
    rr = np.random.default_rng(0)
    Qsame = (cen / np.linalg.norm(cen) * np.sqrt(Kb.shape[1]) * 0.7
             + rr.normal(size=(64, Kb.shape[1])) * 0.5) * 2.0
    st = batch_union(Kb, Qsame, 4)
    print(f"  per_row={st['per_row']:.4f}  union={st['union']:.4f}")

    print("\n== 12. Output error vs tau; value-norm adversarial correlation ==")
    r = np.random.default_rng(4)
    V = r.normal(size=(K.shape[0], 32))
    # adversarial: value norm grows as score falls (skipped keys carry more)
    w_rank = np.argsort(np.argsort(-S.mean(axis=0))) / K.shape[0]
    V_adv = V * (0.2 + 3.0 * w_rank)[:, None]
    for tau in (0.5, 0.8, 0.9, 0.95, 0.99):
        print(f"tau={tau:<5} rel_err={output_error(K, Q, V, 4, tau):.4f}  "
              f"rel_err_advV={output_error(K, Q, V_adv, 4, tau):.4f}")

    print("\n== 13. Greedy-by-ub vs brute-force optimum (N=16, bits=3) ==")
    gaps, rel = [], []
    rr = np.random.default_rng(5)
    for _ in range(60):
        Kg, Qg, _ = gen_keys_queries(n=16, clusters=4, nq=1,
                                     seed=int(rr.integers(1_000_000)))
        s = scores(Kg, Qg)[0]
        ub = shadow_ub(Kg, Qg, 3)[0]
        kg, _, _ = certify(s, ub, TAU)
        ko = brute_force_min_k(s, ub, TAU)
        gaps.append(kg - ko)
        rel.append(kg / max(ko, 1))
    print(f"mean gap={np.mean(gaps):.3f} keys  max gap={max(gaps)}  "
          f"mean k_greedy/k_opt={np.mean(rel):.3f}  "
          f"optimal in {np.mean([g == 0 for g in gaps]):.2%} of cases")
    print("adversarial abstract slack (s, ub-s independent, N=64):")
    for slack in (0.5, 1.0, 2.0, 4.0):
        gaps = []
        for _ in range(2000):
            s = rr.normal(0, 2, 64)
            ub = s + np.abs(rr.normal(0, slack, 64))
            kg, _, _ = certify(s, ub, TAU)
            gaps.append(kg - optimal_k(s, ub, TAU))
        print(f"  slack={slack}: mean gap={np.mean(gaps):.3f}  max={max(gaps)}"
              f"  optimal {np.mean([g == 0 for g in gaps]):.2%}")


if __name__ == "__main__":
    main()
