"""Small regression check. Run from repository root with python code/check.py."""
from simulator import multi_run
from math_compute import final_size_bisect_HER
from math import exp

for kind, params in [
    ("HER", dict(n_l=80,n_h=20,p_ll=.1,p_hh=.1,p_hl=.05)),
    ("HBA", dict(n_l=80,n_h=20,n0_l=5,n0_h=5,nt_l=4,nt_h=1,m_l=5,m_h=5,p_ll=.8,p_hh=.8))
]:
    def sample():
        return multi_run(net_type=kind, net_params=params, model_type="SIRC",
                         model_params=dict(beta=.2,gamma=.1,psi=.1), runs=3, seed=42)
    a,b = sample(),sample()
    assert [x["seed"] for x in a] == [42,43,44]
    for x,y in zip(a,b):
        assert x["history"] == y["history"]
        for h in x["history"]:
            assert h["C"] == 20 and h["S"]+h["I"]+h["R"] == 80
        assert abs(x["cum_I_ratio"] - (1-h["S"]/80)) < 1e-10
    print(kind, "OK")
r = final_size_bisect_HER(2.)
assert r > .5 and abs(1-exp(-2*r)-r)<1e-8
print("HER final size OK")
