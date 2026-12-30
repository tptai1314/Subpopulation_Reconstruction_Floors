import glob
import pandas as pd

corpus = open("paper/sections/experiments.tex", encoding="utf-8").read()
for tf in sorted(glob.glob("paper/tables/*.tex")):
    corpus += "\n" + open(tf, encoding="utf-8").read()

syn = pd.read_csv("results/step1_tabular/test1_synthetic.csv")
acs = pd.read_csv("results/step1_tabular/test1_acs_race.csv")
acst2 = pd.read_csv("results/step1_tabular/test2_acs_race_sex.csv")
c3 = pd.read_csv("results/step3a_cifar10/cifar10_step3a_3seed_summary.csv")
ca_p = pd.read_csv("results/step3b_celeba/celeba_test1_attr_minority_pixel.csv")
cm_p = pd.read_csv("results/step3b_celeba/celeba_test1_male_young_pixel.csv")
c3a = pd.read_csv("results/step3c_celeba/celeba_step3c_attr_minority_smiling_summary.csv")
c3m = pd.read_csv("results/step3c_celeba/celeba_step3c_male_young_smiling_summary.csv")

# Verify exact numbers & exact reported deltas
c3_e8_rew75 = c3[(c3["eps_overall"] == 8.0) & (c3["mode"] == "reweight") & (c3["q_mult"] == 0.75)].iloc[0]
c3_e8_pl100 = c3[(c3["eps_overall"] == 8.0) & (c3["mode"] == "plain") & (c3["q_mult"] == 1.00)].iloc[0]
c3_e16_rew75 = c3[(c3["eps_overall"] == 16.0) & (c3["mode"] == "reweight") & (c3["q_mult"] == 0.75)].iloc[0]
c3_e16_pl100 = c3[(c3["eps_overall"] == 16.0) & (c3["mode"] == "plain") & (c3["q_mult"] == 1.00)].iloc[0]

checks = [
    ("2.551", round(syn[(syn.gamma_bits == 0.5) & (syn.group == "POPULATION")]["abs_lb"].iloc[0], 3)),
    ("1.973", round(syn[(syn.gamma_bits == 0.5) & (syn.group == "MinA_TightScale")]["atk_abs"].iloc[0], 3)),
    ("2.460", round(syn[(syn.gamma_bits == 0.5) & (syn.group == "MinB_LowRank")]["atk_abs"].iloc[0], 3)),
    ("1.845", round(syn[(syn.gamma_bits == 2.0) & (syn.group == "MinA_TightScale")]["atk_abs"].iloc[0], 3)),
    ("0.977", round(acs[(acs.gamma_bits == 2.0) & (acs.group == "Asian_RAC6")]["abs_lb"].iloc[0], 3)),
    ("0.715", round(acst2[(acst2.target_eps == 16.0) & (acst2.mult == 0.75)]["min_abs_lb"].iloc[0], 3)),
    ("20.22", round(c3_e8_rew75["acc_min_mean"], 2)),
    ("55.10", round(c3_e16_rew75["acc_all_mean"], 2)),
    ("9.92", round(c3_e8_rew75["acc_min_mean"] - c3_e8_pl100["acc_min_mean"], 2)),
    ("1.69", round(c3_e8_pl100["acc_maj_mean"] - c3_e8_rew75["acc_maj_mean"], 2)),
    ("5.00", round(c3_e16_rew75["acc_min_mean"] - c3_e16_pl100["acc_min_mean"], 2)),
    ("0.90", round(c3_e16_pl100["acc_maj_mean"] - c3_e16_rew75["acc_maj_mean"], 2)),
    ("4200.1", round(ca_p[(ca_p.gamma_bits == 2.0) & (ca_p.group == "Bald")]["abs_lb"].iloc[0], 1)),
    ("4076.2", round(cm_p[(cm_p.gamma_bits == 2.0) & (cm_p.group == "Female_Old")]["abs_lb"].iloc[0], 1)),
    ("83.37", round(c3a[(c3a["eps_overall"] == 16.0) & (c3a["mode"] == "plain") & (c3a["q_mult"] == 0.75)]["acc_min_mean"].iloc[0], 2)),
    ("88.24", round(c3m[(c3m["eps_overall"] == 16.0) & (c3m["mode"] == "plain") & (c3m["q_mult"] == 0.75)]["acc_min_mean"].iloc[0], 2)),
]

ok = True
for s, v in checks:
    present = (s in corpus) and (abs(float(s) - float(v)) < 1e-6)
    if not present:
        ok = False
        print("MISMATCH:", s, v)
print("PROSE_TABLE_CSV_CROSSCHECK_PASS:", ok, f"({len(checks)}/{len(checks)})")
assert ok
