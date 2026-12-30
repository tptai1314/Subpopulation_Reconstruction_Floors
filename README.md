# Subpopulation Reconstruction Floors under Differential Privacy

Research codebase, SHA-256-verified experimental results, and ICML 2027 LaTeX manuscript for **Subpopulation Reconstruction Floors under Differential Privacy: When a Population Guarantee Hides a Predictable Group**.

## Repository Structure

```text
.
├── run_m10.py                           # Unified CLI launcher (step1, step2, step3-cifar, step3-celeba)
├── src/                                 # Core library & experiment scripts
│   ├── m10_core.py                      # PRV CMI, RDP, scale-invariant MoM LCB, Kronecker Hadamard, exact LPIPS
│   ├── step1_tabular_benchmark.py       # Step 1: Synthetic (d=16) + ACSIncome-CA 2024 (Race & Race x Sex, 5 seeds)
│   ├── step2a_cifar10_audit.py          # Step 2A: CIFAR-10 10-class Pixel & exact AlexNet LPIPS audit (Req. 6)
│   ├── step2b_cifar10_dpsgd_pilot.py    # Step 2B: CIFAR-10 1-seed WRN-16-4 GN pilot (16/16 runs)
│   ├── step3a_cifar10_full.py           # Step 3A: CIFAR-10 3-seed WRN-16-4 GN + Tax Curve + Multi-step attacks
│   ├── step3b_celeba_audit.py           # Step 3B: CelebA 64x64 identity-disjoint audit (202,599 faces / 10,176 IDs)
│   └── step3c_celeba_dpsgd.py           # Step 3C: CelebA 64x64 3-seed ResNet-18-GN-W32 Smiling (144 runs)
├── scripts/                             # EC2 GPU setup & batch execution scripts
│   ├── setup_ec2.sh
│   ├── run_step2_pilot.sh
│   ├── run_step3_suite.sh
│   └── requirements_ec2.txt
├── results/                             # All SHA-256-verified experimental CSVs & summaries
│   ├── step1_tabular/
│   ├── step2_cifar10_pilot/
│   ├── step3a_cifar10/
│   ├── step3b_celeba/
│   ├── step3c_celeba/
│   └── sha256sums.txt
├── paper/                               # ICML 2027 LaTeX manuscript, vector figures, CSV-bound tables & audits
│   ├── main.tex / main.pdf
│   ├── references_verified.bib
│   ├── sections/ & appendix/
│   ├── figures/ & tables/
│   ├── code/build_m10_figures_and_tables.py
│   └── audit/
├── docs/                                # Project handoff, experimental reports & review patch plan
└── archive/                             # Legacy early prototypes (test-M10.py, m10_step1_acs_standardized.py)
```

## Quick Reproduction

### 1. Regenerate Paper Figures, Tables & Consistency Checks (CPU, <10s)
```bash
python paper/code/build_m10_figures_and_tables.py
python paper/audit/verify_prose_csv.py
```

### 2. Run Experiments from Scratch
```bash
# Step 1 (CPU): Synthetic + ACSIncome-CA 2024 (place psam_p06.csv locally)
python run_m10.py step1 --dataset all

# Step 2 & Step 3 (EC2 NVIDIA L4 / A10G 24GB GPU)
chmod +x scripts/setup_ec2.sh scripts/run_step2_pilot.sh scripts/run_step3_suite.sh
./scripts/setup_ec2.sh
./scripts/run_step2_pilot.sh full
./scripts/run_step3_suite.sh cifar results/step2_cifar10_pilot/cifar10_audit_cache.json
./scripts/run_step3_suite.sh celeba
```

### 3. Compile LaTeX Manuscript
```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
