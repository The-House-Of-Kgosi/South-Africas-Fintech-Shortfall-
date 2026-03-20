# 🔓 The Open Door
### SA Fintech Expansion · Banking Fraud Crisis · ML Fraud Detection

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn)
![Domain](https://img.shields.io/badge/Domain-FinTech%20%7C%20Fraud%20Detection%20%7C%20Risk-navy)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Thesis

> *South Africa's fintech expansion has materially reduced the friction of financial access. It has simultaneously reduced the friction of financial fraud by the same architectural mechanisms. Every fintech innovation has a corresponding fraud vector that opened at exactly the same moment. Financial inclusion and financial fraud share the same enabling architecture — and SA's regulatory framework has not kept pace with either.*

---

## The Core Mechanism

```
Fintech Innovation          →    Corresponding Fraud Vector
─────────────────────────────────────────────────────────────
Instant EFT                 →    APP fraud (irreversible transfer)
Digital account opening     →    Synthetic identity fraud
Mobile banking + SMS OTP    →    SIM swap account takeover
USSD banking access         →    Social engineering at scale
Remote KYC / selfie FICA    →    Weak identity verification gap
New account incentives      →    Mule account proliferation
```

**The irony is structural. The same architecture that banked the unbanked also exposed them to fraud.**

---

## Statistical Evidence

| Metric | Value |
|---|---|
| Total banking fraud 2015 | R2.7 Billion |
| Total banking fraud 2023 | R9.8 Billion |
| Growth | **+263%** |
| APP fraud growth 2015–2023 | **+1,678%** |
| APP fraud share of total (2023) | **33%** |
| Fraud losses vs digital users (r) | **0.968** |
| Instant EFT vs APP fraud (r) | **0.997** |
| Digital openings vs synthetic ID fraud (r) | **0.992** |

**All three correlations above 0.96 — structurally co-determined, not coincidental.**

---

## The Four Fraud Types Modelled

### 1. APP Fraud (Authorised Push Payment)
Victim is socially engineered into initiating an instant EFT to a mule account. Funds are withdrawn within minutes. **The bank did everything correctly — and still lost.** The key vulnerability: instant EFT is irreversible. Recovery probability drops to near-zero within 30 minutes.

### 2. SIM Swap Fraud
Criminal acquires victim's identity data, impersonates them at a mobile store, ports the number to their SIM. All OTP authentication then routes to the criminal. **SMS-based OTP — the standard SA bank authentication method — became the attack surface the moment mobile banking scaled.**

### 3. Synthetic Identity Fraud (The Long Con)
Criminal constructs a plausible identity using real and fabricated data, opens a digital account, spends 12–18 months building a credit profile, then executes a "bust-out" — maxing all credit and disappearing. **Digital onboarding with weak FICA verification is the enabler.**

### 4. Account Takeover
New device + unusual location + credential stuffing = full account access. **The scale of fintech adoption created a vast credential attack surface without corresponding behavioural baseline monitoring.**

---

## International Comparison

| Country | Fraud Rate | vs SA | Key Control Implemented |
|---|---|---|---|
| **South Africa** | **18.5 bps** | — | Limited real-time detection |
| United Kingdom | 8.2 bps | 2.3× better | Mandatory APP reimbursement (PSR 2024) |
| Australia | 6.5 bps | 2.8× better | Scams Mandatory Code, bank/telco liability |
| Singapore | 3.8 bps | **4.9× better** | MAS real-time ML scoring mandate |

**SA's fraud rate is nearly 5× Singapore's. The controls that Singapore implemented in 2022 are available. SA has not mandated them.**

---

## ML Fraud Detection Model

Trained on 50,000 synthetic SA banking transactions with SA-specific fraud features.

| Model | AUC | Avg Precision | CV AUC |
|---|---|---|---|
| Gradient Boosting | **0.892** | **0.403** | **0.904** |
| Logistic Regression | 0.888 | 0.359 | 0.900 |
| Random Forest | 0.867 | 0.298 | 0.878 |

**Top fraud signals (SA-specific):**
1. SIM changed last 48 hours ← strongest single predictor
2. Beneficiary added last 24 hours
3. Unusual login location
4. Amount vs 30-day average (anomaly ratio)
5. VPN detected + IP country mismatch

---

## Outputs & Visualisations

### Chart 1: Fintech Growth vs Fraud Correlation (6-panel)
Fraud losses vs digital users, breakdown by fraud type, instant EFT vs APP fraud, fraud density per user, onboarding vs synthetic ID, APP fraud share trend.

![Fintech Fraud Correlation](images/01_fintech_fraud_correlation.png)

---

### Chart 2: Fraud Typology Deep-Dive
Step-by-step anatomy of APP fraud and SIM swap, synthetic identity bust-out timeline, FICA verification gap analysis.

![Fraud Typology](images/02_fraud_typology.png)

---

### Chart 3: Payment Rail & Regulatory Gap
EFT irreversibility window, SA vs peer fraud rates, what UK/Australia/Singapore implemented, SA regulatory speed gap.

![Payment Rail](images/03_payment_rail_regulatory.png)

---

### Chart 4: ML Fraud Detection Dashboard
ROC curves, precision-recall curves, confusion matrix, feature importance, fraud score distribution, threshold analysis.

![ML Fraud Detection](images/04_ml_fraud_detection.png)

---

## Policy Recommendations

| Recommendation | Precedent | SA Status |
|---|---|---|
| **Confirmation of Payee** before any EFT | UK (2020) | Not implemented |
| **APP fraud receiving bank liability** | UK PSR (2024) | Not implemented |
| **SIM swap 24–48h banking freeze** | Australia | Not implemented |
| **Real-time ML scoring** on all transactions >R500 | Singapore MAS (2022) | Voluntary only |
| **SABRIC shared fraud intelligence** (real-time) | Netherlands | Partial |
| **Mandatory FICA digital standards** with minimum scores | EU eIDAS | Voluntary |

---

## How to Run

```bash
git clone https://github.com/KgosietsileMokoena/sa-fintech-fraud.git
cd sa-fintech-fraud
pip install -r requirements.txt
python sa_fintech_fraud.py
```

---

## Project Structure

```
sa-fintech-fraud/
│
├── sa_fintech_fraud.py           # Full analysis + ML pipeline
├── requirements.txt
├── README.md
├── sa_sabric_fintech_data.csv    # SABRIC/fintech annual data
├── sa_transaction_dataset.csv    # 50k transaction ML dataset
│
└── images/
    ├── 01_fintech_fraud_correlation.png
    ├── 02_fraud_typology.png
    ├── 03_payment_rail_regulatory.png
    └── 04_ml_fraud_detection.png
```

---

## Data Sources

- **SABRIC** — Annual Banking Crime Statistics (2015–2023)
- **SARB** — National Payment System Annual Reports
- **FSCA** — Annual Reports and conduct statistics
- **FIC** — Financial Intelligence Centre Annual Reports
- **PASA** — Payments Association of SA
- **UK PSR** — Payment Systems Regulator APP fraud data
- **ACCC Australia** — Scams statistics
- **MAS Singapore** — Payment fraud statistics and mandates

---

## Skills Demonstrated

- **Fraud Analytics**: Fraud typology, SABRIC data analysis, correlation analysis
- **Machine Learning**: Gradient Boosting, class imbalance handling, threshold optimisation
- **Risk Management**: Fraud risk modelling, SA-specific fraud vectors, regulatory gap analysis
- **FinTech Domain**: SA payment rails, FICA compliance, USSD/mobile banking architecture
- **Policy Analysis**: International benchmark, regulatory recommendation framework
- **Python**: scikit-learn, Pandas, NumPy, Matplotlib, SciPy

---

## Author

**Kgosietsile Mpho Mokoena**
📧 Kgosi.m.mokoena@outlook.com
📍 Johannesburg, South Africa
🎓 BA PPE — University of South Africa (Expected 2027)

*Certifications: AI in Finance (AI CERTs) · IBM Machine Learning · NYIF Risk Management · UPenn Regulatory Compliance · UPenn FinTech · Microsoft CRM & AI · Google Data Analytics*
