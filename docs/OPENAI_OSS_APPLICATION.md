# OpenAI Codex for Open Source — Application Preparation

**Official Programme Page**: <https://openai.com/form/codex-for-oss/>

> [!NOTE]
> This document is prepared strictly from verified official programme criteria and genuine project facts. Do **not** fabricate personal details, GitHub metrics, or external adoption before submitting.

---

## 1. Published Programme Overview & Benefits

According to OpenAI's official **Codex for Open Source** programme documentation:
- **ChatGPT Pro with Codex (6 months)**: Access for day-to-day coding, issue triage, PR reviews, and maintainer workflows.
- **API Credits (Codex Open Source Fund)**: Conditional credits for open-source maintenance automation (e.g., automated PR review / release workflows).
- **Codex Security Access**: Conditional access for core maintainers with write access on repositories requiring deeper security coverage.

---

## 2. Official Eligibility Criteria

1. **Maintainer Status**: Primary or core maintainer (with write/admin access) of an active open-source project, or maintainer of a widely used public project.
2. **Project Impact**: Meaningful usage, broad adoption, or clear importance to the software ecosystem (OpenAI notes that projects fulfilling a vital niche role may still apply and explain their ecosystem importance).
3. **Public Presence**: Active ChatGPT account, public GitHub profile URL, and public repository URL.

---

## 3. Honest Eligibility Assessment for TradeIntel

| Criterion | Current Status | Assessment |
| :--- | :--- | :--- |
| **Core Maintainer Status** | Yes (Project creator & sole maintainer) | Met once public GitHub repository is published under your account. |
| **Public Repository & Profile** | **Pending publication** | Must push `release/open-source-v1` to public GitHub (`TradeIntel`) first. |
| **Meaningful Usage / Ecosystem Adoption** | **Not yet established (brand-new public release)** | TradeIntel is a newly open-sourced project (`0` external stars/forks/contributors at launch). It does **not** yet have broad third-party adoption. |
| **Technical Substance & Ecosystem Niche** | Strong | Addresses an underserved niche: leakage-free, Indian-market (`NSE`/`BSE`) quantitative research with strict probability calibration and statutory cost modeling (`₹1,000` / `₹10` paper risk discipline). |

**Honest Verdict**: **Borderline / Early-Stage.** Because TradeIntel is newly published with no existing external user base yet, acceptance is **not guaranteed**. Your strongest chance is applying transparently after publishing the repository, tagging `v1.0.0`, and ideally onboarding initial community feedback/issues — or applying now while explicitly framing TradeIntel as a newly open-sourced specialized research platform rather than claiming existing adoption.

---

## 4. Existing Evidence vs. Missing Evidence

### Existing Verified Evidence
- Complete, working Python codebase (`src/`, `research/`, `tests/`) with Apache-2.0 licence.
- Automated CI pipelines (`.github/workflows/tests.yml`, `lint.yml`, `security.yml`).
- Genuine negative-result scientific reporting (`docs/BENCHMARKS.md`, `docs/MODEL_CARD.md`) and strict paper-only safety boundaries.
- Reproducible benchmark CLI (`scripts/run_benchmark.py`) and model inventory (`docs/MODEL_INVENTORY.md`).

### Missing / Required Before Applying
- Public GitHub repository URL (`https://github.com/<your-username>/TradeIntel`) and `v1.0.0` tag live on GitHub.
- Your personal GitHub profile URL and ChatGPT account email.
- (Recommended for stronger odds) Initial release traction, external issues/PRs, or PyPI package publication.

---

## 5. Truthful Application Draft

> **Project Name**: TradeIntel  
> **Repository URL**: `https://github.com/<your-github-username>/TradeIntel`  
> **Role**: Creator & Core Maintainer  
> **Licence**: Apache-2.0  
>
> **Project Description**:  
> TradeIntel is an open-source, strictly paper-only AI quantitative research and market forecasting platform focused on Indian financial markets (NSE/BSE). Unlike retail trading scripts that omit transaction friction or leak future data, TradeIntel implements purged chronological walk-forward validation, Platt/temperature probability calibration, conformal prediction intervals, Ledoit-Wolf out-of-distribution detection, and exact Indian statutory cost modeling (STT, GST, stamp duty, SEBI/exchange fees, and sell-side DP charges) under micro-capital risk constraints.  
>
> **Maintainer Responsibilities & How Codex Helps**:  
> As the primary maintainer, I manage issue triage, PR review, CI/security auditing, and roadmap execution (adding verified point-in-time NSE corporate-action adjustments, historical index membership tracking to reduce survivorship bias, and cross-platform packaging). Codex and Codex Security would directly accelerate automated PR review for temporal-leakage checks, test expansion across our 460+ test suite, and continuous security auditing.  
>
> **Current Stage Note**:  
> TradeIntel is a newly open-sourced project (`v1.0.0`) transitioning from an active local research platform to a public community repository; we are seeking maintainer support to harden packaging, automate leakage/cost regression reviews, and grow Indian quant open-source contributions.

---

## 6. Exact Submission Steps (User Action Required)

1. Publish `TradeIntel` to GitHub as a **public** repository and push `v1.0.0`.
2. Ensure your GitHub profile is public and lists your active repositories.
3. Visit <https://openai.com/form/codex-for-oss/> while signed into your ChatGPT account.
4. Fill in your personal name, ChatGPT email, GitHub profile URL, and public `TradeIntel` repository URL using the truthful draft above.
5. Submit the form yourself (never use automated bots or fabricated metrics).
