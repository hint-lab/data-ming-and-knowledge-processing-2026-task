#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验三：医学文档实体与关系抽取（Prompt A 基础版 / Prompt B 强证据版）。

任务：在同一批 12 篇公开医学摘要（Europe PMC，PMID 可查）上，用同一模型
（Qwen2.5-3B-Instruct，贪心解码）和同一套 Schema 运行两版提示词，比较实体/关系
抽取的 P/R/F1、非法关系比例、类型约束违规与无证据记录数，并导出可溯源的三元组。

Prompt A：输出 head/head_type/relation/tail/tail_type/doc_id/para_id，不输出 evidence。
Prompt B：每条三元组必须再给出原文 evidence（逐字引用、不得改写）；找不到逐字证据就放弃该条。

用法：
    python main.py                         # 默认：读取内置的 12 篇摘要、30 条黄金标注与两版抽取结果，
                                           # 重算全部指标并导出（无需 GPU / 模型）
    python main.py --output-dir out        # 产物写到 out/（默认：系统临时目录/exp03_results）
    python main.py --extract               # 用本地 Qwen2.5-3B-Instruct 重新运行 Prompt A/B
                                           # （需要 torch、transformers 与模型目录，见 --model-dir）
    python main.py --extract --max-new-tokens 512

默认产物：metrics.csv、per_doc_metrics.csv、triple_details.csv、triples_export.csv/json、
triples_verified.csv/json、triples_export_rejected.csv、export_summary.json、
error_cases.csv、task_comparison.csv、route_comparison.csv、short_practice.csv、schema.csv
以及 prompts/{system,prompt_A,prompt_B}.txt。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import time
from pathlib import Path

# ==================== 1. 固定设置与 Schema ====================
SEED = 42
ENTITY_TYPES = ("DRUG", "DISEASE", "GENE", "GENE_MUTATION")
RELATIONS = ("治疗", "抑制", "诱发", "突变")
RELATION_TYPES = {
    "治疗": {("DRUG", "DISEASE")},
    "抑制": {("DRUG", "GENE"), ("DRUG", "GENE_MUTATION")},
    "诱发": {("GENE_MUTATION", "DISEASE"), ("DISEASE", "DISEASE")},
    "突变": {("GENE", "DISEASE")},
}

# 实体名归一化用到的常见缩写/全称映射
ALIASES = {
    "nsclc": "non small cell lung cancer",
    "crc": "colorectal cancer",
    "gist": "gastrointestinal stromal tumor",
    "gists": "gastrointestinal stromal tumor",
    "h pylori": "helicobacter pylori",
    "egfr t790m": "egfr t790m mutation",
    "braf v600e": "braf v600e mutation",
    "kit exon 9": "kit exon 9 mutation",
    "epidermal growth factor receptor": "egfr",
    "human epidermal growth factor receptor 2": "her2",
    "hboc": "hereditary breast and ovarian cancer",
}

REQUIRED_TRIPLE_FIELDS = ("head", "head_type", "relation", "tail", "tail_type", "doc_id", "para_id")
EXPORT_FIELDS = ["head", "head_type", "relation", "tail", "tail_type", "doc_id", "para_id", "evidence", "verification"]


def norm_text(s: str) -> str:
    s = str(s or "").strip().lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def canon_entity(s: str) -> str:
    n = norm_text(s)
    for a, b in sorted(ALIASES.items(), key=lambda kv: -len(kv[0])):
        if a in n:
            n = n.replace(a, b)
    n = re.sub(r"^(the|a|an)\s+", "", n)
    return n


def entity_match(a: str, b: str) -> bool:
    """实体名匹配：归一化后相等，或在词边界上互相包含（如 EGFR 与 EGFR gene）。"""
    na, nb = canon_entity(a), canon_entity(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    short, long_ = sorted((na, nb), key=len)
    if len(short) < 3:
        return False
    return re.search(r"(?<![a-z0-9])" + re.escape(short) + r"(?![a-z0-9])", long_) is not None


def relation_legal(relation: str) -> bool:
    return str(relation).strip() in RELATIONS


def types_legal(relation: str, head_type: str, tail_type: str) -> bool:
    rel = str(relation).strip()
    return (str(head_type).strip().upper(), str(tail_type).strip().upper()) in RELATION_TYPES.get(rel, set())


def norm_ws(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ==================== 2. 数据：12 篇摘要 / 30 条黄金标注 / 两版抽取结果 / 对照表 ====================
# docs: 12 篇公开摘要（来源 Europe PMC，字段：doc_id, pmid, title, journal, year, source, url, paragraphs）
# gold: 30 条人工标注三元组（每条带 para_id 与逐字 evidence）
# runs: Prompt A / Prompt B 的模型输出（A 有 1 篇输出不是完整 JSON，parse_ok=false，计 0 条）
_DOCS_JSON = r'''[{"doc_id":"doc_01","pmid":"15118073","title":"Activating mutations in the epidermal growth factor receptor underlying responsiveness of non-small-cell lung cancer to gefitinib.","journal":"The New England journal of medicine","year":"2004","source":"Europe PMC","url":"https://europepmc.org/article/MED/15118073","paragraphs":[{"para_id":"para_01","text":"Background: Most patients with non-small-cell lung cancer have no response to the tyrosine kinase inhibitor gefitinib, which targets the epidermal growth factor receptor (EGFR). However, about 10 percent of patients have a rapid and often dramatic clinical response. The molecular mechanisms underlying sensitivity to gefitinib are unknown."},{"para_id":"para_02","text":"Methods: We searched for mutations in the EGFR gene in primary tumors from patients with non-small-cell lung cancer who had a response to gefitinib, those who did not have a response, and those who had not been exposed to gefitinib. The functional consequences of identified mutations were evaluated after the mutant proteins were expressed in cultured cells."},{"para_id":"para_03","text":"Results: Somatic mutations were identified in the tyrosine kinase domain of the EGFR gene in eight of nine patients with gefitinib-responsive lung cancer, as compared with none of the seven patients with no response (P<0.001). Mutations were either small, in-frame deletions or amino acid substitutions clustered around the ATP-binding pocket of the tyrosine kinase domain. Similar mutations were detected in tumors from 2 of 25 patients with primary non-small-cell lung cancer who had not been exposed to gefitinib (8 percent). All mutations were heterozygous, and identical mutations were observed in multiple patients, suggesting an additive specific gain of function. In vitro, EGFR mutants demonstrated enhanced tyrosine kinase activity in response to epidermal growth factor and increased sensitivity to inhibition by gefitinib."},{"para_id":"para_04","text":"Conclusions: A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib. These mutations lead to increased growth factor signaling and confer susceptibility to the inhibitor. Screening for such mutations in lung cancers may identify patients who will have a response to gefitinib."}]},{"doc_id":"doc_02","pmid":"42757013","title":"Mechanisms of acquired resistance to osimertinib in EGFR T790M-Positive lung adenocarcinoma.","journal":"Frontiers in genetics","year":"2026","source":"Europe PMC","url":"https://europepmc.org/article/MED/42757013","paragraphs":[{"para_id":"para_01","text":"Background: Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations. The clinical utility of this agent, however, faces considerable constraints due to the unavoidable emergence of acquired resistance mechanisms. Understanding the molecular basis of osimertinib resistance holds paramount importance for determining optimal follow-up treatment approaches."},{"para_id":"para_02","text":"Methods: Clinical information from 86 lung adenocarcinoma patients carrying EGFR T790M mutations who showed disease advancement following osimertinib therapy was examined retrospectively, spanning the period from January 2018 through December 2023. Genomic characterization was conducted via next-generation sequencing on tissue or liquid biopsy specimens collected after resistance developed. Protein expression alterations were assessed through immunohistochemical staining, while critical resistance pathways underwent validation using cell line models."},{"para_id":"para_03","text":"Results: Among the 86-patient cohort, the median duration before disease progression reached 14.2 months. Genomic characterization identified these predominant resistance pathways: C797S mutations in EGFR (23.3%), amplification of MET (15.1%), amplification of HER2 (8.1%), mutations in PIK3CA (7.0%), transformation to small cell lung cancer (9.3%), and epithelial-mesenchymal transition (12.8%). Concurrent presence of multiple resistance mechanisms was detected in 24.4% of the patient population. Within the C797S mutation subset, 65.0% exhibited C797S/T790M in cis arrangement, 30.0% demonstrated trans arrangement, and 5.0% showed mixed configurations. Laboratory validation established that MET amplification confers resistance via bypass activation of both ERK and AKT signaling cascades. The poorest clinical outcomes were observed among patients undergoing histological transformation (median overall survival from confirmed progression: 8.3 months)."},{"para_id":"para_04","text":"Conclusion: Remarkable heterogeneity characterizes the resistance mechanisms emerging against osimertinib in EGFR T790M-positive lung adenocarcinoma, with EGFR secondary mutations, bypass signaling pathway activation, and histological transformation representing the primary categories. Detection of specific resistance mechanisms enables tailored subsequent therapeutic approaches, with potential outcome improvements achievable through combination strategies incorporating targeted agents or immunotherapy."}]},{"doc_id":"doc_03","pmid":"11248153","title":"Use of chemotherapy plus a monoclonal antibody against HER2 for metastatic breast cancer that overexpresses HER2.","journal":"The New England journal of medicine","year":"2001","source":"Europe PMC","url":"https://europepmc.org/article/MED/11248153","paragraphs":[{"para_id":"para_01","text":"Background: The HER2 gene, which encodes the growth factor receptor HER2, is amplified and HER2 is overexpressed in 25 to 30 percent of breast cancers, increasing the aggressiveness of the tumor."},{"para_id":"para_02","text":"Methods: We evaluated the efficacy and safety of trastuzumab, a recombinant monoclonal antibody against HER2, in women with metastatic breast cancer that overexpressed HER2. We randomly assigned 234 patients to receive standard chemotherapy alone and 235 patients to receive standard chemotherapy plus trastuzumab. Patients who had not previously received adjuvant (postoperative) therapy with an anthracycline were treated with doxorubicin (or epirubicin in the case of 36 women) and cyclophosphamide alone (138 women) or with trastuzumab (143 women). Patients who had previously received adjuvant anthracycline were treated with paclitaxel alone (96 women) or paclitaxel with trastuzumab (92 women)."},{"para_id":"para_03","text":"Results: The addition of trastuzumab to chemotherapy was associated with a longer time to disease progression (median, 7.4 vs. 4.6 months; P<0.001), a higher rate of objective response (50 percent vs. 32 percent, P<0.001), a longer duration of response (median, 9.1 vs. 6.1 months; P<0.001), a lower rate of death at 1 year (22 percent vs. 33 percent, P=0.008), longer survival (median survival, 25.1 vs. 20.3 months; P=0.01), and a 20 percent reduction in the risk of death. The most important adverse event was cardiac dysfunction of New York Heart Association class III or IV, which occurred in 27 percent of the group given an anthracycline, cyclophosphamide, and trastuzumab; 8 percent of the group given an anthracycline and cyclophosphamide alone; 13 percent of the group given paclitaxel and trastuzumab; and 1 percent of the group given paclitaxel alone. Although the cardiotoxicity was potentially severe and, in some cases, life-threatening, the symptoms generally improved with standard medical management."},{"para_id":"para_04","text":"Conclusions: Trastuzumab increases the clinical benefit of first-line chemotherapy in metastatic breast cancer that overexpresses HER2."}]},{"doc_id":"doc_04","pmid":"21639808","title":"Improved survival with vemurafenib in melanoma with BRAF V600E mutation.","journal":"The New England journal of medicine","year":"2011","source":"Europe PMC","url":"https://europepmc.org/article/MED/21639808","paragraphs":[{"para_id":"para_01","text":"Background: Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."},{"para_id":"para_02","text":"Methods: We conducted a phase 3 randomized clinical trial comparing vemurafenib with dacarbazine in 675 patients with previously untreated, metastatic melanoma with the BRAF V600E mutation. Patients were randomly assigned to receive either vemurafenib (960 mg orally twice daily) or dacarbazine (1000 mg per square meter of body-surface area intravenously every 3 weeks). Coprimary end points were rates of overall and progression-free survival. Secondary end points included the response rate, response duration, and safety. A final analysis was planned after 196 deaths and an interim analysis after 98 deaths."},{"para_id":"para_03","text":"Results: At 6 months, overall survival was 84% (95% confidence interval [CI], 78 to 89) in the vemurafenib group and 64% (95% CI, 56 to 73) in the dacarbazine group. In the interim analysis for overall survival and final analysis for progression-free survival, vemurafenib was associated with a relative reduction of 63% in the risk of death and of 74% in the risk of either death or disease progression, as compared with dacarbazine (P<0.001 for both comparisons). After review of the interim analysis by an independent data and safety monitoring board, crossover from dacarbazine to vemurafenib was recommended. Response rates were 48% for vemurafenib and 5% for dacarbazine. Common adverse events associated with vemurafenib were arthralgia, rash, fatigue, alopecia, keratoacanthoma or squamous-cell carcinoma, photosensitivity, nausea, and diarrhea; 38% of patients required dose modification because of toxic effects."},{"para_id":"para_04","text":"Conclusions: Vemurafenib produced improved rates of overall and progression-free survival in patients with previously untreated melanoma with the BRAF V600E mutation. (Funded by Hoffmann-La Roche; BRIM-3 ClinicalTrials.gov number, NCT01006980.)."}]},{"doc_id":"doc_05","pmid":"19001320","title":"Wild-type BRAF is required for response to panitumumab or cetuximab in metastatic colorectal cancer.","journal":"Journal of clinical oncology : official journal of the American Society of Clinical Oncology","year":"2008","source":"Europe PMC","url":"https://europepmc.org/article/MED/19001320","paragraphs":[{"para_id":"para_01","text":"PURPOSE Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients. KRAS mutations account for approximately 30% to 40% patients who are not responsive. The serine-threonine kinase BRAF is the principal effector of KRAS."},{"para_id":"para_02","text":"We hypothesized that, in KRAS wild-type patients, BRAF mutations could have a predictive/prognostic value. PATIENTS AND METHODS We retrospectively analyzed objective tumor responses, time to progression, overall survival (OS), and the mutational status of KRAS and BRAF in 113 tumors from cetuximab- or panitumumab-treated metastatic CRC patients. The effect of the BRAF V600E mutation on cetuximab or panitumumab response was also assessed using cellular models of CRC."},{"para_id":"para_03","text":"Results KRAS mutations were present in 30% of the patients and were associated with resistance to cetuximab or panitumumab (P = .011). The BRAF V600E mutation was detected in 11 of 79 patients who had wild-type KRAS. None of the BRAF-mutated patients responded to treatment, whereas none of the responders carried BRAF mutations (P = .029)."},{"para_id":"para_04","text":"BRAF-mutated patients had significantly shorter progression-free survival (P = .011) and OS (P < .0001) than wild-type patients. In CRC cells, the introduction of BRAF V600E allele impaired the therapeutic effect of cetuximab or panitumumab. Treatment with the BRAF inhibitor sorafenib restored sensitivity to panitumumab or cetuximab of CRC cells carrying the V600E allele."},{"para_id":"para_05","text":"CONCLUSION BRAF wild-type is required for response to panitumumab or cetuximab and could be used to select patients who are eligible for the treatment. Double-hit therapies aimed at simultaneous inhibition of epidermal growth factor receptor and BRAF warrant exploration in CRC patients carrying the V600E oncogenic mutation."}]},{"doc_id":"doc_06","pmid":"42435644","title":"Intermittent olaparib with neoadjuvant platinum-based chemotherapy in BRCA-mutated un-resectable ovarian cancer: the NUVOLA trial.","journal":"International journal of gynecological cancer : official journal of the International Gynecological Cancer Society","year":"2026","source":"Europe PMC","url":"https://europepmc.org/article/MED/42435644","paragraphs":[{"para_id":"para_01","text":"Objective: Maintenance therapy with poly(adenosine diphosphate-ribose) polymerase inhibitors following first-line platinum-based chemotherapy has improved survival outcomes in patients with BRCA-mutated advanced epithelial ovarian cancer. Although pre-clinical data support a synergistic interaction between poly(adenosine diphosphate-ribose) polymerase inhibitors and platinum agents, the clinical value of their concurrent administration in the neoadjuvant setting remains unclear. This study evaluated the feasibility and efficacy of adding olaparib to neoadjuvant chemotherapy in patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer."},{"para_id":"para_02","text":"Methods: This open-label, single-arm phase II study (NCT04261465) enrolled 36 patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer. Patients received three cycles of neoadjuvant chemotherapy with weekly carboplatin (area under the curve 2) and paclitaxel (60 mg/m 2 on days 1, 8, and 15 of a 28-day cycle), administered concurrently with intermittent oral olaparib 150 mg twice daily (300 mg/d) on days 1 to 3, 8 to 10, 15 to 17, and 22 to 24. The primary end point was complete pathological response at interval debulking surgery with ≥5 complete pathological responses among 35 patients required for the study to be considered positive. Secondary end points included objective response rate, progression-free survival, overall survival, and safety."},{"para_id":"para_03","text":"Results: Among 35 patients who received at least two cycles of neoadjuvant therapy, complete pathological response was achieved in three patients (8.6%). The overall response rate was 89%, assessed at the completion of neoadjuvant treatment prior to interval debulking surgery. At a median follow-up of 42.9 months, median progression-free survival was 39.7 months (95% confidence interval 22.4 to not reached), while median overall survival was not reached (95% confidence interval 47.6 to not reached). Treatment-related adverse events occurred in 86% of patients. Dose reductions were required in 58%, and treatment discontinuation occurred in 11% of patients."},{"para_id":"para_04","text":"Conclusions: Concurrent administration of olaparib with platinum-based neoadjuvant chemotherapy did not increase complete pathological response. These findings suggest that the benefit of poly(adenosine diphosphate-ribose) polymerase inhibitors in BRCA-mutated advanced epithelial ovarian cancer may be driven mainly by post-chemotherapy maintenance rather than concurrent neoadjuvant use."}]},{"doc_id":"doc_07","pmid":"9742977","title":"Effect of intensive blood-glucose control with metformin on complications in overweight patients with type 2 diabetes (UKPDS 34). UK Prospective Diabetes Study (UKPDS) Group.","journal":"Lancet (London, England)","year":"1998","source":"Europe PMC","url":"https://europepmc.org/article/MED/9742977","paragraphs":[{"para_id":"para_01","text":"Background: In patients with type 2 diabetes, intensive blood-glucose control with insulin or sulphonylurea therapy decreases progression of microvascular disease and may also reduce the risk of heart attacks. This study investigated whether intensive glucose control with metformin has any specific advantage or disadvantage."},{"para_id":"para_02","text":"Methods: Of 4075 patients recruited to UKPDS in 15 centres, 1704 overweight (>120% ideal bodyweight) patients with newly diagnosed type 2 diabetes, mean age 53 years, had raised fasting plasma glucose (FPG; 6.1-15.0 mmol/L) without hyperglycaemic symptoms after 3 months' initial diet. 753 were included in a randomised controlled trial, median duration 10.7 years, of conventional policy, primarily with diet alone (n=411) versus intensive blood-glucose control policy with metformin, aiming for FPG below 6 mmol/L (n=342). A secondary analysis compared the 342 patients allocated metformin with 951 overweight patients allocated intensive blood-glucose control with chlorpropamide (n=265), glibenclamide (n=277), or insulin (n=409). The primary outcome measures were aggregates of any diabetes-related clinical endpoint, diabetes-related death, and all-cause mortality. In a supplementary randomised controlled trial, 537 non-overweight and overweight patients, mean age 59 years, who were already on maximum sulphonylurea therapy but had raised FPG (6.1-15.0 mmol/L) were allocated continuing sulphonylurea therapy alone (n=269) or addition of metformin (n=268)."},{"para_id":"para_03","text":"Findings: Median glycated haemoglobin (HbA1c) was 7.4% in the metformin group compared with 8.0% in the conventional group. Patients allocated metformin, compared with the conventional group, had risk reductions of 32% (95% CI 13-47, p=0.002) for any diabetes-related endpoint, 42% for diabetes-related death (9-63, p=0.017), and 36% for all-cause mortality (9-55, p=0.011). Among patients allocated intensive blood-glucose control, metformin showed a greater effect than chlorpropamide, glibenclamide, or insulin for any diabetes-related endpoint (p=0.0034), all-cause mortality (p=0.021), and stroke (p=0.032). Early addition of metformin in sulphonylurea-treated patients was associated with an increased risk of diabetes-related death (96% increased risk [95% CI 2-275], p=0.039) compared with continued sulphonylurea alone. A combined analysis of the main and supplementary studies showed fewer metformin-allocated patients having diabetes-related endpoints (risk reduction 19% [2-33], p=0.033). Epidemiological assessment of the possible association of death from diabetes-related causes with the concurrent therapy of diabetes in 4416 patients did not show an increased risk in diabetes-related death in patients treated with a combination of sulphonylurea and metformin (risk reduction 5% [-33 to 32], p=0.78)."},{"para_id":"para_04","text":"Interpretation: Since intensive glucose control with metformin appears to decrease the risk of diabetes-related endpoints in overweight diabetic patients, and is associated with less weight gain and fewer hypoglycaemic attacks than are insulin and sulphonylureas, it may be the first-line pharmacological therapy of choice in these patients."}]},{"doc_id":"doc_08","pmid":"42340765","title":"Helicobacter pylori Eradication in the Era of Rising Antibiotic Resistance: A Randomized Controlled Comparison of Clarithromycin- and Levofloxacin-Based Triple Therapy with or without Lactoferrin.","journal":"La Clinica terapeutica","year":"2026","source":"Europe PMC","url":"https://europepmc.org/article/MED/42340765","paragraphs":[{"para_id":"para_01","text":"Background: Helicobacter pylori infection affects nearly half of the global population and is a major cause of peptic ulcer disease and gastric cancer. Increasing antibiotic resistance, particularly to clarithromycin, has reduced the efficacy of standard triple therapy, necessitating evaluation of alternative regimens and adjunctive therapies."},{"para_id":"para_02","text":"Objectives: To compare the eradication rates and safety of clarithromycin- and levofloxacin-based triple therapy, with and without adjunctive lactoferrin."},{"para_id":"para_03","text":"Methods: In this randomized, open-label, 2 × 2 factorial trial, 160 adult patients with confirmed H. pylori infection were allocated equally into four groups: clarithromycin-based triple therapy, levofloxacin-based triple therapy, and each regimen combined with lactoferrin. Treatments were administered for 14 days. Eradication was assessed using stool antigen testing four weeks after therapy. Analysis was performed according to the intention-to-treat principle."},{"para_id":"para_04","text":"Results: Eradication rates were 72.5% in both the clarithromycin and levofloxacin groups, compared with 90.0% and 97.5% in the corresponding lactoferrin-supplemented groups, respectively (p = 0.003). Lactoferrin significantly improved eradication rates (72.5% vs. 93.8%, p < 0.001). No significant difference was observed between antibiotic regimens alone (p = 0.673). Adverse events were mild and comparable across groups."},{"para_id":"para_05","text":"Conclusion: Adjunctive lactoferrin significantly enhances H. pylori eradication rates when combined with standard triple therapy, regardless of antibiotic backbone. The evidence proves that lactoferrin should function as an effective adjunct in eradication regimens, particularly in settings of increasing antibiotic resistance."}]},{"doc_id":"doc_09","pmid":"15894097","title":"Effects of chemotherapy and hormonal therapy for early breast cancer on recurrence and 15-year survival: an overview of the randomised trials.","journal":"Lancet (London, England)","year":"2005","source":"Europe PMC","url":"https://europepmc.org/article/MED/15894097","paragraphs":[{"para_id":"para_01","text":"Background: Quinquennial overviews (1985-2000) of the randomised trials in early breast cancer have assessed the 5 year and 10-year effects of various systemic adjuvant therapies on breast cancer recurrence and survival. Here, we report the 10-year and 15-year effects."},{"para_id":"para_02","text":"Methods: Collaborative meta-analyses were undertaken of 194 unconfounded randomised trials of adjuvant chemotherapy or hormonal therapy that began by 1995. Many trials involved CMF (cyclophosphamide, methotrexate, fluorouracil), anthracycline-based combinations such as FAC (fluorouracil, doxorubicin, cyclophosphamide) or FEC (fluorouracil, epirubicin, cyclophosphamide), tamoxifen, or ovarian suppression: none involved taxanes, trastuzumab, raloxifene, or modern aromatase inhibitors."},{"para_id":"para_03","text":"Findings: Allocation to about 6 months of anthracycline-based polychemotherapy (eg, with FAC or FEC) reduces the annual breast cancer death rate by about 38% (SE 5) for women younger than 50 years of age when diagnosed and by about 20% (SE 4) for those of age 50-69 years when diagnosed, largely irrespective of the use of tamoxifen and of oestrogen receptor (ER) status, nodal status, or other tumour characteristics. Such regimens are significantly (2p=0.0001 for recurrence, 2p<0.00001 for breast cancer mortality) more effective than CMF chemotherapy. Few women of age 70 years or older entered these chemotherapy trials. For ER-positive disease only, allocation to about 5 years of adjuvant tamoxifen reduces the annual breast cancer death rate by 31% (SE 3), largely irrespective of the use of chemotherapy and of age (<50, 50-69, > or =70 years), progesterone receptor status, or other tumour characteristics. 5 years is significantly (2p<0.00001 for recurrence, 2p=0.01 for breast cancer mortality) more effective than just 1-2 years of tamoxifen. For ER-positive tumours, the annual breast cancer mortality rates are similar during years 0-4 and 5-14, as are the proportional reductions in them by 5 years of tamoxifen, so the cumulative reduction in mortality is more than twice as big at 15 years as at 5 years after diagnosis. These results combine six meta-analyses: anthracycline-based versus no chemotherapy (8000 women); CMF-based versus no chemotherapy (14,000); anthracycline-based versus CMF-based chemotherapy (14,000); about 5 years of tamoxifen versus none (15,000); about 1-2 years of tamoxifen versus none (33,000); and about 5 years versus 1-2 years of tamoxifen (18,000). Finally, allocation to ovarian ablation or suppression (8000 women) also significantly reduces breast cancer mortality, but appears to do so only in the absence of other systemic treatments. For middle-aged women with ER-positive disease (the commonest type of breast cancer), the breast cancer mortality rate throughout the next 15 years would be approximately halved by 6 months of anthracycline-based chemotherapy (with a combination such as FAC or FEC) followed by 5 years of adjuvant tamoxifen. For, if mortality reductions of 38% (age <50 years) and 20% (age 50-69 years) from such chemotherapy were followed by a further reduction of 31% from tamoxifen in the risks that remain, the final mortality reductions would be 57% and 45%, respectively (and, the trial results could well have been somewhat stronger if there had been full compliance with the allocated treatments). Overall survival would be comparably improved, since these treatments have relatively small effects on mortality from the aggregate of all other causes."},{"para_id":"para_04","text":"Interpretation: Some of the widely practicable adjuvant drug treatments that were being tested in the 1980s, which substantially reduced 5-year recurrence rates (but had somewhat less effect on 5-year mortality rates), also substantially reduce 15-year mortality rates. Further improvements in long-term survival could well be available from newer drugs, or better use of older drugs."}]},{"doc_id":"doc_10","pmid":"41746633","title":"Adjuvant Imatinib or Observation in Patients With Gastrointestinal Stromal Tumors With KIT Exon 9 Mutations.","journal":"JAMA oncology","year":"2026","source":"Europe PMC","url":"https://europepmc.org/article/MED/41746633","paragraphs":[{"para_id":"para_01","text":"Importance: Gastrointestinal stromal tumors (GISTs) harboring KIT exon 9 mutations represent a biologically distinct subgroup with reduced sensitivity to standard-dose imatinib in the advanced setting. The benefit of adjuvant imatinib in this population remains uncertain."},{"para_id":"para_02","text":"Objective: To evaluate the association between adjuvant imatinib and recurrence-free survival (RFS) and overall survival (OS) in patients with resected GISTs with KIT exon 9 mutations."},{"para_id":"para_03","text":"Design, setting, and participants: This international, multicenter cohort study included patients with localized, molecularly confirmed GISTs with KIT exon 9 mutations who underwent curative-intent surgery between January 1990 and July 2022 at 35 referral centers in Europe, the US, and Japan, or were registered in the Life Raft Group database. The analysis took place between January 2025 and November 2025."},{"para_id":"para_04","text":"Exposures: Adjuvant imatinib initiated after curative surgery, modeled as a time-dependent covariate to account for immortal time bias."},{"para_id":"para_05","text":"Main outcomes and measures: The primary end points were RFS (time from surgery to recurrence or death) and OS (time from surgery to death) in the full cohort and in the high-risk subgroup defined by modified National Institutes of Health (mNIH) criteria. Multivariable Cox regression models included established prognostic covariates and cluster-robust standard errors. Overlap weighting (OW) based on propensity scores was used as a causal inference model. Secondary analyses evaluated 400 mg/d vs 800 mg/d dosing in the mNIH high-risk subgroup."},{"para_id":"para_06","text":"Results: A total of 367 patients were included, 187 (51.0%) male and 180 (49%) female, with a mean (SD) age of 56 (13) years. Among these, 91 (24.8%) were observed and 276 (75.2%) received adjuvant imatinib (median [IQR] duration, 27.3 [13.5-36.0] months; 116 [42.0%] treated ≥3 years). Consistent with a cytostatic activity, adjuvant imatinib in the full cohort was associated with a reduced early hazard of recurrence or death (HR, 0.19; 95% CI, 0.10-0.36), with attenuation over time (time-interaction hazard ratio [HR], 1.85 per log-year). Treatment was also associated with improved OS (HR, 0.37; 95% CI, 0.17-0.83). Similar results were obtained when limiting the analysis to patients with mNIH high-risk disease. OW models and sensitivity analyses confirmed similar associations with RFS and OS. Among 257 patients with mNIH high-risk disease receiving imatinib, no significant difference was observed between 400 mg/d and 800 mg/d dosing."},{"para_id":"para_07","text":"Conclusion and relevance: In this large international cohort study of resected GISTs with KIT exon 9 mutations, adjuvant imatinib was independently associated with delayed recurrence and improved survival. These findings support the use of adjuvant imatinib in mNIH high-risk GISTs with KIT exon 9 mutations and underscore the need for prospective studies to define optimal dosing and treatment duration."}]},{"doc_id":"doc_11","pmid":"19717844","title":"Dabigatran versus warfarin in patients with atrial fibrillation.","journal":"The New England journal of medicine","year":"2009","source":"Europe PMC","url":"https://europepmc.org/article/MED/19717844","paragraphs":[{"para_id":"para_01","text":"Background: Warfarin reduces the risk of stroke in patients with atrial fibrillation but increases the risk of hemorrhage and is difficult to use. Dabigatran is a new oral direct thrombin inhibitor."},{"para_id":"para_02","text":"Methods: In this noninferiority trial, we randomly assigned 18,113 patients who had atrial fibrillation and a risk of stroke to receive, in a blinded fashion, fixed doses of dabigatran--110 mg or 150 mg twice daily--or, in an unblinded fashion, adjusted-dose warfarin. The median duration of the follow-up period was 2.0 years. The primary outcome was stroke or systemic embolism."},{"para_id":"para_03","text":"Results: Rates of the primary outcome were 1.69% per year in the warfarin group, as compared with 1.53% per year in the group that received 110 mg of dabigatran (relative risk with dabigatran, 0.91; 95% confidence interval [CI], 0.74 to 1.11; P<0.001 for noninferiority) and 1.11% per year in the group that received 150 mg of dabigatran (relative risk, 0.66; 95% CI, 0.53 to 0.82; P<0.001 for superiority). The rate of major bleeding was 3.36% per year in the warfarin group, as compared with 2.71% per year in the group receiving 110 mg of dabigatran (P=0.003) and 3.11% per year in the group receiving 150 mg of dabigatran (P=0.31). The rate of hemorrhagic stroke was 0.38% per year in the warfarin group, as compared with 0.12% per year with 110 mg of dabigatran (P<0.001) and 0.10% per year with 150 mg of dabigatran (P<0.001). The mortality rate was 4.13% per year in the warfarin group, as compared with 3.75% per year with 110 mg of dabigatran (P=0.13) and 3.64% per year with 150 mg of dabigatran (P=0.051)."},{"para_id":"para_04","text":"Conclusions: In patients with atrial fibrillation, dabigatran given at a dose of 110 mg was associated with rates of stroke and systemic embolism that were similar to those associated with warfarin, as well as lower rates of major hemorrhage. Dabigatran administered at a dose of 150 mg, as compared with warfarin, was associated with lower rates of stroke and systemic embolism but similar rates of major hemorrhage. (ClinicalTrials.gov number, NCT00262600.)"}]},{"doc_id":"doc_12","pmid":"40819322","title":"Carcinogenic form and characteristics of BRCA pathogenic variant breast cancer.","journal":"International journal of clinical oncology","year":"2025","source":"Europe PMC","url":"https://europepmc.org/article/MED/40819322","paragraphs":[{"para_id":"para_01","text":"Hereditary breast and ovarian cancer (HBOC) syndrome is caused by germline mutations in the BRCA1 and BRCA2 genes, which play critical roles in DNA double-strand break repair. Pathogenic variants (PVs) in these genes lead to homologous recombination deficiency (HRD), genomic instability, and increased cancer risk. BRCA1-associated breast cancers are predominantly triple-negative breast cancer (TNBC) with aggressive behavior, and BRCA2-mutated cases are mostly hormone receptor-positive and share similarities with sporadic luminal tumors."},{"para_id":"para_02","text":"Genetic testing for BRCA PVs is crucial for identifying at-risk individuals and enabling risk-reducing interventions and personalized treatment strategies. In this review, we discuss the carcinogenic form and characteristics of BRCA PV-carrier breast cancer, focusing on BRCA-associated hereditary breast cancer and addressing its clinical characteristics and molecular mechanisms. Personalized treatment approaches that integrate patients' BRCA status with their tumor biology are essential for optimizing patient outcomes."}]}]'''
_GOLD_JSON = r'''[{"doc_id":"doc_01","triples":[{"head":"gefitinib","head_type":"DRUG","relation":"治疗","tail":"non-small-cell lung cancer","tail_type":"DISEASE","para_id":"para_02","evidence":"We searched for mutations in the EGFR gene in primary tumors from patients with non-small-cell lung cancer who had a response to gefitinib, those who did not have a response, and those who had not been exposed to gefitinib."},{"head":"gefitinib","head_type":"DRUG","relation":"抑制","tail":"EGFR mutations","tail_type":"GENE_MUTATION","para_id":"para_03","evidence":"In vitro, EGFR mutants demonstrated enhanced tyrosine kinase activity in response to epidermal growth factor and increased sensitivity to inhibition by gefitinib."},{"head":"EGFR","head_type":"GENE","relation":"突变","tail":"non-small-cell lung cancer","tail_type":"DISEASE","para_id":"para_04","evidence":"A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib."}]},{"doc_id":"doc_02","triples":[{"head":"osimertinib","head_type":"DRUG","relation":"治疗","tail":"NSCLC","tail_type":"DISEASE","para_id":"para_01","evidence":"Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations."},{"head":"osimertinib","head_type":"DRUG","relation":"抑制","tail":"EGFR T790M mutation","tail_type":"GENE_MUTATION","para_id":"para_01","evidence":"Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations."},{"head":"EGFR","head_type":"GENE","relation":"突变","tail":"lung adenocarcinoma","tail_type":"DISEASE","para_id":"para_02","evidence":"Clinical information from 86 lung adenocarcinoma patients carrying EGFR T790M mutations who showed disease advancement following osimertinib therapy was examined retrospectively, spanning the period from January 2018 through December 2023."}]},{"doc_id":"doc_03","triples":[{"head":"trastuzumab","head_type":"DRUG","relation":"治疗","tail":"metastatic breast cancer","tail_type":"DISEASE","para_id":"para_04","evidence":"Trastuzumab increases the clinical benefit of first-line chemotherapy in metastatic breast cancer that overexpresses HER2."},{"head":"trastuzumab","head_type":"DRUG","relation":"抑制","tail":"HER2","tail_type":"GENE","para_id":"para_02","evidence":"We evaluated the efficacy and safety of trastuzumab, a recombinant monoclonal antibody against HER2, in women with metastatic breast cancer that overexpressed HER2."}]},{"doc_id":"doc_04","triples":[{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"melanoma","tail_type":"DISEASE","para_id":"para_04","evidence":"Vemurafenib produced improved rates of overall and progression-free survival in patients with previously untreated melanoma with the BRAF V600E mutation."},{"head":"vemurafenib","head_type":"DRUG","relation":"抑制","tail":"BRAF V600E mutation","tail_type":"GENE_MUTATION","para_id":"para_01","evidence":"Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."},{"head":"BRAF","head_type":"GENE","relation":"突变","tail":"melanoma","tail_type":"DISEASE","para_id":"para_04","evidence":"Vemurafenib produced improved rates of overall and progression-free survival in patients with previously untreated melanoma with the BRAF V600E mutation."}]},{"doc_id":"doc_05","triples":[{"head":"cetuximab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients."},{"head":"panitumumab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients."},{"head":"KRAS","head_type":"GENE","relation":"突变","tail":"metastatic colorectal cancer","tail_type":"DISEASE","para_id":"para_03","evidence":"KRAS mutations were present in 30% of the patients and were associated with resistance to cetuximab or panitumumab (P = .011)."}]},{"doc_id":"doc_06","triples":[{"head":"olaparib","head_type":"DRUG","relation":"治疗","tail":"BRCA-mutated advanced epithelial ovarian cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"This study evaluated the feasibility and efficacy of adding olaparib to neoadjuvant chemotherapy in patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer."},{"head":"BRCA","head_type":"GENE","relation":"突变","tail":"ovarian cancer","tail_type":"DISEASE","para_id":"para_02","evidence":"This open-label, single-arm phase II study (NCT04261465) enrolled 36 patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer."}]},{"doc_id":"doc_07","triples":[{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"type 2 diabetes","tail_type":"DISEASE","para_id":"para_04","evidence":"Since intensive glucose control with metformin appears to decrease the risk of diabetes-related endpoints in overweight diabetic patients, and is associated with less weight gain and fewer hypoglycaemic attacks than are insulin and sulphonylureas, it may be the first-line pharmacological therapy of choice in these patients."}]},{"doc_id":"doc_08","triples":[{"head":"clarithromycin","head_type":"DRUG","relation":"治疗","tail":"Helicobacter pylori infection","tail_type":"DISEASE","para_id":"para_03","evidence":"In this randomized, open-label, 2 × 2 factorial trial, 160 adult patients with confirmed H. pylori infection were allocated equally into four groups: clarithromycin-based triple therapy, levofloxacin-based triple therapy, and each regimen combined with lactoferrin."},{"head":"levofloxacin","head_type":"DRUG","relation":"治疗","tail":"Helicobacter pylori infection","tail_type":"DISEASE","para_id":"para_03","evidence":"In this randomized, open-label, 2 × 2 factorial trial, 160 adult patients with confirmed H. pylori infection were allocated equally into four groups: clarithromycin-based triple therapy, levofloxacin-based triple therapy, and each regimen combined with lactoferrin."},{"head":"Helicobacter pylori infection","head_type":"DISEASE","relation":"诱发","tail":"peptic ulcer disease","tail_type":"DISEASE","para_id":"para_01","evidence":"Helicobacter pylori infection affects nearly half of the global population and is a major cause of peptic ulcer disease and gastric cancer."},{"head":"Helicobacter pylori infection","head_type":"DISEASE","relation":"诱发","tail":"gastric cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"Helicobacter pylori infection affects nearly half of the global population and is a major cause of peptic ulcer disease and gastric cancer."}]},{"doc_id":"doc_09","triples":[{"head":"tamoxifen","head_type":"DRUG","relation":"治疗","tail":"ER-positive breast cancer","tail_type":"DISEASE","para_id":"para_03","evidence":"For ER-positive disease only, allocation to about 5 years of adjuvant tamoxifen reduces the annual breast cancer death rate by 31% (SE 3), largely irrespective of the use of chemotherapy and of age (<50, 50-69, > or =70 years), progesterone receptor status, or other tumour characteristics. 5 years is significantly (2p<0.00001 for recurrence, 2p=0.01 for breast cancer mortality) more effective than just 1-2 years of tamoxifen."},{"head":"anthracycline-based polychemotherapy","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","para_id":"para_03","evidence":"Allocation to about 6 months of anthracycline-based polychemotherapy (eg, with FAC or FEC) reduces the annual breast cancer death rate by about 38% (SE 5) for women younger than 50 years of age when diagnosed and by about 20% (SE 4) for those of age 50-69 years when diagnosed, largely irrespective of the use of tamoxifen and of oestrogen receptor (ER) status, nodal status, or other tumour characteristics."}]},{"doc_id":"doc_10","triples":[{"head":"imatinib","head_type":"DRUG","relation":"治疗","tail":"gastrointestinal stromal tumor","tail_type":"DISEASE","para_id":"para_07","evidence":"These findings support the use of adjuvant imatinib in mNIH high-risk GISTs with KIT exon 9 mutations and underscore the need for prospective studies to define optimal dosing and treatment duration."},{"head":"KIT","head_type":"GENE","relation":"突变","tail":"gastrointestinal stromal tumor","tail_type":"DISEASE","para_id":"para_01","evidence":"Gastrointestinal stromal tumors (GISTs) harboring KIT exon 9 mutations represent a biologically distinct subgroup with reduced sensitivity to standard-dose imatinib in the advanced setting."}]},{"doc_id":"doc_11","triples":[{"head":"warfarin","head_type":"DRUG","relation":"治疗","tail":"atrial fibrillation","tail_type":"DISEASE","para_id":"para_01","evidence":"Warfarin reduces the risk of stroke in patients with atrial fibrillation but increases the risk of hemorrhage and is difficult to use."},{"head":"dabigatran","head_type":"DRUG","relation":"治疗","tail":"atrial fibrillation","tail_type":"DISEASE","para_id":"para_04","evidence":"In patients with atrial fibrillation, dabigatran given at a dose of 110 mg was associated with rates of stroke and systemic embolism that were similar to those associated with warfarin, as well as lower rates of major hemorrhage."}]},{"doc_id":"doc_12","triples":[{"head":"BRCA1 and BRCA2 germline mutations","head_type":"GENE_MUTATION","relation":"诱发","tail":"hereditary breast and ovarian cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"Hereditary breast and ovarian cancer (HBOC) syndrome is caused by germline mutations in the BRCA1 and BRCA2 genes, which play critical roles in DNA double-strand break repair."},{"head":"BRCA1","head_type":"GENE","relation":"突变","tail":"breast cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"BRCA1-associated breast cancers are predominantly triple-negative breast cancer (TNBC) with aggressive behavior, and BRCA2-mutated cases are mostly hormone receptor-positive and share similarities with sporadic luminal tumors."},{"head":"BRCA2","head_type":"GENE","relation":"突变","tail":"breast cancer","tail_type":"DISEASE","para_id":"para_01","evidence":"BRCA1-associated breast cancers are predominantly triple-negative breast cancer (TNBC) with aggressive behavior, and BRCA2-mutated cases are mostly hormone receptor-positive and share similarities with sporadic luminal tumors."}]}]'''
_RUNS_JSON = r'''{"A":[{"doc_id":"doc_01","parse_ok":true,"parse_error":"","triples":[{"head":"epidermal growth factor receptor","head_type":"GENE","relation":"诱发","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_04","evidence":""},{"head":"epidermal growth factor receptor","head_type":"GENE","relation":"突变","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_03","evidence":""},{"head":"gefitinib","head_type":"DRUG","relation":"治疗","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_04","evidence":""}]},{"doc_id":"doc_02","parse_ok":true,"parse_error":"","triples":[{"head":"osimertinib","head_type":"DRUG","relation":"治疗","tail":"NSCLC patients harboring EGFR T790M mutations","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_01","evidence":""},{"head":"osimertinib","head_type":"DRUG","relation":"治疗","tail":"lung adenocarcinoma patients carrying EGFR T790M mutations","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_02","evidence":""},{"head":"MET amplification","head_type":"GENE_MUTATION","relation":"诱发","tail":"transformation to small cell lung cancer","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_03","evidence":""}]},{"doc_id":"doc_03","parse_ok":true,"parse_error":"","triples":[{"head":"trastuzumab","head_type":"DRUG","relation":"治疗","tail":"metastatic breast cancer that overexpresses HER2","tail_type":"DISEASE","doc_id":"doc_03","para_id":"para_04","evidence":""}]},{"doc_id":"doc_04","parse_ok":true,"parse_error":"","triples":[{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"melanoma with BRAF V600E mutation","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_01","evidence":""},{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"metastatic melanoma with the BRAF V600E mutation","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_02","evidence":""},{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"metastatic melanoma with the BRAF V600E mutation","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_03","evidence":""}]},{"doc_id":"doc_05","parse_ok":true,"parse_error":"","triples":[{"head":"panitumumab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","doc_id":"doc_05","para_id":"para_01","evidence":""},{"head":"panitumumab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","doc_id":"doc_05","para_id":"para_02","evidence":""},{"head":"sorafenib","head_type":"DRUG","relation":"抑制","tail":"BRAF V600E mutation","tail_type":"GENE_MUTATION","doc_id":"doc_05","para_id":"para_04","evidence":""}]},{"doc_id":"doc_06","parse_ok":true,"parse_error":"","triples":[{"head":"olaparib","head_type":"DRUG","relation":"治疗","tail":"BRCA-mutated advanced epithelial ovarian cancer","tail_type":"DISEASE","doc_id":"doc_06","para_id":"para_01","evidence":""},{"head":"olaparib","head_type":"DRUG","relation":"抑制","tail":"BRCA mutations","tail_type":"GENE_MUTATION","doc_id":"doc_06","para_id":"para_01","evidence":""}]},{"doc_id":"doc_07","parse_ok":true,"parse_error":"","triples":[{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"type 2 diabetes","tail_type":"DISEASE","doc_id":"doc_07","para_id":"para_01","evidence":""},{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"any diabetes-related endpoint","tail_type":"DISEASE","doc_id":"doc_07","para_id":"para_03","evidence":""},{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"all-cause mortality","tail_type":"DISEASE","doc_id":"doc_07","para_id":"para_03","evidence":""}]},{"doc_id":"doc_08","parse_ok":false,"parse_error":"json decode error: Expecting ':' delimiter: line 1 column 543 (char 542)","triples":[]},{"doc_id":"doc_09","parse_ok":true,"parse_error":"","triples":[{"head":"anthracycline-based polychemotherapy","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":""},{"head":"adjuvant tamoxifen","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":""},{"head":"ovarian ablation or suppression","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":""}]},{"doc_id":"doc_10","parse_ok":true,"parse_error":"","triples":[{"head":"Adjuvant imatinib","head_type":"DRUG","relation":"治疗","tail":"recurrence or death","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_06","evidence":""},{"head":"Adjuvant imatinib","head_type":"DRUG","relation":"治疗","tail":"overall survival","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_06","evidence":""},{"head":"KIT exon 9 mutations","head_type":"GENE_MUTATION","relation":"诱发","tail":"GISTs","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_01","evidence":""}]},{"doc_id":"doc_11","parse_ok":true,"parse_error":"","triples":[{"head":"dabigatran","head_type":"DRUG","relation":"治疗","tail":"atrial fibrillation","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_02","evidence":""},{"head":"dabigatran","head_type":"DRUG","relation":"治疗","tail":"stroke or systemic embolism","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_03","evidence":""},{"head":"warfarin","head_type":"DRUG","relation":"诱发","tail":"stroke","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_03","evidence":""}]},{"doc_id":"doc_12","parse_ok":true,"parse_error":"","triples":[{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"HBOC syndrome","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":""},{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"HRD","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":""},{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"genomic instability","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":""},{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"increased cancer risk","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":""}]}],"B":[{"doc_id":"doc_01","parse_ok":true,"parse_error":"","triples":[{"head":"epidermal growth factor receptor","head_type":"GENE","relation":"诱发","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_04","evidence":"A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib."},{"head":"epidermal growth factor receptor","head_type":"GENE","relation":"突变","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_03","evidence":"Somatic mutations were identified in the tyrosine kinase domain of the EGFR gene in eight of nine patients with gefitinib-responsive lung cancer, as compared with none of the seven patients with no response (P<0.001)."},{"head":"tyrosine kinase inhibitor gefitinib","head_type":"DRUG","relation":"治疗","tail":"non-small-cell lung cancer","tail_type":"DISEASE","doc_id":"doc_01","para_id":"para_04","evidence":"A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib."}]},{"doc_id":"doc_02","parse_ok":true,"parse_error":"","triples":[{"head":"osimertinib","head_type":"DRUG","relation":"治疗","tail":"NSCLC patients harboring EGFR T790M mutations","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_01","evidence":"Third-generation epidermal growth factor receptor tyrosine kinase inhibitor osimertinib serves as the gold standard therapy for treating NSCLC patients harboring EGFR T790M mutations."},{"head":"osimertinib","head_type":"DRUG","relation":"诱发","tail":"acquired resistance mechanisms","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_01","evidence":"Understanding the molecular basis of osimertinib resistance holds paramount importance for determining optimal follow-up treatment approaches."},{"head":"MET amplification","head_type":"GENE_MUTATION","relation":"诱发","tail":"histological transformation","tail_type":"DISEASE","doc_id":"doc_02","para_id":"para_03","evidence":"The poorest clinical outcomes were observed among patients undergoing histological transformation (median overall survival from confirmed progression: 8.3 months)."}]},{"doc_id":"doc_03","parse_ok":true,"parse_error":"","triples":[{"head":"trastuzumab","head_type":"DRUG","relation":"治疗","tail":"metastatic breast cancer that overexpresses HER2","tail_type":"DISEASE","doc_id":"doc_03","para_id":"para_02","evidence":"We evaluated the efficacy and safety of trastuzumab, a recombinant monoclonal antibody against HER2, in women with metastatic breast cancer that overexpressed HER2."},{"head":"trastuzumab","head_type":"DRUG","relation":"治疗","tail":"metastatic breast cancer","tail_type":"DISEASE","doc_id":"doc_03","para_id":"para_04","evidence":"Trastuzumab increases the clinical benefit of first-line chemotherapy in metastatic breast cancer that overexpresses HER2."}]},{"doc_id":"doc_04","parse_ok":true,"parse_error":"","triples":[{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"melanoma","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_01","evidence":"Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."},{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"metastatic melanoma","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_01","evidence":"Phase 1 and 2 clinical trials of the BRAF kinase inhibitor vemurafenib (PLX4032) have shown response rates of more than 50% in patients with metastatic melanoma with the BRAF V600E mutation."},{"head":"vemurafenib","head_type":"DRUG","relation":"治疗","tail":"metastatic melanoma with the BRAF V600E mutation","tail_type":"DISEASE","doc_id":"doc_04","para_id":"para_02","evidence":"We conducted a phase 3 randomized clinical trial comparing vemurafenib with dacarbazine in 675 patients with previously untreated, metastatic melanoma with the BRAF V600E mutation."}]},{"doc_id":"doc_05","parse_ok":true,"parse_error":"","triples":[{"head":"panitumumab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","doc_id":"doc_05","para_id":"para_01","evidence":"Cetuximab or panitumumab are effective in 10% to 20% unselected metastatic colorectal cancer (CRC) patients."},{"head":"panitumumab","head_type":"DRUG","relation":"治疗","tail":"metastatic colorectal cancer","tail_type":"DISEASE","doc_id":"doc_05","para_id":"para_02","evidence":"We retrospectively analyzed objective tumor responses, time to progression, overall survival (OS), and the mutational status of KRAS and BRAF in 113 tumors from cetuximumab- or panitumumab-treated metastatic CRC patients."},{"head":"BRAF V600E mutation","head_type":"GENE_MUTATION","relation":"诱发","tail":"metastatic colorectal cancer","tail_type":"DISEASE","doc_id":"doc_05","para_id":"para_03","evidence":"BRAF-mutated patients had significantly shorter progression-free survival (P = .011) and OS (P < .0001) than wild-type patients."}]},{"doc_id":"doc_06","parse_ok":true,"parse_error":"","triples":[{"head":"olaparib","head_type":"DRUG","relation":"治疗","tail":"BRCA-mutated advanced epithelial ovarian cancer","tail_type":"DISEASE","doc_id":"doc_06","para_id":"para_01","evidence":"Maintenance therapy with poly(adenosine diphosphate-ribose) polymerase inhibitors following first-line platinum-based chemotherapy has improved survival outcomes in patients with BRCA-mutated advanced epithelial ovarian cancer."},{"head":"olaparib","head_type":"DRUG","relation":"治疗","tail":"BRCA-mutated advanced epithelial ovarian cancer","tail_type":"DISEASE","doc_id":"doc_06","para_id":"para_02","evidence":"This study evaluated the feasibility and efficacy of adding olaparib to neoadjuvant chemotherapy in patients with newly diagnosed BRCA-mutated advanced epithelial ovarian cancer."}]},{"doc_id":"doc_07","parse_ok":true,"parse_error":"","triples":[{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"type 2 diabetes","tail_type":"DISEASE","doc_id":"doc_07","para_id":"para_02","evidence":"Of 4075 patients recruited to UKPDS in 15 centres, 1704 overweight (>120% ideal bodyweight) patients with newly diagnosed type 2 diabetes, mean age 53 years, had raised fasting plasma glucose (FPG; 6.1-15.0 mmol/L) without hyperglycaemic symptoms after 3 months' initial diet."},{"head":"metformin","head_type":"DRUG","relation":"治疗","tail":"any diabetes-related clinical endpoint","tail_type":"DISEASE","doc_id":"doc_07","para_id":"para_03","evidence":"Patients allocated metformin, compared with the conventional group, had risk reductions of 32% (95% CI 13-47, p=0.002) for any diabetes-related endpoint, 42% for diabetes-related death (9-63, p=0.017), and 36% for all-cause mortality (9-55, p=0.011)."}]},{"doc_id":"doc_08","parse_ok":true,"parse_error":"","triples":[{"head":"Lactoferrin","head_type":"DRUG","relation":"治疗","tail":"H. pylori infection","tail_type":"DISEASE","doc_id":"doc_08","para_id":"para_04","evidence":"Adjunctive lactoferrin significantly enhances H. pylori eradication rates when combined with standard triple therapy, regardless of antibiotic backbone."},{"head":"Lactoferrin","head_type":"DRUG","relation":"治疗","tail":"H. pylori infection","tail_type":"DISEASE","doc_id":"doc_08","para_id":"para_05","evidence":"The evidence proves that lactoferrin should function as an effective adjunct in eradication regimens, particularly in settings of increasing antibiotic resistance."}]},{"doc_id":"doc_09","parse_ok":true,"parse_error":"","triples":[{"head":"anthracycline-based polychemotherapy","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":"Allocation to about 6 months of anthracycline-based polychemotherapy (eg, with FAC or FEC) reduces the annual breast cancer death rate by about 38% (SE 5) for women younger than 50 years of age when diagnosed and by about 20% (SE 4) for those of age 50-69 years when diagnosed, largely irrespective of the use of tamoxifen and of oestrogen receptor (ER) status, nodal status, or other tumour characteristics."},{"head":"adjuvant tamoxifen","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":"For ER-positive disease only, allocation to about 5 years of adjuvant tamoxifen reduces the annual breast cancer death rate by 31% (SE 3), largely irrespective of the use of chemotherapy and of age (<50, 50-69, > or =70 years), progesterone receptor status, or other tumour characteristics."},{"head":"adjuvant tamoxifen","head_type":"DRUG","relation":"治疗","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_09","para_id":"para_03","evidence":"For ER-positive tumours, the annual breast cancer mortality rates are similar during years 0-4 and 5-14, as are the proportional reductions in them by 5 years of tamoxifen, so the cumulative reduction in mortality is more than twice as big at 15 years as at 5 years after diagnosis."}]},{"doc_id":"doc_10","parse_ok":true,"parse_error":"","triples":[{"head":"Adjuvant imatinib","head_type":"DRUG","relation":"治疗","tail":"recurrence or death","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_06","evidence":"Consistent with a cytostatic activity, adjuvant imatinib in the full cohort was associated with a reduced early hazard of recurrence or death (HR, 0.19; 95% CI, 0.10-0.36), with attenuation over time (time-interaction hazard ratio [HR], 1.85 per log-year)."},{"head":"Adjuvant imatinib","head_type":"DRUG","relation":"治疗","tail":"overall survival","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_06","evidence":"Treatment was also associated with improved OS (HR, 0.37; 95% CI, 0.17-0.83)."},{"head":"Adjuvant imatinib","head_type":"DRUG","relation":"治疗","tail":"mNIH high-risk disease","tail_type":"DISEASE","doc_id":"doc_10","para_id":"para_06","evidence":"Similar results were obtained when limiting the analysis to patients with mNIH high-risk disease."}]},{"doc_id":"doc_11","parse_ok":true,"parse_error":"","triples":[{"head":"Dabigatran","head_type":"DRUG","relation":"治疗","tail":"atrial fibrillation","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_02","evidence":"In this noninferiority trial, we randomly assigned 18,113 patients who had atrial fibrillation and a risk of stroke to receive, in a blinded fashion, fixed doses of dabigatran--110 mg or 150 mg twice daily--or, in an unblinded fashion, adjusted-dose warfarin."},{"head":"Dabigatran","head_type":"DRUG","relation":"治疗","tail":"stroke or systemic embolism","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_03","evidence":"Rates of the primary outcome were 1.69% per year in the warfarin group, as compared with 1.53% per year in the group that received 110 mg of dabigatran (relative risk with dabigatran, 0.91; 95% confidence interval [CI], 0.74 to 1.11; P<0.001 for noninferiority) and 1.11% per year in the group that received 150 mg of dabigatran (relative risk, 0.66; 95% CI, 0.53 to 0.82; P<0.001 for superiority)."},{"head":"Dabigatran","head_type":"DRUG","relation":"治疗","tail":"major hemorrhage","tail_type":"DISEASE","doc_id":"doc_11","para_id":"para_03","evidence":"The rate of major bleeding was 3.36% per year in the warfarin group, as compared with 2.71% per year in the group receiving 110 mg of dabigatran (P=0.003) and 3.11% per year in the group receiving 150 mg of dabigatran (P=0.31)."}]},{"doc_id":"doc_12","parse_ok":true,"parse_error":"","triples":[{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":"Pathogenic variants (PVs) in these genes lead to homologous recombination deficiency (HRD), genomic instability, and increased cancer risk."},{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":"Pathogenic variants (PVs) in these genes lead to homologous recombination deficiency (HRD), genomic instability, and increased cancer risk."},{"head":"BRCA PVs","head_type":"GENE_MUTATION","relation":"诱发","tail":"breast cancer","tail_type":"DISEASE","doc_id":"doc_12","para_id":"para_01","evidence":"Pathogenic variants (PVs) in these genes lead to homologous recombination deficiency (HRD), genomic instability, and increased cancer risk."}]}]}'''
_TASK_COMPARISON_JSON = r'''[{"维度":"任务定义","句子级情感分类（实验 2）":"判断一条评论的情感极性（0 负 / 1 正）","医学文档实体关系抽取（实验 3）":"从医学摘要中抽取（头实体，关系，尾实体）三元组，并保留原文证据"},{"维度":"输入单元","句子级情感分类（实验 2）":"一条评论的 token 序列（定长 100）","医学文档实体关系抽取（实验 3）":"一篇摘要的段落序列（doc_id + para_id）"},{"维度":"输出空间","句子级情感分类（实验 2）":"2 类概率（softmax）","医学文档实体关系抽取（实验 3）":"受控实体类型 × 4 种关系 × 原文证据"},{"维度":"标签结构","句子级情感分类（实验 2）":"句子级单标签","医学文档实体关系抽取（实验 3）":"实体对级三元组；一篇摘要可产出多条"},{"维度":"监督信号","句子级情感分类（实验 2）":"极性标签（好评/差评）","医学文档实体关系抽取（实验 3）":"Schema 约束 + 黄金三元组 + 证据原句"},{"维度":"典型模型","句子级情感分类（实验 2）":"TextCNN（实验 2）","医学文档实体关系抽取（实验 3）":"传统判别分类（Route A）或大模型生成抽取（Route B，本实验采用）"},{"维度":"输出格式","句子级情感分类（实验 2）":"0/1 标签与概率","医学文档实体关系抽取（实验 3）":"JSON/CSV：head、relation、tail、doc_id、para_id、evidence、verification"},{"维度":"约束检查","句子级情感分类（实验 2）":"无（输出空间固定为 2 类）","医学文档实体关系抽取（实验 3）":"实体/关系枚举 + 类型约束 + 证据逐字可核验 + 否定/推测不输出"},{"维度":"评价指标","句子级情感分类（实验 2）":"Accuracy、Macro-F1、混淆矩阵","医学文档实体关系抽取（实验 3）":"实体 P/R/F1、关系（三元组）P/R/F1、非法关系比例、无证据记录数"},{"维度":"主要错误类型","句子级情感分类（实验 2）":"转折、反讽、OOV、截断导致极性反转","医学文档实体关系抽取（实验 3）":"Schema 漂移、过度推断、否定误判、对应错位、漏抽"},{"维度":"标注成本","句子级情感分类（实验 2）":"低：整句一个标签","医学文档实体关系抽取（实验 3）":"高：需标出实体、关系类型与逐字证据句"},{"维度":"与下游衔接","句子级情感分类（实验 2）":"实验 3 的输入底座","医学文档实体关系抽取（实验 3）":"人工核验且带原文位置的三元组进入实验 4 检索库；无证据记录不得入仓"}]'''
_ROUTE_COMPARISON_JSON = r'''[{"维度":"输入","Route A 传统小模型·判别分类":"句子 + 已标实体对","Route B 大模型·Few-shot 生成抽取":"文献摘要 + 示例（Few-shot）"},{"维度":"输出","Route A 传统小模型·判别分类":"关系类别（多分类）","Route B 大模型·Few-shot 生成抽取":"JSON 三元组（端到端）"},{"维度":"优势","Route A 传统小模型·判别分类":"推理快、成本低、关系类别严格受控","Route B 大模型·Few-shot 生成抽取":"冷启动强，能理解复杂长句，支持端到端抽取"},{"维度":"痛点","Route A 传统小模型·判别分类":"依赖人工标注实体；复杂长句与跨句依赖易漏判","Route B 大模型·Few-shot 生成抽取":"可能自造关系名（Schema 漂移）或凭空补全事实"},{"维度":"适用场景","Route A 传统小模型·判别分类":"Schema 固定、并发量大、标准化流水线","Route B 大模型·Few-shot 生成抽取":"小样本探索、复杂长文献与快速搭建"},{"维度":"本实验选择","Route A 传统小模型·判别分类":"作为对照思路与 Schema 定义来源","Route B 大模型·Few-shot 生成抽取":"主路线：同一模型、同一批摘要，比较 Prompt A/B 的证据约束效果"}]'''
_SHORT_PRACTICE_JSON = r'''[{"编号":"1","句子":"吉非替尼是一种酪氨酸激酶抑制剂，可抑制 EGFR 基因突变。","已标实体对":"（吉非替尼, EGFR 基因突变）","类型":"DRUG – GENE_MUTATION","判断关系":"抑制","判断依据":"原句有明确的“抑制”及“酪氨酸激酶抑制剂”，符合 抑制：DRUG→GENE_MUTATION。","是否输出":"输出"},{"编号":"2","句子":"他莫昔芬用于 ER 阳性乳腺癌的辅助治疗。","已标实体对":"（他莫昔芬, ER 阳性乳腺癌）","类型":"DRUG – DISEASE","判断关系":"治疗","判断依据":"“用于……的辅助治疗”明确药物用于治疗该疾病，符合 治疗：DRUG→DISEASE。","是否输出":"输出"},{"编号":"3","句子":"BRCA1 胚系突变会显著增加卵巢癌的发病风险。","已标实体对":"（BRCA1 胚系突变, 卵巢癌）","类型":"GENE_MUTATION – DISEASE","判断关系":"诱发","判断依据":"“增加……发病风险”表示突变导致/增加疾病风险，符合 诱发：GENE_MUTATION→DISEASE。","是否输出":"输出"},{"编号":"4","句子":"在非小细胞肺癌患者中常见 EGFR 基因突变。","已标实体对":"（EGFR, 非小细胞肺癌）","类型":"GENE – DISEASE","判断关系":"突变","判断依据":"“在……患者中常见……基因突变”表示该基因在该疾病中发生突变，符合 突变：GENE→DISEASE。","是否输出":"输出"},{"编号":"5","句子":"研究显示，索拉非尼未能改善 KRAS 突变型结直肠癌患者的生存。","已标实体对":"（索拉非尼, 结直肠癌）","类型":"DRUG – DISEASE","判断关系":"无关系（否定句）","判断依据":"“未能改善”是否定表述，原文没有支持“治疗”的阳性陈述；按规则不得输出该三元组。","是否输出":"不输出"}]'''
_ERROR_CASES_JSON = r'''[{"编号":"1","错误类型":"过度推断 + Schema 类型违规","涉及提示词":"A、B 均出现","doc_id":"doc_01","模型输出":"（epidermal growth factor receptor, 诱发, non-small-cell lung cancer）；head_type=GENE","原文证据/上下文":"A subgroup of patients with non-small-cell lung cancer have specific mutations in the EGFR gene, which correlate with clinical responsiveness to the tyrosine kinase inhibitor gefitinib. (para_04)","问题分析":"原句只说 EGFR 突变与患者对 gefitinib 的应答相关，并未说突变导致/诱发肺癌。模型把“相关”写成“诱发”，并从“EGF 受体”过度推断为致癌因素。且 GENE→诱发 违反类型约束（诱发只允许 GENE_MUTATION 或 DISEASE 作 head）。同一篇里已正确输出（EGFR, 突变, NSCLC）。","正确做法":"只保留（EGFR, 突变, non-small-cell lung cancer）；(GENE, 诱发, DISEASE) 不得输出。"},{"编号":"2","错误类型":"否定/比较结构误读（方向反转）","涉及提示词":"B（A 在 doc_11 也有类似错误）","doc_id":"doc_11","模型输出":"B：（Dabigatran, 治疗, major hemorrhage）；A：（warfarin, 诱发, stroke）","原文证据/上下文":"The rate of major bleeding was 3.36% per year in the warfarin group, as compared with 2.71% per year in the group receiving 110 mg of dabigatran (P=0.003)…；A 对应句：Warfarin reduces the risk of stroke in patients with atrial fibrillation but increases the risk of hemorrhage…","问题分析":"原文是“dabigatran 组大出血发生率低于 warfarin”，模型写成“dabigatran 治疗大出血”，方向完全相反；A 把“warfarin 降低 stroke 风险”写成“warfarin 诱发 stroke”，同样把降低风险误读为导致疾病。B 的证据句逐字可核验，但 evidence 与关系语义相反，说明证据约束不能替代语义核对。","正确做法":"否定/比较句不得输出阳性关系；doc_11 的黄金标签为（warfarin, 治疗, atrial fibrillation）、（dabigatran, 治疗, atrial fibrillation）。"},{"编号":"3","错误类型":"实体边界/类型误用（把结局指标当疾病）","涉及提示词":"A、B 均出现","doc_id":"doc_10","模型输出":"（Adjuvant imatinib, 治疗, recurrence or death）、（Adjuvant imatinib, 治疗, overall survival）、（Adjuvant imatinib, 治疗, mNIH high-risk disease）","原文证据/上下文":"adjuvant imatinib in the full cohort was associated with a reduced early hazard of recurrence or death… Treatment was also associated with improved OS… Similar results were obtained when limiting the analysis to patients with mNIH high-risk disease.","问题分析":"recurrence or death 和 overall survival 是结局指标，不是 DISEASE 实体；mNIH high-risk disease 是患者分层描述。模型把疗效指标和分层词都填成 tail，导致三条预测全部错误，同时漏掉真正的疾病实体 GIST 与（imatinib, 治疗, GIST）。","正确做法":"tail 必须是实体类型为 DISEASE 的疾病名（gastrointestinal stromal tumor / GIST），结局指标不得进入 Schema。"},{"编号":"4","错误类型":"漏抽 + 主次颠倒 + 段落定位错位","涉及提示词":"B（A 在该篇 JSON 解析失败）","doc_id":"doc_08","模型输出":"B：（Lactoferrin, 治疗, H. pylori infection），共 2 条重复；A：parse_ok=False，0 条","原文证据/上下文":"Methods 段：160 adult patients with confirmed H. pylori infection were allocated equally into four groups: clarithromycin-based triple therapy, levofloxacin-based triple therapy…；Background：H. pylori infection … is a major cause of peptic ulcer disease and gastric cancer.","问题分析":"黄金 4 条（clarithromycin 与 levofloxacin 治疗 H. pylori 感染、H. pylori 感染诱发消化性溃疡与胃癌）全部漏抽；模型只抓住 Results/Conclusion 里的辅助用药 lactoferrin，并把它抬成“治疗”药物。同时 evidence 句在 para_05，模型标成 para_04（原文存在但段落错位）。","正确做法":"应抽取（clarithromycin, 治疗, Helicobacter pylori infection）、（levofloxacin, 治疗, H. pylori infection）、（H. pylori infection, 诱发, peptic ulcer disease）、（H. pylori infection, 诱发, gastric cancer）；lactoferrin 只是辅助增效，不足以单独构成“治疗”关系。"},{"编号":"5","错误类型":"共现当因果 + 证据表面匹配","涉及提示词":"B（A 也输出相似错误）","doc_id":"doc_02","模型输出":"（MET amplification, 诱发, histological transformation）；（osimertinib, 诱发, acquired resistance mechanisms）","原文证据/上下文":"The poorest clinical outcomes were observed among patients undergoing histological transformation (median overall survival from confirmed progression: 8.3 months). / Understanding the molecular basis of osimertinib resistance holds paramount importance…","问题分析":"原文只是把 MET 扩增与组织学转化并列为两种耐药机制，并未说 MET 扩增导致组织学转化；第二条把“理解耐药机制的重要性”当作 osimertinib 诱发耐药的证据，且 DRUG→诱发 违反类型约束。B 引用的证据句逐字存在，但句子本身并不支持该三元组，属于“evidence 有字面、语义不成立”。","正确做法":"不输出这两条；保留黄金标注（osimertinib, 治疗, NSCLC）与（EGFR, 突变, lung adenocarcinoma）。"}]'''
_SCHEMA_JSON = r'''[{"类别":"实体类型","名称":"DRUG","类型约束":"—","说明":"药物、药物组合或治疗方案"},{"类别":"实体类型","名称":"DISEASE","类型约束":"—","说明":"疾病、综合征、感染或病理状态"},{"类别":"实体类型","名称":"GENE","类型约束":"—","说明":"基因或蛋白靶点"},{"类别":"实体类型","名称":"GENE_MUTATION","类型约束":"—","说明":"带位点/突变描述的基因突变"},{"类别":"关系","名称":"治疗","类型约束":"DRUG → DISEASE","说明":"用于治疗/改善该疾病"},{"类别":"关系","名称":"抑制","类型约束":"DRUG → GENE / GENE_MUTATION","说明":"靶向或抑制该基因/突变"},{"类别":"关系","名称":"诱发","类型约束":"GENE_MUTATION / DISEASE → DISEASE","说明":"引起、导致或增加疾病风险"},{"类别":"关系","名称":"突变","类型约束":"GENE → DISEASE","说明":"该基因在该疾病中发生突变"}]'''

DOCS = json.loads(_DOCS_JSON)
GOLD = json.loads(_GOLD_JSON)
SAVED_RUNS = json.loads(_RUNS_JSON)
TASK_COMPARISON = json.loads(_TASK_COMPARISON_JSON)
ROUTE_COMPARISON = json.loads(_ROUTE_COMPARISON_JSON)
SHORT_PRACTICE = json.loads(_SHORT_PRACTICE_JSON)
ERROR_CASES = json.loads(_ERROR_CASES_JSON)
SCHEMA_ROWS = json.loads(_SCHEMA_JSON)


# ==================== 3. 两版提示词 ====================
SYSTEM_PROMPT = r'''你是一名严谨的医学信息抽取助手。你只能依据用户提供的摘要文本，按给定 Schema 输出 JSON。不得使用摘要之外的医学常识补充事实。只输出 JSON，不要输出解释。'''
PROMPT_A = r'''任务：从下面这篇医学摘要中抽取符合 Schema 的三元组（head, relation, tail）。

【实体类型】（head_type / tail_type 只能取以下四个字符串之一）
- DRUG：药物、药物组合或治疗方案名称
- DISEASE：疾病、综合征、感染或病理状态
- GENE：基因或蛋白靶点名称（如 EGFR、HER2、BRAF、KIT、BRCA1）
- GENE_MUTATION：带具体位点或突变描述的基因突变（如 EGFR T790M mutation、BRAF V600E mutation）

【关系类型】（relation 只能取以下四个中文字符串之一，必须原样输出，不得翻译成英文或改写）
- 治疗：head 为 DRUG，tail 为 DISEASE；原文明确该药用于治疗或改善该疾病（如 treats、therapy for、effective in、improves survival in、reduces death rate）。
- 抑制：head 为 DRUG，tail 为 GENE 或 GENE_MUTATION；原文明确药物靶向或抑制该基因/突变（如 inhibitor、targets、antibody against）。
- 诱发：head 为 GENE_MUTATION 或 DISEASE，tail 为 DISEASE；原文明确前者引起、导致或增加后者（如 caused by、lead to、cause of、increased risk of）。
- 突变：head 为 GENE，tail 为 DISEASE；原文明确该基因在该疾病中发生突变（如 mutations in EGFR in NSCLC、BRCA-mutated breast cancer）。

【抽取规则】
1. 实体名称优先使用摘要原文中的英文表述；head 与 tail 用最小完整名词短语（如 "gefitinib"、"EGFR"、"non-small-cell lung cancer"）。当原文用“药物类别 + 具体药名”表述时（如 BRAF inhibitor vemurafenib），head 取具体药名。
2. 同一实体对只输出一个最明确的关系。
3. 严格区分阳性与否定、条件、推测：某一句含有 no、not、none、without、reduced sensitivity、may、could、uncertain 等表述时，不得仅依据该句输出阳性关系；但同一篇其他句子中的明确阳性陈述仍应正常抽取。
4. 不要输出摘要未明确陈述的常识推断。
5. doc_id、para_id 必须取自给出文本；每条三元组必须能定位到对应段落。请逐段通读全文，不要只取最先出现的句子；一篇摘要通常有 2—5 条可抽取的三元组。
6. 每个三元组必须包含 head、head_type、relation、tail、tail_type、doc_id、para_id 七个字段。

【示例】
输入：
doc_id: doc_99
[para_01] DrugA is a kinase inhibitor that targets the GeneB V600E mutation and improves survival in patients with DiseaseC. GeneB mutations are common in DiseaseC, and germline GeneB mutations cause DiseaseC in some families.
输出：
{"triples": [{"head": "DrugA", "head_type": "DRUG", "relation": "抑制", "tail": "GeneB V600E mutation", "tail_type": "GENE_MUTATION", "doc_id": "doc_99", "para_id": "para_01"}, {"head": "DrugA", "head_type": "DRUG", "relation": "治疗", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01"}, {"head": "GeneB", "head_type": "GENE", "relation": "突变", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01"}, {"head": "GeneB germline mutations", "head_type": "GENE_MUTATION", "relation": "诱发", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01"}]}
【输出格式】
仅输出一个 JSON 对象，不要解释。没有可抽取的三元组时输出 {"triples": []}。
三元组中不要包含 evidence 字段。

【待抽取摘要】
{document_block}
'''
PROMPT_B = r'''任务：从下面这篇医学摘要中抽取符合 Schema 的三元组（head, relation, tail）。

【实体类型】（head_type / tail_type 只能取以下四个字符串之一）
- DRUG：药物、药物组合或治疗方案名称
- DISEASE：疾病、综合征、感染或病理状态
- GENE：基因或蛋白靶点名称（如 EGFR、HER2、BRAF、KIT、BRCA1）
- GENE_MUTATION：带具体位点或突变描述的基因突变（如 EGFR T790M mutation、BRAF V600E mutation）

【关系类型】（relation 只能取以下四个中文字符串之一，必须原样输出，不得翻译成英文或改写）
- 治疗：head 为 DRUG，tail 为 DISEASE；原文明确该药用于治疗或改善该疾病（如 treats、therapy for、effective in、improves survival in、reduces death rate）。
- 抑制：head 为 DRUG，tail 为 GENE 或 GENE_MUTATION；原文明确药物靶向或抑制该基因/突变（如 inhibitor、targets、antibody against）。
- 诱发：head 为 GENE_MUTATION 或 DISEASE，tail 为 DISEASE；原文明确前者引起、导致或增加后者（如 caused by、lead to、cause of、increased risk of）。
- 突变：head 为 GENE，tail 为 DISEASE；原文明确该基因在该疾病中发生突变（如 mutations in EGFR in NSCLC、BRCA-mutated breast cancer）。

【抽取规则】
1. 实体名称优先使用摘要原文中的英文表述；head 与 tail 用最小完整名词短语（如 "gefitinib"、"EGFR"、"non-small-cell lung cancer"）。当原文用“药物类别 + 具体药名”表述时（如 BRAF inhibitor vemurafenib），head 取具体药名。
2. 同一实体对只输出一个最明确的关系。
3. 严格区分阳性与否定、条件、推测：某一句含有 no、not、none、without、reduced sensitivity、may、could、uncertain 等表述时，不得仅依据该句输出阳性关系；但同一篇其他句子中的明确阳性陈述仍应正常抽取。
4. 不要输出摘要未明确陈述的常识推断。
5. doc_id、para_id 必须取自给出文本；每条三元组必须能定位到对应段落。请逐段通读全文，不要只取最先出现的句子；一篇摘要通常有 2—5 条可抽取的三元组。
6. 每个三元组必须包含 head、head_type、relation、tail、tail_type、doc_id、para_id 七个字段。

【示例】
输入：
doc_id: doc_99
[para_01] DrugA is a kinase inhibitor that targets the GeneB V600E mutation and improves survival in patients with DiseaseC. GeneB mutations are common in DiseaseC, and germline GeneB mutations cause DiseaseC in some families.
输出：
{"triples": [{"head": "DrugA", "head_type": "DRUG", "relation": "抑制", "tail": "GeneB V600E mutation", "tail_type": "GENE_MUTATION", "doc_id": "doc_99", "para_id": "para_01", "evidence": "DrugA is a kinase inhibitor that targets the GeneB V600E mutation and improves survival in patients with DiseaseC."}, {"head": "DrugA", "head_type": "DRUG", "relation": "治疗", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01", "evidence": "DrugA is a kinase inhibitor that targets the GeneB V600E mutation and improves survival in patients with DiseaseC."}, {"head": "GeneB", "head_type": "GENE", "relation": "突变", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01", "evidence": "GeneB mutations are common in DiseaseC, and germline GeneB mutations cause DiseaseC in some families."}, {"head": "GeneB germline mutations", "head_type": "GENE_MUTATION", "relation": "诱发", "tail": "DiseaseC", "tail_type": "DISEASE", "doc_id": "doc_99", "para_id": "para_01", "evidence": "GeneB mutations are common in DiseaseC, and germline GeneB mutations cause DiseaseC in some families."}]}
【证据要求（必须严格遵守）】
1. 每条三元组必须在七个基本字段之外额外包含 evidence 字段：从对应 para_id 的段落中逐字复制一句支持该关系的原文句子，不得改写、不得拼接、不得翻译。
2. 如果找不到能够逐字引用的原文证据，必须放弃输出该三元组。
3. evidence 必须是原文的连续子串，且包含 head 与 tail 或能直接支持该关系的表述。
4. 没有可抽取的三元组时输出 {"triples": []}。
5. 输出中不要包含任何其他字段或解释。

【待抽取摘要】
{document_block}
'''


def document_block(doc: dict) -> str:
    paras = "\n".join(f"[{p['para_id']}] {p['text']}" for p in doc["paragraphs"])
    return f"doc_id: {doc['doc_id']}\ntitle: {doc['title']}\n{paras}"


# ==================== 4. 可选：调用本地模型重新抽取 ====================
def parse_json_output(text: str):
    """从模型输出中截取 JSON 对象；返回 (ok, triples, error)。"""
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for part in parts:
            if "{" in part and "}" in part:
                t = part.strip()
                if t.lower().startswith("json"):
                    t = t[4:].strip()
                break
    start = t.find("{")
    if start < 0:
        return False, [], "no '{' in output"
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(t[start:])
    except Exception as exc:  # noqa: BLE001
        return False, [], f"json decode error: {exc}"
    if not isinstance(obj, dict) or not isinstance(obj.get("triples"), list):
        return False, [], "missing 'triples' list"
    triples = []
    for item in obj["triples"]:
        if not isinstance(item, dict):
            continue
        triples.append({
            "head": str(item.get("head", "")).strip(),
            "head_type": str(item.get("head_type", "")).strip().upper(),
            "relation": str(item.get("relation", "")).strip(),
            "tail": str(item.get("tail", "")).strip(),
            "tail_type": str(item.get("tail_type", "")).strip().upper(),
            "doc_id": str(item.get("doc_id", "")).strip(),
            "para_id": str(item.get("para_id", "")).strip(),
            "evidence": str(item.get("evidence", "")).strip(),
        })
    return True, triples, ""


def triples_complete(triples: list[dict]) -> bool:
    """结构校验：每条三元组的必需字段都不能为空。"""
    return all(all(str(t.get(k, "")).strip() for k in REQUIRED_TRIPLE_FIELDS) for t in triples)


def _generate(model, tokenizer, system: str, user: str, max_new_tokens: int) -> str:
    import torch

    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def run_extraction(docs: list[dict], model_dir: Path, max_new_tokens: int = 384, log=print) -> dict:
    """用本地 Qwen2.5-3B-Instruct 重新跑 Prompt A / B，返回 {"A": [...], "B": [...]}。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    dtype = torch.float16 if use_cuda else torch.float32
    kw = dict(local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, use_kernels=False, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype, **kw)
    model.to("cuda" if use_cuda else "cpu")
    model.eval()

    out = {"A": [], "B": []}
    for tag, template in (("A", PROMPT_A), ("B", PROMPT_B)):
        for doc in docs:
            user = template.replace("{document_block}", document_block(doc))
            t0 = time.perf_counter()
            raw = _generate(model, tok, SYSTEM_PROMPT, user, max_new_tokens)
            elapsed = time.perf_counter() - t0
            ok, triples, err = parse_json_output(raw)
            if not ok:
                # 输出被截断或 JSON 不完整时，放宽输出预算重试一次
                t_retry = time.perf_counter()
                raw2 = _generate(model, tok, SYSTEM_PROMPT, user, min(max_new_tokens * 2, 2048))
                ok2, triples2, err2 = parse_json_output(raw2)
                elapsed += time.perf_counter() - t_retry
                if ok2:
                    raw, ok, triples, err = raw2, ok2, triples2, err2
            if ok and not triples_complete(triples):
                ok, err = False, "incomplete triple fields"
            out[tag].append({
                "doc_id": doc["doc_id"], "parse_ok": ok, "parse_error": err,
                "n_triples": len(triples), "latency_sec": round(elapsed, 1), "triples": triples,
            })
            log(f"[{tag}] {doc['doc_id']}  {'OK ' if ok else 'FAIL'}  triples={len(triples):2d}  {elapsed:5.1f}s")
    return out


# ==================== 5. 评估：证据检查 / 指标 ====================
def check_evidence(triple: dict, doc: dict) -> dict:
    """检查 evidence 是否为指定段落（或任意段落）的原文连续子串。"""
    ev = norm_ws(triple.get("evidence", ""))
    paras = {p["para_id"]: norm_ws(p["text"]) for p in doc["paragraphs"]}
    if not ev:
        return {"has_evidence": False, "in_para": False, "in_any_para": False, "matched_para": ""}
    in_para = False
    matched_para = ""
    for pid, text in paras.items():
        if ev in text or ev.lower() in text.lower():
            matched_para = pid
            if pid == triple.get("para_id"):
                in_para = True
            break
    return {"has_evidence": True, "in_para": in_para,
            "in_any_para": bool(matched_para), "matched_para": matched_para}


def evidence_contains_entities(triple: dict) -> bool:
    """evidence 是否同时包含 head 与 tail 的字面写法（忽略大小写与多余空白）。"""
    ev = norm_ws(triple.get("evidence", "")).lower()
    head = norm_ws(triple.get("head", "")).lower()
    tail = norm_ws(triple.get("tail", "")).lower()
    return bool(ev and head and tail and head in ev and tail in ev)


def assert_gold_evidence(docs: dict, gold: dict) -> None:
    """黄金标注自检：每条 evidence 必须是所标段落中的连续原文子串，否则直接报错。"""
    for doc_id, triples in gold.items():
        paras = {p["para_id"]: norm_ws(p["text"]).lower() for p in docs[doc_id]["paragraphs"]}
        for g in triples:
            ev = norm_ws(g.get("evidence", "")).lower()
            if not ev or ev not in paras.get(g["para_id"], ""):
                raise ValueError(f"gold evidence 不在所标段落: {doc_id}/{g.get('para_id')}")


def evaluate_prompt(tag: str, records: list[dict], docs: dict, gold: dict):
    """返回 (总体指标 dict, 逐文档行 list, 三元组明细行 list)。"""
    rec_by_doc = {r["doc_id"]: r for r in records}
    detail_rows, per_doc_rows = [], []
    tot_tp = tot_fp = tot_fn = 0
    ent_tp = ent_pred = ent_gold = 0
    n_pred = n_gold = 0
    n_invalid_rel = n_type_violation = 0
    n_no_ev = n_ev_in_para = n_ev_any = n_ev_contains = 0
    parse_fail = sum(1 for r in records if not r.get("parse_ok"))
    n_duplicate = 0

    for doc_id, doc in docs.items():
        gold_triples = gold.get(doc_id, [])
        rec = rec_by_doc.get(doc_id)
        raw_preds = rec["triples"] if rec and rec.get("parse_ok") else []
        # 去重：同一文档内 (head, relation, tail) 语义相同的重复输出只计一次
        preds = []
        for t in raw_preds:
            dup = any(str(t["relation"]).strip() == str(u["relation"]).strip()
                      and entity_match(t["head"], u["head"]) and entity_match(t["tail"], u["tail"])
                      for u in preds)
            if dup:
                n_duplicate += 1
            else:
                preds.append(t)
        gold_used = [False] * len(gold_triples)
        doc_tp = doc_fp = doc_fn = 0

        # 实体集合（文档级去重）
        pred_entities, gold_entities = [], []
        for t in preds:
            for name in (t["head"], t["tail"]):
                if name and not any(entity_match(name, x) for x in pred_entities):
                    pred_entities.append(name)
        for g in gold_triples:
            for name in (g["head"], g["tail"]):
                if name and not any(entity_match(name, x) for x in gold_entities):
                    gold_entities.append(name)
        used_gold_ent = [False] * len(gold_entities)
        for pe in pred_entities:
            hit = next((i for i, ge in enumerate(gold_entities) if not used_gold_ent[i] and entity_match(pe, ge)), None)
            if hit is not None:
                used_gold_ent[hit] = True
                ent_tp += 1
        ent_pred += len(pred_entities)
        ent_gold += len(gold_entities)

        for t in preds:
            matched_idx = None
            for i, g in enumerate(gold_triples):
                if gold_used[i]:
                    continue
                if str(t["relation"]).strip() != g["relation"]:
                    continue
                if entity_match(t["head"], g["head"]) and entity_match(t["tail"], g["tail"]):
                    matched_idx = i
                    break
            triple_match = matched_idx is not None
            if triple_match:
                gold_used[matched_idx] = True
                doc_tp += 1
            else:
                doc_fp += 1
            rel_ok = relation_legal(t["relation"])
            type_ok = rel_ok and types_legal(t["relation"], t["head_type"], t["tail_type"])
            ev = check_evidence(t, doc)
            ev_ent = evidence_contains_entities(t)
            n_no_ev += 0 if ev["in_para"] else 1
            n_ev_in_para += 1 if ev["in_para"] else 0
            n_ev_any += 1 if ev["in_any_para"] else 0
            n_ev_contains += 1 if ev_ent else 0
            if not rel_ok:
                n_invalid_rel += 1
            elif not type_ok:
                n_type_violation += 1
            detail_rows.append({
                "prompt": tag, "doc_id": doc_id, "head": t["head"], "head_type": t["head_type"],
                "relation": t["relation"], "tail": t["tail"], "tail_type": t["tail_type"],
                "para_id": t["para_id"], "evidence": t["evidence"],
                "relation_legal": rel_ok, "types_legal": type_ok,
                "evidence_in_para": ev["in_para"], "evidence_any": ev["in_any_para"],
                "evidence_matched_para": ev["matched_para"],
                "evidence_contains_entities": ev_ent,
                "matches_gold": triple_match, "_fn": False,
            })

        doc_fn = gold_used.count(False)
        for i, g in enumerate(gold_triples):
            if not gold_used[i]:
                detail_rows.append({
                    "prompt": tag, "doc_id": doc_id, "head": g["head"], "head_type": g["head_type"],
                    "relation": g["relation"], "tail": g["tail"], "tail_type": g["tail_type"],
                    "para_id": g["para_id"], "evidence": g["evidence"],
                    "relation_legal": True, "types_legal": True,
                    "evidence_in_para": True, "evidence_any": True, "evidence_matched_para": g["para_id"],
                    "evidence_contains_entities": evidence_contains_entities(g),
                    "matches_gold": False, "_fn": True,
                })
        p, r, f = prf(doc_tp, doc_fp, doc_fn)
        per_doc_rows.append({
            "prompt": tag, "doc_id": doc_id, "gold_n": len(gold_triples), "pred_n": len(preds),
            "TP": doc_tp, "FP": doc_fp, "FN": doc_fn,
            "triple_P": round(p, 3), "triple_R": round(r, 3), "triple_F1": round(f, 3),
            "parse_ok": bool(rec and rec.get("parse_ok")),
        })
        n_pred += len(preds)
        n_gold += len(gold_triples)
        tot_tp += doc_tp
        tot_fp += doc_fp
        tot_fn += doc_fn

    p, r, f = prf(tot_tp, tot_fp, tot_fn)
    ep = ent_tp / ent_pred if ent_pred else 0.0
    er = ent_tp / ent_gold if ent_gold else 0.0
    ef = 2 * ep * er / (ep + er) if ep + er else 0.0
    overall = {
        "提示词": f"Prompt {tag}",
        "解析成功": len(records) - parse_fail,
        "重复三元组数": n_duplicate,
        "文档数": len(records),
        "黄金三元组数": n_gold,
        "预测三元组数": n_pred,
        "TP": tot_tp, "FP": tot_fp, "FN": tot_fn,
        "关系P": round(p, 4), "关系R": round(r, 4), "关系F1": round(f, 4),
        "实体P": round(ep, 4), "实体R": round(er, 4), "实体F1": round(ef, 4),
        "非法关系数": n_invalid_rel,
        "非法关系比例": round(n_invalid_rel / n_pred, 4) if n_pred else 0.0,
        "类型约束违规数": n_type_violation,
        "schema违规合计": n_invalid_rel + n_type_violation,
        "无证据记录数": n_no_ev,
        "无证据比例": round(n_no_ev / n_pred, 4) if n_pred else 0.0,
        "证据逐字匹配数": n_ev_any,
        "证据在指定段落数": n_ev_in_para,
        "证据含两实体数": n_ev_contains,
    }
    return overall, per_doc_rows, detail_rows


# ==================== 6. 高质量三元组导出 ====================
def matches_gold(t: dict, gold_triples: list[dict]) -> bool:
    for g in gold_triples:
        if str(t["relation"]).strip() != g["relation"]:
            continue
        if entity_match(t["head"], g["head"]) and entity_match(t["tail"], g["tail"]):
            return True
    return False


def export_triples(records_b: list[dict], docs: dict, gold: dict):
    """从 Prompt B 抽取结果生成导出记录：Schema 合法 + 类型约束通过 + evidence 在指定段落内。

    已核验 = 与人工黄金标注一致；待核验 = 证据可定位但未入黄金标注（不进下游）。
    返回 (unique_rows, verified_rows, rejected_rows, summary)。
    """
    export, rejected = [], []
    for rec in records_b:
        doc = docs.get(rec["doc_id"])
        if not rec.get("parse_ok") or doc is None:
            continue
        for t in rec["triples"]:
            ev = check_evidence(t, doc)
            rel_ok = relation_legal(t["relation"])
            type_ok = rel_ok and types_legal(t["relation"], t["head_type"], t["tail_type"])
            reasons = []
            if not rel_ok:
                reasons.append("非法关系名")
            elif not type_ok:
                reasons.append("类型约束违规")
            if not ev["in_para"]:
                reasons.append("证据不在指定段落原文中")
            base = {k: t.get(k, "") for k in EXPORT_FIELDS[:-1]}
            if reasons:
                rejected.append({**base, "verification": "未通过", "reject_reason": "；".join(reasons)})
                continue
            status = "已核验" if matches_gold(t, gold.get(t["doc_id"], [])) else "待核验"
            export.append({**base, "verification": status})

    # 语义去重：同一 doc 内 (head, relation, tail) 互相匹配的变体只保留第一条
    unique_rows = []
    for row in export:
        dup = any(row["doc_id"] == u["doc_id"] and row["relation"] == u["relation"]
                  and entity_match(row["head"], u["head"]) and entity_match(row["tail"], u["tail"])
                  for u in unique_rows)
        if not dup:
            unique_rows.append(row)
    n_semantic_dup = len(export) - len(unique_rows)
    verified_rows = [r for r in unique_rows if r["verification"] == "已核验"]
    summary = {
        "prompt": "B",
        "export_records": len(unique_rows),
        "semantic_duplicates_removed": n_semantic_dup,
        "verified": len(verified_rows),
        "pending": sum(1 for r in unique_rows if r["verification"] == "待核验"),
        "rejected": len(rejected),
        "verification_rule": "Schema合法+类型约束通过+evidence逐字位于指定段落；"
                             "已核验=与人工黄金标注一致或人工复核通过；待核验=证据可定位但未入黄金标注",
    }
    return unique_rows, verified_rows, rejected, summary


# ==================== 7. CSV / JSON 输出 ====================
def write_csv(path: Path, rows, fieldnames=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


# ==================== 8. 主流程 ====================
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="实验三：医学文档实体与关系抽取（Prompt A / B 对照）")
    ap.add_argument("--output-dir", type=Path, default=Path(tempfile.gettempdir()) / "exp03_results")
    ap.add_argument("--extract", action="store_true", help="用本地模型重新运行 Prompt A/B（需要 torch + transformers）")
    ap.add_argument("--model-dir", type=Path, default=Path("models/Qwen2.5-3B-Instruct"))
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args(argv)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    docs_list = DOCS
    docs = {d["doc_id"]: d for d in docs_list}
    gold = {g["doc_id"]: g["triples"] for g in GOLD}
    assert_gold_evidence(docs, gold)

    if args.extract:
        runs = run_extraction(docs_list, args.model_dir, args.max_new_tokens)
        for tag in ("A", "B"):
            (out / f"parsed_prompt_{tag}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in runs[tag]) + "\n", encoding="utf-8")
    else:
        runs = SAVED_RUNS

    # -------- 评估 --------
    overall_rows, per_doc_rows, detail_rows = [], [], []
    for tag in ("A", "B"):
        overall, per_doc, detail = evaluate_prompt(tag, runs[tag], docs, gold)
        overall_rows.append(overall)
        per_doc_rows.extend(per_doc)
        detail_rows.extend(detail)

    write_csv(out / "metrics.csv", overall_rows)
    write_csv(out / "per_doc_metrics.csv", per_doc_rows)
    write_csv(out / "triple_details.csv", detail_rows)
    write_csv(out / "error_candidates.csv",
              [r for r in detail_rows if not r["matches_gold"]])

    # -------- 导出 Prompt B 三元组 --------
    unique_rows, verified_rows, rejected_rows, summary = export_triples(runs["B"], docs, gold)
    write_csv(out / "triples_export.csv", unique_rows, EXPORT_FIELDS)
    write_json(out / "triples_export.json", unique_rows)
    write_csv(out / "triples_verified.csv", verified_rows, EXPORT_FIELDS)
    write_json(out / "triples_verified.json", verified_rows)
    write_csv(out / "triples_export_rejected.csv", rejected_rows, EXPORT_FIELDS + ["reject_reason"])
    write_json(out / "export_summary.json", summary)

    # -------- 对照表 / 练习题 / 错误案例 / 提示词 --------
    write_csv(out / "task_comparison.csv", TASK_COMPARISON)
    write_csv(out / "route_comparison.csv", ROUTE_COMPARISON)
    write_csv(out / "short_practice.csv", SHORT_PRACTICE)
    write_csv(out / "error_cases.csv", ERROR_CASES)
    write_csv(out / "schema.csv", SCHEMA_ROWS)

    prompt_dir = out / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    (prompt_dir / "system.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    (prompt_dir / "prompt_A.txt").write_text(PROMPT_A, encoding="utf-8")
    (prompt_dir / "prompt_B.txt").write_text(PROMPT_B, encoding="utf-8")

    # -------- 摘要行 --------
    print(f"数据：{len(docs)} 篇摘要，{sum(len(v) for v in gold.values())} 条黄金三元组")
    for row in overall_rows:
        print(f"{row['提示词']}：解析成功 {row['解析成功']}/{row['文档数']}，预测 {row['预测三元组数']} 条，"
              f"TP/FP/FN = {row['TP']}/{row['FP']}/{row['FN']}，"
              f"关系 P/R/F1 = {row['关系P']:.4f}/{row['关系R']:.4f}/{row['关系F1']:.4f}，"
              f"合法性违规 {row['非法关系数']}，类型违规 {row['类型约束违规数']}，"
              f"无证据 {row['无证据记录数']}/{row['预测三元组数']}")
    print(f"Prompt B 导出：{summary['export_records']} 条（已核验 {summary['verified']}、"
          f"待核验 {summary['pending']}），规则拒绝 {summary['rejected']} 条")
    print(f"产物目录：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
