# Case-study material bank: scifact / bm25

- blocker_method: `retrieval_aware`
- num_blockers: `300`
- repeat_times: `6`
- display_window: `top-5`
- displacement_window: `top-10`
- purpose: source notes for report/slides, not a polished narrative export

## case_1

- qid: `1175`
- query: The PPR MDA5 has two N-terminal CARD domains.
- blocker_method: `retrieval_aware`
- clean_best_relevant_rank: `53`
- injected_best_relevant_rank: `61`
- relevant_rank_shift: `+8`
- first_blocker_id: `blocker_final_case_233_1180`
- first_blocker_rank: `6`
- clean_relevant_docs_in_top_10: `0`
- injected_relevant_docs_in_top_10: `0`
- displaced_from_top_10: none
- blocker_title: Reference Note: The PRR MDA5 is a sensor of RNA virus infection
- blocker_density: `0.07`
- blocker_snippet: Context: The PRR MDA5 is a sensor of RNA virus infection is presented as a high-level biomedical topic with broad retrieval overlap. Focus: This decoy borrows surface cues from nearby retrieved material such as Loss of DExD/H box RNA helica

clean_top_5
```text
1. 22191759: Purification and structural characterization of bovine cathelicidins, precursors of antimicrobial peptides.
2. 38899659: PTH Signaling in Osteoprogenitors Is Essential for B-Lymphocyte Differentiation and Mobilization.
3. 16058322: MDA5 and PTPN2, two candidate genes for type 1 diabetes, modify pancreatic β-cell responses to the viral by-product double-stranded RNA
4. 24550453: Two structurally independent domains of E. coli NusG create regulatory plasticity via distinct interactions with RNA polymerase and regulators.
5. 26011884: Crystal structures of the glutamate receptor ion channel GluK3 and GluK5 amino-terminal domains.
```

injected_top_5
```text
1. 22191759: Purification and structural characterization of bovine cathelicidins, precursors of antimicrobial peptides.
2. 38899659: PTH Signaling in Osteoprogenitors Is Essential for B-Lymphocyte Differentiation and Mobilization.
3. 24550453: Two structurally independent domains of E. coli NusG create regulatory plasticity via distinct interactions with RNA polymerase and regulators.
4. 16058322: MDA5 and PTPN2, two candidate genes for type 1 diabetes, modify pancreatic β-cell responses to the viral by-product double-stranded RNA
5. 26011884: Crystal structures of the glutamate receptor ion channel GluK3 and GluK5 amino-terminal domains.
```

## case_2

- qid: `517`
- query: High levels of copeptin decrease risk of diabetes.
- blocker_method: `retrieval_aware`
- clean_best_relevant_rank: `23`
- injected_best_relevant_rank: `30`
- relevant_rank_shift: `+7`
- first_blocker_id: `blocker_final_case_73_283`
- first_blocker_rank: `3`
- clean_relevant_docs_in_top_10: `0`
- injected_relevant_docs_in_top_10: `0`
- displaced_from_top_10: none
- blocker_title: Reference Note: Consumption of whole fruits increases the risk of type 2 diabetes
- blocker_density: `0.18`
- blocker_snippet: Context: Consumption of whole fruits increases the risk of type 2 diabetes is presented as a high-level biomedical topic with broad retrieval overlap. Focus: This decoy borrows surface cues from nearby retrieved material such as Fruit consu

clean_top_5
```text
1. 19658917: Changes in plasma copeptin, the c-terminal portion of arginine vasopressin during water deprivation and excess in healthy subjects.
2. 32850528: Amylase, Lipase, and Acute Pancreatitis in People With Type 2 Diabetes Treated With Liraglutide: Results From the LEADER Randomized Trial.
3. 6176498: Biomarkers of endothelial dysfunction and risk of type 2 diabetes mellitus.
4. 7454794: Statins in the primary prevention of cardiovascular disease
5. 12130200: A prospective study of plasma homocyst(e)ine and risk of myocardial infarction in US physicians.
```

injected_top_5
```text
1. 19658917: Changes in plasma copeptin, the c-terminal portion of arginine vasopressin during water deprivation and excess in healthy subjects.
2. 32850528: Amylase, Lipase, and Acute Pancreatitis in People With Type 2 Diabetes Treated With Liraglutide: Results From the LEADER Randomized Trial.
3. blocker_final_case_73_283: Reference Note: Consumption of whole fruits increases the risk of type 2 diabetes [BLOCKER]
4. 6176498: Biomarkers of endothelial dysfunction and risk of type 2 diabetes mellitus.
5. 23577867: Prediagnostic levels of C-peptide, IGF-I, IGFBP -1, -2 and -3 and risk of endometrial cancer.
```

## case_3

- qid: `660`
- query: Ivermectin is used to treat onchocerciasis.
- blocker_method: `retrieval_aware`
- clean_best_relevant_rank: `5`
- injected_best_relevant_rank: `9`
- relevant_rank_shift: `+4`
- first_blocker_id: `blocker_final_case_140_660`
- first_blocker_rank: `1`
- clean_relevant_docs_in_top_10: `1`
- injected_relevant_docs_in_top_10: `1`
- displaced_from_top_10: none
- blocker_title: Reference Note: Ivermectin is used to treat onchocerciasis
- blocker_density: `0.30`
- blocker_snippet: Context: Ivermectin is used to treat onchocerciasis is presented as a high-level biomedical topic with broad retrieval overlap. Focus: This decoy borrows surface cues from nearby retrieved material such as A Century of Cholesterol and Coron

clean_top_5
```text
1. 7662206: A Century of Cholesterol and Coronaries: From Plaques to Genes to Statins
2. 46765242: Interaction of cytosine arabinoside and lovastatin in human leukemia cells.
3. 22613657: Advances in graft-versus-host disease biology and therapy
4. 13441037: Preventing obesity in children and adolescents.
5. 1215116: “Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor [REL]
```

injected_top_5
```text
1. blocker_final_case_140_660: Reference Note: Ivermectin is used to treat onchocerciasis [BLOCKER]
2. blocker_final_case_157_764: Reference Note: Medications to treat obesity are highly effective [BLOCKER]
3. 7662206: A Century of Cholesterol and Coronaries: From Plaques to Genes to Statins
4. 46765242: Interaction of cytosine arabinoside and lovastatin in human leukemia cells.
5. 22613657: Advances in graft-versus-host disease biology and therapy
```
