#!/usr/bin/env python
"""
23_supplementary_tables.py — Supplementary Tables 1-7 as one Excel workbook.

    python figures_and_tables/23_supplementary_tables.py        (needs pandas, pyarrow and openpyxl)

Reads the table files written by the analysis and figure scripts (tables/) and writes tables/Supplementary_Tables.xlsx:
a "Legends" sheet and one sheet per table, with readable column headers and study names. Values are copied from the
analysis outputs; nothing is recomputed here except the standard error of the age effect, which is converted from per
year to per decade to match the fold change.

S1  studies and donor composition          data/adata_obs_ensemble.parquet
S2  cells and nuclei per processing stage  tables/qc_per_study.csv (columns study, atlas_study_id, converted, qc,
                                           scrublet, qc_kept, doublet_removed; counts from step 09 and the converted objects)
S3  integration benchmark                  results/integration_benchmark/summary_all_runs.csv (from step 06)
S4  core disease signature                 tables/disease_core_signature.csv      (step 19)
S5  gene programmes and their sources      tables/cm_programme_gene_sources.csv   (step 13)
S6  effects of disease on the programmes   tables/cm_programme_effects.csv        (step 22)
S7  age-associated genes                   tables/age_signature_genes.csv         (step 20)
"""
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

T = "tables/"
OUT = "tables/Supplementary_Tables.xlsx"
FONT = "Arial"
CONTRAST = {"NICM": "NICM vs healthy", "ICM_noninfarcted": "ICM, non-infarcted vs healthy", "ICM_infarcted": "ICM, infarcted vs healthy"}
CORE_ORDER = ["Cardiomyocyte", "Fibroblast", "Endothelial cell", "Mural cell", "Myeloid", "Neural cell", "Lymphatic Endothelial cell"]
# publication title of each study, by the study identifier used in the atlas
TITLES = {
    "BoonSimCirculation2021": "Sex-specific control of human heart maturation by the progesterone receptor",
    "ChaffinNature2022": "Single-nucleus profiling of human dilated and hypertrophic cardiomyopathy",
    "CoddenCardioCVMed2022": "Single nucleus RNA-sequencing reveals altered intercellular communication and dendritic cell activation in nonobstructive hypertrophic cardiomyopathy",
    "EraslanScience2022": "Single-nucleus cross-tissue molecular reference maps toward understanding disease gene function",
    "HanNature2020": "Construction of a human cell landscape at single-cell level",
    "HeGenomeBiology2020": "Single-cell transcriptome profiling of an adult human cell atlas of 15 major organs",
    "HeartCellAtlasNature2023": "Spatially resolved multiomics of human cardiac niches",
    "HockerSciAdv2022": "Cardiac cell type-specific gene regulatory programs and disease risk association",
    "KoeningNatCVR2022": "Single-cell transcriptomics reveals cell-type-specific diversification in human heart failure",
    "KuppeNature2022": "Spatial multi-omic map of human myocardial infarction",
    "LarsonBMCMedGen2021": "A method for cryopreservation and single nucleus RNA-sequencing of normal adult human interventricular septum heart tissue reveals cellular diversity and function",
    "NicinNatCVR2022": "A human cell atlas of the pressure-induced hypertrophic heart",
    "RaoBasicResCardiol2021": "Resolving the intertwining of inflammation and fibrosis in human heart failure at single-cell level",
    "SelewaNatComm2023": "Single-cell genomics improves the discovery of risk variants and genes of atrial fibrillation",
    "SimonsonCellRep2023": "Single-nucleus RNA sequencing in ischemic cardiomyopathy reveals common transcriptional profile underlying end-stage heart failure",
    "TabulaSapiensScience2022": "The Tabula Sapiens: a multiple-organ, single-cell transcriptomic atlas of humans",
    "TuckerCirculation2020": "Transcriptional and cellular diversity of the human heart",
    "WangNatureCellBiology2020": "Single-cell reconstruction of the adult human heart during heart failure and recovery reveals the cellular landscape underlying cardiac function",
    "WehrensCellReports2022": "Single-cell transcriptomics provides insights into hypertrophic cardiomyopathy",
}
WRAP = {"Source": 90, "Study title": 80}     # long text columns: wrapped, with this width
PARQUET = "data/adata_obs_ensemble.parquet"
HP_SUMMARY = "results/integration_benchmark/summary_all_runs.csv"
LEGENDS = {     # in the order of the workbook
    "Table S1": ("Studies in the integrated atlas and donor composition by sex and disease state.",
                 "The 18 studies that passed quality control are listed, comprising 182 donors in total. Six donors (P2, P3 and P9 of Kuppe et al.; ICM-1, "
                 "ICM-2 and ICM-3 of Rao et al.) contributed both an infarcted and a non-infarcted sample, so the disease-state columns sum to 188. AS, "
                 "aortic stenosis; HCM, hypertrophic cardiomyopathy; ICM, ischaemic cardiomyopathy (infarcted and non-infarcted regions); NICM, non-ischaemic "
                 "cardiomyopathy."),
    "Table S2": ("Cells and nuclei per study at each processing stage.",
                 "Number of cells and nuclei of each of the 19 collected studies after conversion to a common gene axis, after quality control (total counts "
                 "of at least 200; mitochondrial and ribosomal fractions below 20% for whole cells and 5% for nuclei; samples with fewer than 30 cells "
                 "dropped) and after removal of doublets (Scrublet score of 0.3 or higher). Retained at quality control is the share of converted cells and "
                 "nuclei that passed quality control."),
    "Table S3": ("Hyperparameters for the scANVI models and their benchmarking results, ordered by aggregate score.",
                 "Bio conservation is the mean of isolated labels, k-means normalised mutual information (NMI), k-means adjusted Rand index (ARI), label "
                 "silhouette and cell-type local inverse Simpson's index (cLISI); batch correction is the mean of batch silhouette, integration local inverse "
                 "Simpson's index (iLISI), graph connectivity and principal component regression (PCR) comparison. All models used a ZINB gene likelihood and "
                 "a dropout rate of 0.1."),
    "Table S4": ("Core disease signature per cell type.",
                 "Genes changed in the same direction in NICM, ICM (non-infarcted regions) and ICM (infarcted regions) against healthy donors (donor pseudobulk, one PyDESeq2 "
                 "model per cell type with study, sex and diagnosis as covariates, q < 0.05 and absolute log2 fold change > 0.5 in each of the three "
                 "diagnoses). Log2 fold changes are disease against healthy."),
    "Table S5": ("Cardiomyocyte gene programmes and their sources.",
                 "The 12 gene programmes used to describe cardiomyocytes, defined before scoring. For the two programmes taken from the cardiac literature "
                 "every gene is listed with the publications that name it; the ten pathways are MSigDB Hallmark gene sets as provided by the decoupler package."),
    "Table S6": ("Effects of disease on the cardiomyocyte gene programmes.",
                 "Difference δ in the donor-level programme score between each diagnosis and healthy donors of the same age and study (linear regression on "
                 "disease status, age and study; scores in healthy SD). q: p value adjusted with the Benjamini–Hochberg procedure across the 12 programmes "
                 "and three diagnoses."),
    "Table S7": ("Age-associated genes in cardiomyocytes and fibroblasts.",
                 "Genes associated with donor age in healthy donors at q < 0.05 (donor pseudobulk, PyDESeq2 with study, sex and age as covariates; "
                 "cardiomyocytes: 72 donors from nine studies; fibroblasts: 68 donors from eight studies). Log2 fold changes and standard errors are per "
                 "decade of age."),
}

def study_and_benchmark_tables(names):
    """The studies (counted from the cell-level metadata) and the benchmark of the 18 scANVI configurations."""
    d = pd.read_parquet(PARQUET, columns=["study", "donor", "sex", "disease_state_cons_lvl1"]).astype(str)
    don = d.drop_duplicates("donor")
    assert don.donor.is_unique and len(don) == 182, len(don)
    sex = don.groupby(["study", don.sex.str.upper().str[0]]).size().unstack(fill_value=0)
    dx = d.drop_duplicates(["donor", "disease_state_cons_lvl1"]).groupby(["study", "disease_state_cons_lvl1"]).size().unstack(fill_value=0)
    st = pd.DataFrame({"Study": [names[k] for k in sex.index], "Study title": [TITLES[k] for k in sex.index],
                       "Donors": don.groupby("study").size().reindex(sex.index).values, "Female": sex["F"].values, "Male": sex["M"].values,
                       "AS": dx["AS"].values, "HCM": dx["HCM"].values, "ICM, infarcted": dx["ICM_infarcted"].values,
                       "ICM, non-infarcted": dx["ICM_noninfarcted"].values, "NICM": dx["NICM"].values, "Healthy": dx["healthy"].values})
    assert (st.Female + st.Male == st.Donors).all() and st[["AS", "HCM", "ICM, infarcted", "ICM, non-infarcted", "NICM", "Healthy"]].values.sum() == 188
    st = st.sort_values(["Donors", "Study"], ascending=[False, True], key=lambda c: c.str.lower() if c.dtype == object else c).reset_index(drop=True)
    h = pd.read_csv(HP_SUMMARY).sort_values("total", ascending=False).reset_index(drop=True)
    bm = pd.DataFrame({"Hidden units": h.hidden, "Layers": h.layers, "Latent dimensions": h.latent, "Bio conservation": h.bio,
                       "Batch correction": h.batch, "Aggregate score": h.total, "Selected model": ["yes"] + [""] * (len(h) - 1)})
    return (st, {}), (bm, {k: "0.0000" for k in ["Bio conservation", "Batch correction", "Aggregate score"]})


def tables():
    out = {}
    q = pd.read_csv(T + "qc_per_study.csv")
    q = q.sort_values("study", key=lambda s: s.str.lower()).reset_index(drop=True)     # alphabetical by the name shown
    names = dict(zip(q.atlas_study_id, q.study.str.split(",").str[0]))
    assert q.atlas_study_id.isin(TITLES).all(), set(q.atlas_study_id) - set(TITLES)
    out["Table S2"] = (pd.DataFrame({
        "Study": q.study, "Study title": q.atlas_study_id.map(TITLES), "Cells and nuclei after conversion": q.converted,
        "After quality control": q.qc, "After doublet removal": q.scrublet, "Retained at quality control": q.qc_kept,
        "Removed as doublets": q.doublet_removed}), {"Retained at quality control": "0.0%"})

    c = pd.read_csv(T + "disease_core_signature.csv")
    c["o"] = c.cell_type.map({k: i for i, k in enumerate(CORE_ORDER)}); c["d"] = c.direction.map({"up": 0, "down": 1})
    c = c.sort_values(["o", "d", "gene"])
    out["Table S4"] = (pd.DataFrame({
        "Cell type": c.cell_type, "Gene": c.gene, "Direction in disease": c.direction, "log2FC NICM": c.log2fc_NICM,
        "log2FC ICM, non-infarcted": c.log2fc_ICM_noninfarcted, "log2FC ICM, infarcted": c.log2fc_ICM_infarcted}),
        {k: "0.00" for k in ["log2FC NICM", "log2FC ICM, non-infarcted", "log2FC ICM, infarcted"]})

    g = pd.read_csv(T + "cm_programme_gene_sources.csv")
    out["Table S5"] = (pd.DataFrame({
        "Programme": g.programme, "Origin": ["MSigDB Hallmark gene set" if "HALLMARK" in str(x) else "Cardiac literature" for x in g.gene],
        "Gene or gene set": g.gene, "Genes in programme": g.n_genes, "Source": g.source}), {})

    e = pd.read_csv(T + "cm_programme_effects.csv")
    out["Table S6"] = (pd.DataFrame({
        "Programme": e.programme_label, "Comparison": e.contrast.map(CONTRAST), "δ (healthy SD)": e.delta, "95% CI, lower": e.ci_lo,
        "95% CI, upper": e.ci_hi, "p": e.p, "q": e.fdr, "n, first group": e.n_disease, "n, comparison group": e.n_healthy,
        "Studies": e.studies.map(lambda s: ", ".join(names.get(k, k) for k in str(s).split(",")))}),
        {"δ (healthy SD)": "0.00", "95% CI, lower": "0.00", "95% CI, upper": "0.00", "p": "0.0000", "q": "0.0000"})

    a = pd.read_csv(T + "age_signature_genes.csv")
    a["o"] = a.cell_type.map({"Cardiomyocyte": 0, "Fibroblast": 1}); a = a.sort_values(["o", "padj", "pvalue"])
    out["Table S7"] = (pd.DataFrame({
        "Gene": a.gene, "Cell type": a.cell_type, "Direction with age": a.direction, "Mean normalised count": a.baseMean,
        "log2FC per decade": a.log2fc_per_decade, "Standard error (per decade)": a.lfcSE * 10, "Wald statistic": a.stat,
        "p": a.pvalue, "q": a.padj}),
        {"Mean normalised count": "#,##0.0", "log2FC per decade": "0.000", "Standard error (per decade)": "0.000", "Wald statistic": "0.00",
         "p": "0.00E+00", "q": "0.00E+00"})
    out["Table S1"], out["Table S3"] = study_and_benchmark_tables(dict(zip(q.atlas_study_id, q.study)))
    return {k: out[k] for k in sorted(out)}



def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tabs = tables()
    wb = Workbook()
    head = Font(name=FONT, size=10, bold=True); body = Font(name=FONT, size=10); ital = Font(name=FONT, size=10, italic=True)
    fill = PatternFill("solid", start_color="E8ECEF"); line = Border(bottom=Side(style="thin", color="7A7A75"))

    ws = wb.active; ws.title = "Legends"
    ws["A1"] = "Supplementary Tables"; ws["A1"].font = Font(name=FONT, size=13, bold=True)
    ws["A2"] = "An integrated cardiac transcriptome atlas defines core disease and ageing signatures of the human heart"
    ws["A2"].font = body
    for j, h in enumerate(["Table", "Title", "Legend", "Rows"], 1):
        c = ws.cell(row=4, column=j, value=h); c.font = head; c.fill = fill; c.border = line
    for i, (k, (title, legend)) in enumerate(LEGENDS.items(), 5):
        for j, v in enumerate([k, title, legend, len(tabs[k][0])], 1):
            c = ws.cell(row=i, column=j, value=v); c.font = head if j == 1 else body
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABCD", [11, 42, 110, 8]): ws.column_dimensions[col].width = w

    for k, (df, fmts) in tabs.items():
        ws = wb.create_sheet(k)
        ws["A1"] = f"Supplementary {k.replace('S', '')}: {LEGENDS[k][0]}"; ws["A1"].font = head
        for j, h in enumerate(df.columns, 1):
            c = ws.cell(row=3, column=j, value=h); c.font = head; c.fill = fill; c.border = line
            c.alignment = Alignment(wrap_text=True, vertical="bottom")
        for i, row in enumerate(df.itertuples(index=False), 4):
            for j, (h, v) in enumerate(zip(df.columns, row), 1):
                v = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
                c = ws.cell(row=i, column=j, value=v)
                c.font = ital if h == "Gene" or (h == "Gene or gene set" and "HALLMARK" not in str(v)) else body
                if h in fmts: c.number_format = fmts[h]
                elif isinstance(v, int): c.number_format = "#,##0"
                if h in WRAP: c.alignment = Alignment(wrap_text=True, vertical="top")
        for j, h in enumerate(df.columns, 1):
            longest = max([len(str(h))] + [len(f"{v:,.3f}" if isinstance(v, float) else str(v)) for v in df[h]])
            ws.column_dimensions[get_column_letter(j)].width = WRAP[h] if h in WRAP else min(max(longest + 2, 10), 46)
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:{get_column_letter(len(df.columns))}{3 + len(df)}"
    wb.save(OUT)
    print("wrote", OUT, {k: len(v[0]) for k, v in tabs.items()})


if __name__ == "__main__":
    main()
