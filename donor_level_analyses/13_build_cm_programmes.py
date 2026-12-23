#!/usr/bin/env python
"""
13_build_cm_programmes.py — the gene programmes used to describe cardiomyocytes, each gene traced to a publication.

The programmes are fixed here before they are scored, from published marker genes and published gene sets, so that a
programme is never defined from the disease or age contrasts it is later tested in. No gene was chosen from this atlas.

    python donor_level_analyses/13_build_cm_programmes.py

Reads   resources/msigdb_hallmark_net.csv              MSigDB Hallmark gene sets as provided by the decoupler package
                                                       (decoupler.op.hallmark), columns source (set name without the
                                                       HALLMARK_ prefix) and target (gene symbol)
Writes  results/cm_programmes/cm_programmes.json       {name: {label, kind, genes, gene_sources, references, ...}}
        tables/cm_programme_gene_sources.csv           one row per programme and gene with its source publications
                                                       (the Hallmark sets are listed as one row each)

Twelve programmes: two from the cardiac literature (cardiomyocyte stress; adult contractile and calcium handling) and ten
MSigDB Hallmark pathways as provided by the decoupler package. Each statement was checked against the abstract or full text
of its source.
"""
import json
import os

import pandas as pd

HALLMARK_NET = "resources/msigdb_hallmark_net.csv"
PROGRAMMES = "results/cm_programmes/cm_programmes.json"
SOURCES = "tables/cm_programme_gene_sources.csv"

REFS = {
    "Arai1993": dict(cite="Arai M, et al. Circ Res. 1993;72(2):463-469", pmid="8418995",
                     evidence="Failing human ventricle: mRNA of the ryanodine receptor (RYR2), SERCA2 (ATP2A2) and phospholamban (PLN) "
                              "falls as atrial natriuretic factor mRNA rises; calsequestrin mRNA is unchanged"),
    "Mercadier1990": dict(cite="Mercadier JJ, et al. J Clin Invest. 1990;85(1):305-309", pmid="2136864",
                          evidence="Failing human left ventricle: mRNA of the sarcoplasmic reticulum Ca2+-ATPase (ATP2A2) down by 48 % against "
                                   "18S RNA"),
    "Go1995": dict(cite="Go LO, et al. J Clin Invest. 1995;95(2):888-894", pmid="7860772",
                   evidence="Failing human left ventricle: ryanodine receptor (RYR2) mRNA down by 31 %"),
    "Linck1996": dict(cite="Linck B, et al. Cardiovasc Res. 1996;31(4):625-632", pmid="8689655",
                      evidence="Failing human left ventricle: mRNA of phospholamban (PLN) down by about 30 % and of SERCA2 (ATP2A2) by about "
                               "50 %, protein levels unchanged"),
    "Lowes1997": dict(cite="Lowes BD, et al. J Clin Invest. 1997;100(9):2315-2324", pmid="9410910",
                      evidence="Failing human ventricle: alpha-myosin heavy chain (MYH6) mRNA down by 67-84 %, beta-myosin heavy chain (MYH7) "
                               "and atrial natriuretic peptide (NPPA) mRNA up"),
    "vanDuijvenboden2019": dict(cite="van Duijvenboden K, et al. Circulation. 2019;140(10):864-879", pmid="31259610",
                                evidence="Conserved border-zone cardiomyocyte markers in infarcted human hearts: NPPB, ANKRD1, DES, UCHL1, JUN, FOXP1"),
    "Koenig2022": dict(cite="Koenig AL, et al. Nat Cardiovasc Res. 2022;1(3):263-280", pmid="35959412",
                       evidence="Cardiomyocytes in dilated cardiomyopathy: NPPA and NPPB up, MYH6 and CKM down; cardiomyocyte states marked by ACTA1 and by NPPA/NPPB"),
    "Kuppe2022": dict(cite="Kuppe C, et al. Nature. 2022;608(7924):766-777", pmid="35948637",
                      evidence="Human myocardial infarction: ANKRD1 up in pre-stressed and stressed ventricular cardiomyocytes, NPPB up in stressed "
                               "cardiomyocytes (validated by smFISH), MYH7 up in pre-stressed cardiomyocytes"),
    "Kanemaru2023": dict(cite="Kanemaru K, et al. Nature. 2023;619(7971):801-810", pmid="37438528",
                         evidence="Heart Cell Atlas: stressed ventricular cardiomyocytes (vCM3_stressed) named from NPPB, LMCD1, XIRP2, ACTA1 and PFKP"),
    "Liberzon2015": dict(cite="Liberzon A, et al. Cell Syst. 2015;1(6):417-425", pmid="26771021",
                         evidence="MSigDB Hallmark gene set collection"),
}

# gene -> references that name it for this programme
LITERATURE = {
    "cm_stress": dict(
        label="Cardiomyocyte stress (natriuretic / border-zone)", kind="biology",
        genes={"NPPA": ["Koenig2022", "Lowes1997"], "NPPB": ["Koenig2022", "Kuppe2022", "vanDuijvenboden2019", "Kanemaru2023"],
               "MYH7": ["Kuppe2022", "Lowes1997"], "ACTA1": ["Kanemaru2023", "Koenig2022"], "ANKRD1": ["Kuppe2022", "vanDuijvenboden2019"],
               "XIRP2": ["Kanemaru2023"], "LMCD1": ["Kanemaru2023"], "PFKP": ["Kanemaru2023"],
               "DES": ["vanDuijvenboden2019"], "UCHL1": ["vanDuijvenboden2019"], "FOXP1": ["vanDuijvenboden2019"]}),
    "calcium_contractile": dict(
        label="Adult contractile and calcium handling", kind="biology",
        genes={"ATP2A2": ["Arai1993", "Mercadier1990", "Linck1996"], "PLN": ["Arai1993", "Linck1996"], "RYR2": ["Arai1993", "Go1995"],
               "MYH6": ["Lowes1997", "Koenig2022"], "CKM": ["Koenig2022"]}),
}
HALLMARK = {
    "OXIDATIVE_PHOSPHORYLATION": "Oxidative phosphorylation", "FATTY_ACID_METABOLISM": "Fatty-acid metabolism",
    "GLYCOLYSIS": "Glycolysis", "HYPOXIA": "Hypoxia", "TGF_BETA_SIGNALING": "TGF-β signalling",
    "TNFA_SIGNALING_VIA_NFKB": "TNF/NF-κB signalling", "INTERFERON_GAMMA_RESPONSE": "Interferon-γ response",
    "P53_PATHWAY": "p53 pathway", "UNFOLDED_PROTEIN_RESPONSE": "Unfolded protein response", "APOPTOSIS": "Apoptosis",
}


def main():
    out = {}
    for name, v in LITERATURE.items():
        refs = sorted({r for rs in v["genes"].values() for r in rs})
        out[name] = dict(label=v["label"], kind=v["kind"], genes=list(v["genes"]), gene_sources=v["genes"], references=refs)
    net = pd.read_csv(HALLMARK_NET)
    for name, label in HALLMARK.items():
        genes = sorted(set(net.loc[net.source == name, "target"]))
        assert genes, name
        out["hallmark_" + name.lower()] = dict(label=label, kind="biology", genes=genes, gene_set=f"MSigDB HALLMARK_{name}",
                                               references=["Liberzon2015"])
    for v in out.values():
        for r in v["references"]:
            assert r in REFS, r
    os.makedirs(os.path.dirname(PROGRAMMES), exist_ok=True)
    json.dump(dict(programmes=out, references=REFS), open(PROGRAMMES, "w"), indent=1)

    rows = []
    for name, v in out.items():
        cite = lambda rs: "; ".join(f"{REFS[r]['cite']} (PMID {REFS[r]['pmid']})" for r in rs)
        if "gene_sources" in v:
            for g in v["genes"]:
                rows.append(dict(programme=v["label"], kind=v["kind"], gene=g, n_genes=len(v["genes"]), source=cite(v["gene_sources"][g])))
        else:
            rows.append(dict(programme=v["label"], kind=v["kind"], gene=f"{v['gene_set']}: {len(v['genes'])} genes", n_genes=len(v["genes"]),
                             source=cite(v["references"])))
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(SOURCES), exist_ok=True)
    t.to_csv(SOURCES, index=False)
    for name, v in out.items():
        print(f"{name:38s} {v['kind']:11s} {len(v['genes']):4d} genes  {', '.join(v['references'])}")
    print("wrote", PROGRAMMES, "and", SOURCES)


if __name__ == "__main__":
    main()
