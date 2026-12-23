import os

import scanpy as sc
import pandas as pd
import numpy as np
import scvi
import pyensembl
import anndata
import sys

scvi.settings.seed = 0

folder = sys.argv[1]
print("#"*50)
print("This script converts a seurat files folder to an adata object")
print("Additionally, hugo is converted to ensemblid and always updated to ensemblerelease 110")
base_path = f"./final_data/{folder}/seurat_files/"
print(f"Files in folder are: {os.listdir(base_path)}")

# Helper functions
def add_sample_col(metadata):
    if "sample" not in metadata.columns:
        print("Adding sample col to metadata")
        metadata["sample"] = metadata["donor"]
    return metadata

def process_disease_state_col(metadata):
    if "disease_state" not in metadata.columns:
        print("Adding disease_state col to metadata")
        metadata["disease_state"] = "healthy"
    elif metadata["disease_state"].isna().sum() > 0:
        print("Filling disease_state with healthy")
        metadata.loc[metadata["disease_state"].isna(), "disease_state"] = "healthy"
    if (metadata["disease_state"] == "Donor").sum() > 1:
        metadata.loc[metadata["disease_state"] == "Donor"] = "healthy"
    if (metadata["disease_state"] == "NF").sum() > 1:
        metadata.loc[metadata["disease_state"] == "NF"] = "healthy"
    for case in ["DCM", "ICM", "HCM"]:
        metadata.loc[metadata["disease_state"].str.contains(case),  "disease_state"] = case
    return metadata

def process_percent_mt_col(metadata):
    if "perecent_mt" in metadata.columns:
        if (metadata["percent_mt"]>1).sum() > 0:
            print("Metadata percent_mt is greater 1, hence divide by 100")
            metadata["percent_mt"] = metadata["percent_mt"]/100
    return metadata

def check_for_gene_variants(genes):
    contains_versions = any(np.array(["." in g for g in genes]) & np.array(["ENSG" in g for g in genes]))
    contains_PAR = any(["_PAR" in g for g in genes])
    if contains_versions:
        print("- There are gene versions in this dataset")
    if contains_PAR:
        print("- There are PAR genes in this dataset")
    return (contains_versions, contains_PAR)

def average_par_genes(data, genes):
    for gene in genes:
        gene_names = data.var_names[data.var_names.str.startswith(gene.split(".")[0])].values
        gene_idx1 = np.where(data.var_names == gene_names[0])[0][0]
        gene_idx2 = np.where(data.var_names == gene_names[1])[0][0]
        genes_avg = data.X[:,[gene_idx1,gene_idx2]].mean(axis = 1).round(0)
        if "PAR" in gene_names[0]:
            replace_idx = gene_idx2
        else:
            replace_idx = gene_idx1
        data.X[:,replace_idx] = genes_avg
    return data

def drop_par_genes(data):
    return data[:,~data.var_names.str.contains("PAR")]

def remove_ensembl_version(data):
    data.var_names = data.var_names.str.split(".").str[0]
    return data

def check_for_non_ensemblid(genes):
    if any(~np.array([g.startswith("ENSG") for g in genes])):
        print("Data does contain non ENSG names")
        return True
    return False

def get_ensembl_id(gene, database):
    try:
        return database.genes_by_name(gene)[0].gene_id
    except:
        return "NF"

def get_ensembl_release(genes):
    releases = range(80,111)
    best_match_score = 0
    best_match_release = None
    for release in releases:
        database = pyensembl.EnsemblRelease(release)
        # print(f"Checking release {release}")
        match = (np.array([get_ensembl_id(g, database) for g in genes])!="NF").mean()
        print(f"Release {release} matches {match}")
        if match > best_match_score:
            best_match_score = match
            best_match_release = release
        if match == 1:
            print(f"Perfect match found, best match is {best_match_release} with score {best_match_score}")
            return best_match_release
    print(f"Best match is {best_match_release} with score {best_match_score}")
    return best_match_release

def match_ensemblrelease(adata):
    releases = range(80,111)
    best_match_score = 0
    best_match_release = None
    for release in releases:
        database = pyensembl.EnsemblRelease(release)
        match = pd.Series(adata.var_names.values).isin(database.gene_ids()).mean()
        print(f"Release {release} matches {match}")
        if match > best_match_score:
            best_match_score = match
            best_match_release = release
        if match == 1:
            print(f"Perfect match found, best match is {best_match_release} with score {best_match_score}")
            return best_match_release
    print(f"Best match is {best_match_release} with score {best_match_score}")
    return best_match_release

def get_ensembl_id_list(gene, database) -> list:
    try:
        return database.genes_by_name(gene)
    except:
        return []
    
def get_gene_biotype(gene, database):
    try:
        return database.gene_by_id(gene).biotype
    except:
        return "antisense"
    
def remove_antisense_from_list(ensembl_id_list):
    for i, ensembl_id in enumerate(ensembl_id_list):
        if ensembl_id.biotype == "antisense":
            ensembl_id_list.pop(i)
    return ensembl_id_list

def read_ensembl_release(release):
    columns_dict = {
    "mapping_session": ["mapping_session_id", "old_db_name", "new_db_name", "old_release", "new_release", "old_assembly", "new_assembly", "created"],
    "mapping_set": ["mapping_set_id", "internal_schema_build", "external_schema_build"],
    "stable_id_event": ["old_stable_id", "old_version", "new_stable_id", "new_version", "mapping_session_id", "type", "score"]
    }
    dfs = {}
    folder = f"./ensembl_releases/ensemblrelease_{release}"
    for file in os.listdir(folder):
        dfs[file.split(".")[0]] = pd.read_csv(f"{folder}/{file}", sep = "\t", header = None)
        for c in dfs[file.split(".")[0]].columns:
            if dfs[file.split(".")[0]][c].dtype == "O":
                dfs[file.split(".")[0]].loc[:,c] = dfs[file.split(".")[0]].loc[:,c].str.strip()
        dfs[file.split(".")[0]].columns = columns_dict[file.split(".")[0]]
    return dfs

def update_release(origin, target, adata_df, ensembl_release, verbose = False):
    try:
        mapping_session = ensembl_release["mapping_session"].loc[(ensembl_release["mapping_session"]["old_release"]==origin) & (ensembl_release["mapping_session"]["new_release"]==target), "mapping_session_id"].values[0]
    except:
        # No mapping taking place between these releases
        print(f"No mapping taking place between {origin} and {target}, returning adata_df")
        return adata_df
    mapping_table = ensembl_release["stable_id_event"].loc[ensembl_release["stable_id_event"]["mapping_session_id"]==mapping_session,:]
    mapping_table = mapping_table.loc[mapping_table["old_stable_id"].str.startswith("ENSG"), :]
    drop_columns = []
    new_columns = {}
    print(f"Release {origin} starting with {adata_df.shape} adata shape")
    for i, ensemblid in enumerate(adata_df.columns):
        # if verbose: print(f"- Working on {ensemblid} in loop {i}")
        changes = mapping_table.loc[(mapping_table["old_stable_id"]==ensemblid) & (mapping_table["new_stable_id"]!=ensemblid),:]
        # if verbose: print(f"{changes}")
        if "\\N" in changes["new_stable_id"].values:
            # Check if ensemblid will be dropped
            drop_columns.append(ensemblid)
            changes = changes.loc[changes["new_stable_id"]!="\\N",:]
            if verbose: print(f"- Dropped \\N values")
        if changes.shape[0] == 0:
            # this ensemblid was not changed or just discontinued
            # if verbose: print(f"- No changes or just discontinued")
            continue
        else:
            # We have at least one change and go through all variants now
            n = changes.shape[0]
            if verbose: print(f"- We have {n} changes")
            if n == 1:
                new_ensemblid = changes["new_stable_id"].values[0]
                counts = adata_df[ensemblid].values
                if new_ensemblid in adata_df.columns:
                    # Matches to another existing ID, add and drop
                    if verbose: print(f"- Matches existing column, add and drop")
                    adata_df.loc[:,new_ensemblid] = adata_df.loc[:,new_ensemblid] + counts
                    drop_columns.append(ensemblid)
                elif new_ensemblid in new_columns.keys():
                    # Matches to another new ID, add and drop
                    if verbose: print(f"- Matches to new_column - add and drop")
                    new_count = new_columns[new_ensemblid] + counts
                    new_columns[new_ensemblid] = new_count
                    drop_columns.append(ensemblid)
                else:
                    # Not in new columns or adata_df means we just rename the column
                    if verbose: print(f"- Does not match another column, just rename")
                    adata_df = adata_df.rename(columns = {ensemblid: new_ensemblid})
            else:
                # We have multiple matches, meaning we have to separate the count
                if verbose: print(f"- Working on multiple matches")
                if verbose: print(changes["new_stable_id"].values)
                counts = adata_df[ensemblid] / n
                if verbose: print(f"New columns before has length: {len(new_columns)}")
                for new_ensemblid in changes["new_stable_id"].values:
                    if new_ensemblid in adata_df.columns:
                        # Matches to another existing ID, add and drop
                        if verbose: print(f"    - ID found in adata_df.columns")
                        adata_df[new_ensemblid] = adata_df[new_ensemblid] + counts.values
                    elif new_ensemblid in new_columns.keys():
                        if verbose: print(f"    - ID found in new_columns")
                        # Matches to another new ID, add and drop
                        new_count = new_columns[new_ensemblid] + counts.values
                        new_columns[new_ensemblid] = new_count
                    else:
                        # Not in new columns or adata_df means we add a new column
                        if verbose: print(f"    - ID not found, add to new columns")
                        new_columns[new_ensemblid] = counts.rename(new_ensemblid)
                if ensemblid not in drop_columns: drop_columns.append(ensemblid)
                if verbose: print(f"New columns before has length: {len(new_columns)}")
    adata_df = adata_df.drop(columns = drop_columns, axis = 1, errors="ignore")
    adata_df = pd.concat((adata_df, *new_columns.values()), axis = 1)
    print(f"Release {target} ending with {adata_df.shape} adata shape")
    return adata_df#, new_columns, drop_columns

def hugo_to_ensemblid(adata: anndata.AnnData):
    print("HUGO to ensemble update")
    df = adata.to_df()
    matching_release = get_ensembl_release(genes)
    database = pyensembl.EnsemblRelease(matching_release)
    original_columns = df.columns
    drop_columns = []
    new_columns = {}
    # We loop through all hugos by going through column names
    verbose = False
    n_original_columns = len(original_columns)
    checkpoints = list(range(0,n_original_columns, int(n_original_columns/100)))
    for i, hugo in enumerate(original_columns):
        if i in checkpoints: print(f"Progress at {int(i/n_original_columns*100)}%")
        if verbose: print(f"Working on {hugo}")
        if hugo.startswith("ENSG"): 
            if verbose: print(f"Skipped {hugo} because of ensemblid")
            continue
        # First, we get a list of all ensembl id matches
        ensembl_id_list = get_ensembl_id_list(hugo, database)
        # Then we initially remove antisense from our data
        if len(ensembl_id_list) >= 1:
            ensembl_id_list = remove_antisense_from_list(ensembl_id_list)
        if len(ensembl_id_list) == 0:
            if verbose: print(f"    -Ensembl_id_list is empty: {ensembl_id_list}")
            # When it was just an antisense and thus the list is empty,
            # or no match was found at all,
            # we drop the hugo from the initial dataframe and go ons
            drop_columns.append(hugo)
            continue
        elif len(ensembl_id_list) == 1:
            if verbose: print(f"    -Ensembl_id_list has one match: {ensembl_id_list}")
            # Then we take care of 1:1 match
            ensembl_id = ensembl_id_list[0].gene_id
            # If this however was actually a n:1 match,
            # we add the value of this column to the existing ensembl_id
            if ensembl_id in df.columns:
                if verbose: print("     -This is a n:1 match, exists as renamed column")
                df[ensembl_id] = df[ensembl_id] + df[hugo]
                # And then drop our column and go on
                drop_columns.append(hugo)
            elif ensembl_id in new_columns.keys():
                if verbose: print("     -This is a n:1 match, exists in new_columns")
                new_count = new_columns[ensembl_id] + df[hugo]
                new_columns[ensembl_id] = new_count
                # And then drop our column and go on
                drop_columns.append(hugo)
            # When it is a simple 1:1 match, we just rename the column
            else:
                if verbose: print("     -Rename the column in original dataframe")
                df = df.rename(columns = {hugo: ensembl_id})
        elif len(ensembl_id_list) > 1:
            if verbose: print(f"    -Ensembl_id_list has multiple matches: {ensembl_id_list}")
            # This is a 1:n match
            n = len(ensembl_id_list)
            if verbose: print(f"    -A 1:{n} match")
            # 1. store column values in a variable
            counts = df[hugo]
            # 2. divide values by n
            counts = counts / n
            # 3. create new column per ensembl_id and assign values
            for element in ensembl_id_list:
                ensembl_id = element.gene_id
                # If this is an m:n match, we add to existing column in dataframe
                if ensembl_id in df.columns:
                    if verbose: print("     -This is a n:1 match, exists in dataframe")
                    df[ensembl_id] = df[ensembl_id] + df[hugo]
                elif ensembl_id in new_columns.keys():
                    if verbose: print("     -Added in dictionary")
                    new_count = new_columns[ensembl_id] + counts.values
                    new_columns[ensembl_id] = new_count
                # Otherwise, we just add a new column
                else:
                    if verbose: print("     -Add the column")
                    new_columns[ensembl_id] = counts.rename(ensembl_id)
            # 4. drop original column
            drop_columns.append(hugo)
    df = df.drop(columns = drop_columns, errors="ignore")
    df = pd.concat((df, *new_columns.values()), axis = 1)
    return df, matching_release

def ensemblid_to_hugo(adata_df, release):
    print("ensemblid to hugo update")
    df = adata_df
    matching_release = release
    database = pyensembl.EnsemblRelease(matching_release)
    original_columns = df.columns
    drop_columns = []
    new_columns = {}
    # We loop through all hugos by going through column names
    verbose = False
    n_original_columns = len(original_columns)
    checkpoints = list(range(0,n_original_columns, int(n_original_columns/100)))
    for i, ensemblid in enumerate(original_columns):
        if i in checkpoints: print(f"Progress at {int(i/n_original_columns*100)}%")
        if verbose: print(f"Working on {ensemblid}")
        if not ensemblid.startswith("ENSG"): 
            if verbose: print(f"Skipped {ensemblid} because of hugo")
            continue
        # First, we get the hugo match
        try:
            hugo_id = database.gene_by_id(ensemblid)
        except:
            drop_columns.append(ensemblid)
            continue
        # Then we take care of 1:1 match
        hugo = hugo_id.gene_name
        # We check for an empty gene name
        if hugo == "":
            drop_columns.append(ensemblid)
            continue
        # If this however was actually a n:1 match,
        # we add the value of this column to the existing ensembl_id
        elif hugo in df.columns:
            if verbose: print("     -This is a n:1 match, exists as renamed column")
            df[hugo] = df[hugo] + df[ensemblid]
        elif hugo in new_columns.keys():
            if verbose: print("     -This is a n:1 match, exists in new_columns")
            new_count = new_columns[hugo] + df[ensemblid]
            new_columns[hugo] = new_count
        # When it is a simple 1:1 match, we just rename the column
        else:
            if verbose: print("     -Rename the column in original dataframe")
            df = df.rename(columns = {ensemblid: hugo})
        # 4. drop original column
        drop_columns.append(ensemblid)
    df = df.drop(columns = drop_columns, errors="ignore")
    df = pd.concat((df, *new_columns.values()), axis = 1)
    return df

#__________________________________________________________________________________________________________
# Now the actual script begins

matrix_path = base_path+"matrix.mtx"
genes_path = base_path+"genes.tsv"
barcodes_path = base_path+"barcodes.tsv"
metadata_path = base_path+"metadata_reformatted.csv"
relevant_columns = ["sample", "donor", "age", "sex", "anatomical_location", "study", "disease_state"]

print(f"Reading {matrix_path}")
adata = sc.read_mtx(matrix_path)
print(f"Reading {genes_path}")
genes = pd.read_csv(genes_path, header = None, sep = "\t")[0].values
contains_versions, contains_PAR = check_for_gene_variants(genes)
not_ensemblid = check_for_non_ensemblid(genes)
print(f"Reading {barcodes_path}")
barcodes = pd.read_csv(barcodes_path, header = None, sep = "\t")
print(f"Reading {metadata_path}")
md = pd.read_csv(metadata_path, sep = ",", index_col = "id")
common_columns = [c for c in relevant_columns if c in md.columns]
md = md.loc[:,common_columns]
#md = add_sample_col(md)
#md = process_disease_state_col(md)
#md = process_percent_mt_col(md)
print("Transposing adata")
adata = adata.transpose()

print("Merging var_names and obs_names to adata")
adata.var_names = genes
gene_overlap = adata.var
adata.obs_names = barcodes[0]

if not_ensemblid:
    adata_df, matching_release = hugo_to_ensemblid(adata)
    database = pyensembl.EnsemblRelease(matching_release)
elif not not_ensemblid:
    if contains_PAR or contains_versions:
        print("Postprocessing due to gene name versions or PAR")
    if contains_PAR:
        par_genes = np.array(genes)[["PAR" in g for g in genes]]
        adata = average_par_genes(adata, par_genes)
        adata = drop_par_genes(adata)
    if contains_versions:
        adata = remove_ensembl_version(adata)
    adata_df = adata.to_df()
    matching_release = match_ensemblrelease(adata)
    database = pyensembl.EnsemblRelease(matching_release)

# Then we update to the target release
TARGET_RELEASE = 110
ensembl_release = read_ensembl_release(TARGET_RELEASE)
biotypes = pd.Series([get_gene_biotype(g, database) for g in adata_df.columns.values])
adata_df = adata_df.loc[:,((~biotypes.isin(["antisense"])) & (~biotypes.str.contains("pseudogene"))).values]
for intermediate_release in range(matching_release, TARGET_RELEASE):
    adata_df = update_release(intermediate_release, intermediate_release+1, adata_df, ensembl_release, verbose = False)
database = pyensembl.EnsemblRelease(TARGET_RELEASE)
biotypes = pd.Series([get_gene_biotype(g, database) for g in adata_df.columns.values])
adata_df = adata_df.loc[:,((~biotypes.isin(["antisense"])).values & (~biotypes.str.contains("pseudogene"))).values]

# Convert to hugo
adata_df = ensemblid_to_hugo(adata_df, TARGET_RELEASE)

# keep "protein-coding gene" and "non-coding RNA"
hugos = pd.read_csv("./hugos.txt", sep = "\t")
adata_df = adata_df.loc[:,adata_df.columns.values[pd.Series(adata_df.columns.values).isin(hugos.loc[hugos["Locus group"].isin(["protein-coding gene", "non-coding RNA"]), "Approved symbol"])]]


print("Creating adata object")
adata = anndata.AnnData(adata_df)
print("Merging metadata to adata")
adata.obs = adata.obs.join(md).copy() #.copy() necessary to prevent view error

print("Writing adata file")
adata.write_h5ad(base_path+"adata.hd5f")
