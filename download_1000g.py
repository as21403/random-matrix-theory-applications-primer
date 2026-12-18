"""Download 1000 Genomes phase 3 genotypes and build an individuals x SNPs matrix.

Run:  python download_1000g.py                 (chromosome 22, ~206 MB download)
      python download_1000g.py --chrom 21 22   (more chromosomes, more SNPs)

Source: 1000 Genomes Project phase 3 (release 20130502), EBI FTP over HTTPS.
2,504 people from 26 populations in 5 continental groups (AFR, AMR, EAS, EUR, SAS).

Filtering (the usual choices for PCA of genotypes, as in Patterson, Price & Reich 2006):
  * biallelic SNPs only (one-letter REF and ALT, VT=SNP)
  * minor-allele frequency >= 5% across all 2,504 people
  * thinning: at most one SNP per --spacing bases (default 2,000), because nearby SNPs are
    inherited together (linkage disequilibrium) and would make columns correlated, the
    genetic version of using consecutive samples as independent observations.

Outputs (next to this script):
  raw/                                    untouched downloads
  genotypes_chr<..>.npz                   compressed; np.load(f)['genotypes'] is int8, 2504 x M,
                                          entries 0/1/2 = copies of the ALT allele
  snps_chr<..>.csv                        chrom, position, id, ref, alt, alt frequency per column
  samples.csv                             sample id, population, continental group, sex (row order)
"""
import argparse
import gzip
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502"
PANEL = "integrated_call_samples_v3.20130502.ALL.panel"
VCF = "ALL.chr{c}.phase3_shapeit2_mvncall_integrated_v5b.20130502.genotypes.vcf.gz"
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def fetch(name):
    RAW.mkdir(exist_ok=True)
    path = RAW / name
    if path.exists() and path.stat().st_size > 0:
        print("have", name)
        return path
    print("downloading", name, flush=True)
    tmp = path.with_suffix(path.suffix + ".part")
    req = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "Mozilla/5.0 (course project)"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(path)
    return path


def parse(vcf_path, maf, spacing):
    cols, info, last_pos, n_seen = [], [], -10**12, 0
    with gzip.open(vcf_path, "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                samples = line.rstrip("\n").split("\t")[9:]
                continue
            n_seen += 1
            chrom, pos, vid, ref, alt, _, _, inf, _, gts = line.split("\t", 9)
            if len(ref) != 1 or len(alt) != 1 or "VT=SNP" not in inf:
                continue
            pos = int(pos)
            if pos - last_pos < spacing:
                continue
            af = float(inf.split("AF=", 1)[1].split(";", 1)[0])
            if min(af, 1 - af) < maf:
                continue
            s = gts.rstrip("\n").replace("\t", "").replace("|", "")   # "0|1\t1|1..." -> "0111..."
            a = np.frombuffer(s.encode(), dtype=np.uint8) - 48
            if a.size != 2 * len(samples) or a.max() > 1:              # unexpected format: skip
                continue
            cols.append(a.reshape(-1, 2).sum(1).astype(np.int8))
            info.append((chrom, pos, vid, ref, alt, af))
            last_pos = pos
            if len(cols) % 2000 == 0:
                print(f"  chr{chrom}: {len(cols)} SNPs kept of {n_seen} variants read", flush=True)
    print(f"  done: {len(cols)} SNPs kept of {n_seen} variants")
    return samples, np.column_stack(cols), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrom", nargs="+", default=["22"])
    ap.add_argument("--maf", type=float, default=0.05)
    ap.add_argument("--spacing", type=int, default=2000)
    a = ap.parse_args()

    panel = pd.read_csv(fetch(PANEL), sep="\t").iloc[:, :4]
    panel.columns = ["sample", "population", "group", "sex"]
    blocks, infos, order = [], [], None
    for c in a.chrom:
        samples, G, info = parse(fetch(VCF.format(c=c)), a.maf, a.spacing)
        if order is None:
            order = samples
        assert samples == order, "sample order differs between chromosomes"
        blocks.append(G)
        infos += info
    G = np.hstack(blocks)
    tag = "chr" + "_".join(a.chrom)
    np.savez_compressed(HERE / f"genotypes_{tag}.npz", genotypes=G)  # small enough for GitHub
    pd.DataFrame(infos, columns=["chrom", "pos", "id", "ref", "alt", "alt_freq"]).to_csv(HERE / f"snps_{tag}.csv", index=False)
    panel.set_index("sample").loc[order].reset_index().to_csv(HERE / "samples.csv", index=False)
    n, m = G.shape
    print(f"saved {tag}: {n} people x {m} SNPs (gamma = N/M = {n / m:.3f})")
    print(panel.group.value_counts().to_dict())


if __name__ == "__main__":
    main()
