# Public release checklist

Suggested repository name: `building-energy-monitoring-upgrades`.

1. Confirm all software creators and their order in `CITATION.cff`. The supplied single creator is provisional; include all eligible co-creators. Confirm institutional and coauthor permissions and the license for original research code/derived results. No code license has been imposed automatically. Choose a license only with the appropriate rights holders' authorization (e.g. MIT for original code if approved); third-party data remain subject to their own terms.
2. Create an empty public GitHub repository and push the extracted repository contents, not the outer ZIP file. Do not add raw datasets. Run the archive verification first.
3. Connect your GitHub account to [Zenodo](https://zenodo.org/), enable the repository **before** creating a release, and publish a release tagged `v1.0.0` with title `Manuscript reproducibility package (V5, E01–E35)`.
4. Check the archived record's creator list, title, software type, license and version, and copy the release-specific DOI. See [Zenodo's official release guide](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/).
5. Insert the verified GitHub URL and version-specific DOI into the paper's Data and code availability statement. Cite the archived version in the bibliography if appropriate. Do not invent a DOI or claim a release is archived before checking it.

Suggested manuscript statement, after publication of the archive:

> The computational implementation, derived event-level results, evaluation protocols, and figure-generation scripts are available at [GitHub repository URL] and archived at [version-specific Zenodo DOI]. The original electricity measurements and labeled HVAC fault records are publicly available from CU-BEMS, the EnerNOC 2012 dataset, and the LBNL Fault Detection and Diagnostics collection, as cited in the manuscript. The third-party source archives are not redistributed in the software repository; acquisition instructions and input checksums are provided.
